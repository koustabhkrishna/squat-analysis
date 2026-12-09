import os
import sys
import json
import shutil
import subprocess
import cv2
import numpy as np
from squat_core import (load_video_and_pose, smooth,
                        SHOULDER, HIP, KNEE, ANKLE, MIN_VISIBILITY)
import squat_core
from back_angle import measure_back_angle
from bar_tracker import body_height, plate_mode, hand_mode, smooth_track
from hip_drive import measure_hip_drive, MAX_SIDEWAYS_FRAC

# ---- Engineering choices, not document requirements ----
WINDOW_AROUND_BOTTOM = 10
MIN_DETECTED_FRACTION = 0.7
BORDERLINE_FRACTION = 0.25      # share of thigh length treated as borderline for depth

# Bar path, judged one rep at a time (tuned on two videos, not proven)
REP_START_FRACTION = 0.15       # a rep starts when the hip has dropped 15% of its way to the bottom
MIN_REP_FOUND_FRACTION = 0.60   # share of frames in a rep where the plate (or wrist) must be found
MAX_REP_SPREAD_FRAC = 0.30      # sideways spread limit, share of body height
MAX_UP_DOWN_FRAC = 0.70         # the path may not travel more than this share of body height up and down
RULES_FILE = "skill_rules.json"
DEFAULT_BACK_RANGE = (31, 59)   # degrees to the floor; used only if skill_rules.json has no range
BAR_PATH_GIVES_VERDICT = True   # True: a straight enough path is reported as "meets standard".
                                # False: it is reported as "cannot assess" with the measurement only.


# ---- Which side of the body the camera sees ----
# The pose model reads the side nearest the camera well and guesses on the far side. The rest of the app
# reads the "left" landmarks, so if the right side is the clearly better-seen one, the two sides are swapped
# once here, right after loading. Everything after this point then works on the better-seen side.
SIDE_PAIRS = [(11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22),
              (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
SIDE_SWAP_MARGIN = 0.05         # the right side must beat the left by this much average visibility
RANGE_LOW_PCT, RANGE_HIGH_PCT = 3, 97   # hip range for rep detection ignores the most extreme 3% of frames


def side_score(landmarks, indices):
    vals = [l[i][2] for l in landmarks if l is not None for i in indices]
    return float(np.mean(vals)) if vals else 0.0


def pick_better_side(landmarks):
    """Returns (landmarks, side_used). The returned landmarks always have the better-seen side in the
    'left' slots, so the rest of the code does not need to know which side it is."""
    left = side_score(landmarks, (11, 23, 25, 27))
    right = side_score(landmarks, (12, 24, 26, 28))
    if right > left + SIDE_SWAP_MARGIN:
        swapped = []
        for l in landmarks:
            if l is None:
                swapped.append(None)
                continue
            m = list(l)
            for a_idx, b_idx in SIDE_PAIRS:
                m[a_idx], m[b_idx] = l[b_idx], l[a_idx]
            swapped.append(m)
        return swapped, "right", left, right
    return landmarks, "left", left, right


def find_rep_bottoms(landmarks, fps):
    """Same idea as squat_core.find_rep_bottoms (a bottom is a peak in hip height, with a big enough drop on
    both sides), with two changes:
    1. The hip range that sets 'big enough' ignores a few extreme frames, so one badly placed hip dot
       cannot raise the bar so high that real reps are missed.
    2. Two bottoms count as one rep if the hip did not really come back up between them, or if they are
       less than a second apart. The deepest one is kept. This stops one noisy rep from being counted twice."""
    hip_y = smooth([None if l is None else l[HIP][1] for l in landmarks])
    valid = ~np.isnan(hip_y)
    if valid.sum() < 10:
        return [], hip_y
    lo, hi = np.percentile(hip_y[valid], [RANGE_LOW_PCT, RANGE_HIGH_PCT])
    min_drop = squat_core.MIN_DROP_FRACTION * (hi - lo)
    window = int(fps * 4)
    candidates = []
    for i in range(1, len(hip_y) - 1):
        if not (valid[i] and valid[i - 1] and valid[i + 1]):
            continue
        if hip_y[i] >= hip_y[i - 1] and hip_y[i] > hip_y[i + 1]:
            left = np.nanmin(hip_y[max(0, i - window):i])
            right = np.nanmin(hip_y[i:min(len(hip_y), i + window)])
            if hip_y[i] - left >= min_drop and hip_y[i] - right >= min_drop:
                candidates.append(i)

    bottoms = []
    for c in candidates:
        if bottoms:
            p = bottoms[-1]
            valley = np.nanmin(hip_y[p:c + 1])
            same_rep = (c - p <= fps or hip_y[p] - valley < min_drop or hip_y[c] - valley < min_drop)
            if same_rep:
                if hip_y[c] > hip_y[p]:
                    bottoms[-1] = c      # keep the deeper of the two
                continue
        bottoms.append(c)
    return bottoms, hip_y

def back_angle_range():
    """The range of back angles the app treats as correct, read from skill_rules.json."""
    try:
        with open(RULES_FILE, "r", encoding="utf-8") as fh:
            lo, hi = json.load(fh)["criteria"]["A1"]["accepted_range_deg"]
        return float(lo), float(hi)
    except Exception:
        return DEFAULT_BACK_RANGE


def hip_sideways_limit():
    """Sideways travel limit for hip drive, read from skill_rules.json so it can be edited live."""
    try:
        with open(RULES_FILE, "r", encoding="utf-8") as fh:
            return float(json.load(fh)["criteria"]["H1"]["max_sideways_frac"])
    except Exception:
        return MAX_SIDEWAYS_FRAC


def hip_drive_for_rep(landmarks, bottom, fps, limit):
    hd = measure_hip_drive(landmarks, bottom, fps, limit)
    out = {"criterion": "H1 hip drive", "source": "ref pp. 1, 22-23, 35",
           "frame": bottom, "time_s": round(bottom / fps, 2),
           "basis": "estimated landmarks (the path of the hip dot only; the chest and shoulder are not used)"}
    if hd["verdict"].startswith("MEETS"):
        out["result"] = "meets standard"
        out["measurement"] = hd["reason"]
        out["explanation"] = ("the hips rose close to straight up out of the bottom. The reference says to drive "
                              "the hips up, not forward, but gives no number, so the sideways limit is this "
                              "app's own choice. This does not show whether the chest rose first")
    elif "sideways travel over" in hd["verdict"]:
        out["result"] = "cannot assess"
        out["explanation"] = (hd["reason"] + ". That is more than the app's limit, but the reference "
                              "gives no numeric limit, so no fail is given")
    else:
        out["result"] = "cannot assess"
        out["explanation"] = hd["reason"]
    return out


def depth_for_rep(landmarks, bottom, fps, n_frames):
    lo = max(0, bottom - WINDOW_AROUND_BOTTOM)
    hi = min(n_frames, bottom + WINDOW_AROUND_BOTTOM + 1)
    nearby = landmarks[lo:hi]
    detected = [l for l in nearby if l is not None]
    good = [l for l in detected
            if l[HIP][2] >= MIN_VISIBILITY and l[KNEE][2] >= MIN_VISIBILITY]
    out = {"criterion": "D1 squat depth", "source": "ref pp. 2, 15, Fig 2-1",
           "frame": bottom, "time_s": round(bottom / fps, 2),
           "basis": "estimated landmarks (hip joint vs knee joint, a proxy for hip crease vs top of patella)"}
    if len(detected) / len(nearby) < MIN_DETECTED_FRACTION or not good:
        out.update(result="cannot assess",
                   explanation=f"pose in {len(detected)} of {len(nearby)} nearby frames, "
                               f"{len(good)} with hip and knee clearly visible")
        return out
    hip_y = float(np.median([l[HIP][1] for l in good]))
    knee_y = float(np.median([l[KNEE][1] for l in good]))
    diff = hip_y - knee_y            # positive = hip lower than knee in the image
    thigh = float(np.median([np.hypot(l[HIP][0] - l[KNEE][0], l[HIP][1] - l[KNEE][1])
                             for l in good]))
    band = BORDERLINE_FRACTION * thigh
    out["measurement"] = f"hip minus knee = {diff:.1f} px (pixels, not a physical distance)"
    if diff >= band:
        out.update(result="meets standard",
                   explanation="hip joint is clearly below the knee joint at the bottom")
    elif diff <= -band:
        # Landmarks put the hip clearly above the knee. On videos with a big plate over the body the
        # hip and knee dots are often misplaced (seen by eye on sample 2), so this is not a fail.
        out.update(result="cannot assess",
                   explanation=f"The landmarks put the hip above the knee line "
                               f"(hip minus knee = {diff:.1f} px, margin of error about plus or minus {band:.1f} px), "
                               f"but this is the least reliable kind of reading: a plate or clothing over the "
                               f"body often pulls the hip dot off the real hip. Depth cannot be confirmed "
                               f"either way from this video.")
    else:
        # Hip level with the knee, or a little above it: too close for the camera to call.
        out.update(result="cannot assess",
                   near_parallel=True,
                   explanation=f"Almost at standard. Your hip reached about knee level "
                               f"(hip minus knee = {diff:.1f} px, margin of error about plus or minus {band:.1f} px). "
                               f"This may well be full depth, but the camera view is not precise enough "
                               f"to confirm it, so we cannot call it either way.")
    return out


def rep_windows(hip_y, bottoms, fps):
    """For each rep: (start, end) frames, from the start of the dip to the top of the ascent."""
    windows = []
    for b in bottoms:
        lo_b = max(0, b - int(fps * 4))
        hi_b = min(len(hip_y), b + int(fps * 4))
        top_left = np.nanmin(hip_y[lo_b:b + 1])
        top_right = np.nanmin(hip_y[b:hi_b])
        cut_left = top_left + REP_START_FRACTION * (hip_y[b] - top_left)
        cut_right = top_right + REP_START_FRACTION * (hip_y[b] - top_right)
        s = b
        while s > lo_b and (np.isnan(hip_y[s]) or hip_y[s] > cut_left):
            s -= 1
        e = b
        while e < hi_b - 1 and (np.isnan(hip_y[e]) or hip_y[e] > cut_right):
            e += 1
        windows.append((s, e))
    return windows


def judge_path(track, s, e, body):
    """Judge one tracked path inside one rep window. Returns (usable, reason, numbers)."""
    seg = [t for t in track[s:e + 1] if t is not None]
    n = e - s + 1
    if len(seg) / n < MIN_REP_FOUND_FRACTION:
        return False, f"found in only {len(seg)} of {n} frames of this rep (need {MIN_REP_FOUND_FRACTION:.0%})", None
    xs = [t[0] for t in seg]
    ys = [t[1] for t in seg]
    width_px = max(xs) - min(xs)
    spread = width_px / body
    up_down = (max(ys) - min(ys)) / body
    numbers = {"width_px": int(width_px), "spread": float(spread), "up_down": float(up_down),
               "found": len(seg), "frames": n}
    if spread > MAX_REP_SPREAD_FRAC:
        return False, (f"the path is {spread:.0%} of body height wide, more than a plausible bar path "
                       f"(limit {MAX_REP_SPREAD_FRAC:.0%}), so it is treated as unreliable"), numbers
    if up_down > MAX_UP_DOWN_FRAC:
        return False, (f"the path moves {up_down:.0%} of body height up and down "
                       f"(limit {MAX_UP_DOWN_FRAC:.0%}), so it is probably not on the bar"), numbers
    return True, "", numbers


def bar_path_for_rep(rep_no, s, e, bottom, fps, plate_track, hand_track, body):
    out = {"criterion": "B1 vertical bar path", "source": "ref pp. 6-12, Fig 2-3",
           "frame": bottom, "time_s": round(bottom / fps, 2)}
    if body is None:
        out.update(result="cannot assess", basis="no reliable body found",
                   explanation="the body could not be found reliably, so no bar path was measured")
        return out

    ok, why_plate, nums = judge_path(plate_track, s, e, body)
    if ok:
        mode = "plate"
        basis = "observed image feature (plate circle centre), tracked automatically"
        what = "the plate centre"
    else:
        ok, why_hand, nums = judge_path(hand_track, s, e, body)
        if ok:
            mode = "hands"
            basis = ("estimated landmark (the wrist, used as a stand-in for the bar because the hands "
                     "hold it; this is the hand path, not the bar path)")
            what = "the wrist (a stand-in for the bar)"
        else:
            out.update(result="cannot assess",
                       basis="observed image feature (plate) and estimated landmark (wrist)",
                       explanation=f"plate tracking: {why_plate}. Hand tracking: {why_hand}.")
            return out

    out["basis"] = basis
    out["tracking"] = mode
    out["measurement"] = (f"sideways range of {what} {nums['width_px']} px "
                          f"({nums['spread']:.0%} of estimated body height), up and down "
                          f"{nums['up_down']:.0%} of body height; pixels, not a physical distance")
    if BAR_PATH_GIVES_VERDICT:
        out.update(result="meets standard",
                   explanation=(f"the path of {what} stays close to vertical in this rep. The reference asks "
                                f"for a straight vertical path but gives no number, so the allowed sideways "
                                f"range ({MAX_REP_SPREAD_FRAC:.0%} of body height) is this app's own choice"))
    else:
        out.update(result="cannot assess",
                   explanation="the reference gives no numeric tolerance for a vertical path, so the "
                               "app reports the measurement and does not give pass or fail")
    return out


# ---- Annotated video ----
SKELETON = [(SHOULDER, HIP), (HIP, KNEE), (KNEE, ANKLE)]
DOT_COLORS = {SHOULDER: (0, 255, 255), HIP: (255, 0, 255), KNEE: (255, 160, 0), ANKLE: (0, 200, 0)}
BOTTOM_MARK_FRAMES = 8          # show the BOTTOM label this many frames either side of the bottom


def short_label(item):
    if item.get("near_parallel"):
        return "almost at standard"
    if item.get("measured_only"):
        return "measured"
    return item["result"]


def write_annotated_video(raw_path, frames, landmarks, fps, width, height, reps, plate_track, hand_track):
    """Draws the skeleton, the bar path inside each rep, and rep labels. Returns True if written."""
    writer = cv2.VideoWriter(raw_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        return False
    scale = max(0.6, width / 800.0)
    thick = max(2, int(round(scale * 2)))
    for i, f in enumerate(frames):
        img = f.copy()
        p = landmarks[i]
        if p is not None:
            pts = {k: (int(p[k][0]), int(p[k][1])) for k in DOT_COLORS if p[k][2] >= MIN_VISIBILITY}
            for a, b in SKELETON:
                if a in pts and b in pts:
                    cv2.line(img, pts[a], pts[b], (0, 255, 0), thick)
            for k, pt in pts.items():
                cv2.circle(img, pt, int(5 * scale), DOT_COLORS[k], -1)
        active = None
        for rep in reps:
            s, e = rep["window"]
            if s <= i <= e:
                active = rep
        if active is not None:
            s, e = active["window"]
            depth_item, bar_item = active["findings"][0], active["findings"][2]
            mode = bar_item.get("tracking")
            track = plate_track if mode == "plate" else hand_track if mode == "hands" else None
            if track is not None:
                trail = [(int(t[0]), int(t[1])) for t in track[s:i + 1] if t is not None]
                for a, b in zip(trail[:-1], trail[1:]):
                    cv2.line(img, a, b, (0, 255, 255), thick)
                if track[i] is not None:
                    cv2.circle(img, (int(track[i][0]), int(track[i][1])), int(6 * scale), (0, 0, 255), -1)
            what = {"plate": "plate centre", "hands": "wrist (stand-in for the bar)"}.get(mode, "not assessed")
            lines = [f"Rep {active['rep']}   bar path: {what}"]
            if abs(i - depth_item["frame"]) <= BOTTOM_MARK_FRAMES:
                lines.append(f"BOTTOM   depth: {short_label(depth_item)}")
            y = int(26 * scale)
            for text in lines:
                cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * scale,
                            (0, 0, 0), thick + 2, cv2.LINE_AA)
                cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * scale,
                            (255, 255, 255), thick - 1 if thick > 1 else 1, cv2.LINE_AA)
                y += int(26 * scale)
        writer.write(img)
    writer.release()
    return True


def make_browser_playable(src, dst):
    """Re-encode to H.264 so a browser can play it. Needs imageio-ffmpeg or ffmpeg on PATH."""
    exe = None
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        exe = shutil.which("ffmpeg")
    if not exe:
        return False
    try:
        subprocess.run([exe, "-y", "-i", src, "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                        "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast",
                        "-crf", "23", "-movflags", "+faststart", dst],
                       check=True, capture_output=True)
        return os.path.exists(dst)
    except Exception:
        return False


def analyze(path, video_out=None, progress=None):
    """progress: optional function that takes a short status text (the page uses it to show stages)."""
    def say(text):
        if progress:
            progress(text)

    say("Step 1 of 5: reading the video and finding your body pose in every frame (the slowest step)...")
    data = load_video_and_pose(path)
    frames = data["frames"]
    landmarks, side_used, left_score, right_score = pick_better_side(data["landmarks"])
    fps, width, height = data["fps"], data["width"], data["height"]
    n = len(frames)
    say("Step 2 of 5: finding your reps...")
    bottoms, hip_y = find_rep_bottoms(landmarks, fps)

    evidence = {"video": path, "frames": n, "fps": round(fps, 2),
                "frames_without_pose": sum(1 for l in landmarks if l is None),
                "reps_found": len(bottoms), "reps": [], "video_level": [],
                "side_used": side_used,
                "side_visibility": {"left": round(left_score, 2), "right": round(right_score, 2)}}

    # Bar tracking runs once for the whole video, and each rep is judged on its own part of it.
    body = body_height(landmarks)
    if body is not None and bottoms:
        say("Step 3 of 5: tracking the bar path...")
        plate_track = smooth_track(plate_mode(frames, landmarks, width, height, body))
        hand_track = smooth_track(hand_mode(landmarks))
    else:
        plate_track = hand_track = [None] * n
    windows = rep_windows(hip_y, bottoms, fps) if bottoms else []
    hip_limit = hip_sideways_limit()

    say("Step 4 of 5: checking depth, back angle, bar path and hip drive for each rep...")
    for r, b in enumerate(bottoms, start=1):
        depth = depth_for_rep(landmarks, b, fps, n)
        back = measure_back_angle(landmarks, b, fps, n)
        back_item = {"criterion": "A1 back angle", "source": "ref pp. 9, 11, 22, Fig 2-5",
                     "frame": b, "time_s": round(b / fps, 2),
                     "basis": "estimated landmarks (shoulder joint to hip joint, not the bar position)"}
        if back["verdict"].startswith("MEASURED"):
            deg = back.get("back_angle_deg")
            lo, hi = back_angle_range()
            back_item["measurement"] = f"about {deg} degrees to the floor at the bottom"
            if lo <= deg <= hi:
                back_item["result"] = "meets standard"
                back_item["explanation"] = (f"This is inside the range the app treats as correct "
                                            f"({lo:.0f} to {hi:.0f} degrees). The reference gives about 45 degrees "
                                            f"only as a teaching example, so this range is the app's own choice")
            else:
                back_item["result"] = "cannot assess"
                back_item["measured_only"] = True   # measured, but outside the app's range, and the reference gives no limit
                back_item["explanation"] = (f"This is outside the range the app treats as correct "
                                            f"({lo:.0f} to {hi:.0f} degrees), but the reference gives no numeric "
                                            f"limit, so no fail is given")
        else:
            back_item["result"] = "cannot assess"
            back_item["explanation"] = back["reason"]
        s, e = windows[r - 1]
        bar_item = bar_path_for_rep(r, s, e, b, fps, plate_track, hand_track, body)
        hip_item = hip_drive_for_rep(landmarks, b, fps, hip_limit)
        evidence["reps"].append({"rep": r, "window": [int(s), int(e)],
                                 "findings": [depth, back_item, bar_item, hip_item]})

    evidence["not_assessable_from_side_view"] = [
        {"criterion": "S1 stance width and toe angle", "source": "ref pp. 14, 19-20"},
        {"criterion": "E1 eye gaze", "source": "ref pp. 23-26"},
        {"criterion": "G1 grip and wrists", "source": "ref pp. 26-29"},
        {"criterion": "X1 knees tracking out over the feet", "source": "ref pp. 14, 19-22"},
    ]

    evidence["annotated_video"] = None
    evidence["annotated_video_playable"] = False
    if video_out:
        say("Step 5 of 5: drawing the annotated video...")
        raw_path = video_out + ".raw.mp4"
        if write_annotated_video(raw_path, frames, landmarks, fps, width, height,
                                 evidence["reps"], plate_track, hand_track):
            if make_browser_playable(raw_path, video_out):
                os.remove(raw_path)
                evidence["annotated_video"] = video_out
                evidence["annotated_video_playable"] = True
            else:
                evidence["annotated_video"] = raw_path     # exists, but a browser may not play it
    return evidence


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "squat 1st sample.mp4"
    out_file = sys.argv[2] if len(sys.argv) > 2 else "evidence.json"
    video_out = sys.argv[3] if len(sys.argv) > 3 else None
    ev = analyze(path, video_out)
    with open(out_file, "w", encoding="utf-8") as fh:
        json.dump(ev, fh, indent=2)
    print(f"{path}: {ev['reps_found']} reps, {ev['frames_without_pose']} frames without pose, "
          f"side used: {ev['side_used']} (visibility {ev['side_visibility']})")
    for rep in ev["reps"]:
        for f in rep["findings"]:
            print(f"  Rep {rep['rep']} {f['criterion']}: {f['result']} - {f['explanation']}")
    print(f"Saved: {out_file}")
    if ev.get("annotated_video"):
        print(f"Annotated video: {ev['annotated_video']} (plays in a browser: {ev['annotated_video_playable']})")