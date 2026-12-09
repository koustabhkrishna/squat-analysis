import cv2
import numpy as np
from squat_core import HIP, ANKLE, MIN_VISIBILITY

# Engineering choices, not document requirements
FACING = -1                    # fallback only: -1 = lifter faces left, +1 = faces right. Normally worked out per video.
MIN_FOUND_FRACTION = 0.75      # share of frames needed to trust a mode
MAX_PATH_WIDTH_FRAC = 0.25     # path wider than this share of body height = noise

# Plate mode
BOX_AHEAD, BOX_BEHIND = 0.35, 0.45
BOX_UP, BOX_DOWN = 0.75, 0.05
MIN_R_FRAC, MAX_R_FRAC = 0.10, 0.26
MAX_JUMP_FRAC = 0.10
MAX_RADIUS_CHANGE = 0.20
MAX_GAP_FRAMES = 6

# Hand mode: the hands hold the bar, so the wrist follows it (a proxy)
LEFT_WRIST, RIGHT_WRIST = 15, 16

# Facing direction: the toe points the way the lifter faces
HEEL, FOOT_INDEX = 29, 31
MIN_FACING_FRAMES = 10


def facing_direction(landmarks):
    """-1 if the lifter faces left in the image, +1 if right. Uses the toe-minus-heel direction on the
    better-seen foot (median over the video). Falls back to the FACING constant if the feet are not seen."""
    diffs = [p[FOOT_INDEX][0] - p[HEEL][0] for p in landmarks
             if p is not None and p[FOOT_INDEX][2] >= MIN_VISIBILITY and p[HEEL][2] >= MIN_VISIBILITY]
    if len(diffs) >= MIN_FACING_FRAMES:
        m = float(np.median(diffs))
        if abs(m) > 1e-6:
            return 1 if m > 0 else -1
    return FACING


def body_height(landmarks):
    legs = [np.hypot(p[HIP][0] - p[ANKLE][0], p[HIP][1] - p[ANKLE][1])
            for p in landmarks
            if p is not None and p[HIP][2] >= MIN_VISIBILITY and p[ANKLE][2] >= MIN_VISIBILITY]
    return float(np.percentile(legs, 90)) * 2.0 if legs else None


def search_box(p, body, width, height, facing=None):
    if facing is None:
        facing = FACING
    hx, hy = p[HIP][0], p[HIP][1]
    ahead, behind = BOX_AHEAD * body, BOX_BEHIND * body
    if facing < 0:
        x0, x1 = hx - ahead, hx + behind
    else:
        x0, x1 = hx - behind, hx + ahead
    return (int(max(0, x0)), int(max(0, hy - BOX_UP * body)),
            int(min(width, x1)), int(min(height, hy + BOX_DOWN * body)))


def smooth_track(track, window=5):
    """Moving average of x and y over nearby frames where the bar was found."""
    out = list(track)
    for i in range(len(track)):
        if track[i] is None:
            continue
        lo, hi = max(0, i - window // 2), min(len(track), i + window // 2 + 1)
        pts = [t for t in track[lo:hi] if t is not None]
        out[i] = (float(np.mean([p[0] for p in pts])),
                  float(np.mean([p[1] for p in pts])))
    return out


def plate_mode(frames, landmarks, width, height, body, facing=None):
    if facing is None:
        facing = facing_direction(landmarks)
    min_r, max_r = int(MIN_R_FRAC * body), int(MAX_R_FRAC * body)
    track, last, lost = [], None, 0
    for f, p in zip(frames, landmarks):
        best = None
        if p is not None and p[HIP][2] >= MIN_VISIBILITY:
            x0, y0, x1, y1 = search_box(p, body, width, height, facing)
            if x1 - x0 > 20 and y1 - y0 > 20:
                gray = cv2.medianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)[y0:y1, x0:x1], 5)
                found = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2,
                                         minDist=max(min_r, 10), param1=100, param2=35,
                                         minRadius=min_r, maxRadius=max_r)
                circles = [] if found is None else [(int(x) + x0, int(y) + y0, int(r))
                                                    for x, y, r in found[0]]
                hx, hy = p[HIP][0], p[HIP][1]
                if last is not None and lost <= MAX_GAP_FRAMES:
                    limit = MAX_JUMP_FRAC * body * (1 + lost)
                    kept = [c for c in circles
                            if np.hypot(c[0] - last[0], c[1] - last[1]) <= limit
                            and abs(c[2] - last[2]) <= MAX_RADIUS_CHANGE * last[2]]
                    if kept:
                        best = min(kept, key=lambda c: np.hypot(c[0] - last[0], c[1] - last[1]))
                elif circles:
                    best = min(circles,
                               key=lambda c: abs(c[0] - hx) + 0.5 * abs(c[1] - (hy - 0.3 * body)))
        if best is not None:
            last, lost = best, 0
        else:
            lost += 1
        track.append(None if best is None else (best[0], best[1]))
    return track


def hand_mode(landmarks):
    """Proxy for the bar: the more visible wrist."""
    track = []
    for p in landmarks:
        best = None
        if p is not None:
            seen = [p[i] for i in (LEFT_WRIST, RIGHT_WRIST) if p[i][2] >= MIN_VISIBILITY]
            if seen:
                w = max(seen, key=lambda q: q[2])
                best = (w[0], w[1])
        track.append(best)
    return track


def summarize(track, body, mode):
    found = [t for t in track if t is not None]
    frac = len(found) / max(1, len(track))
    out = {"mode": mode, "found_fraction": round(frac, 2), "usable": False}
    if frac < MIN_FOUND_FRACTION:
        out["reason"] = f"{mode} found the bar in {frac:.0%} of frames (need {MIN_FOUND_FRACTION:.0%})"
        return out
    xs = [t[0] for t in found]
    width_px = max(xs) - min(xs)
    width_frac = width_px / body
    out["width_px"] = int(width_px)
    out["width_frac"] = round(width_frac, 2)
    if width_frac > MAX_PATH_WIDTH_FRAC:
        out["reason"] = (f"{mode} path is {width_frac:.0%} of body height wide, "
                         f"wider than a plausible bar path, so it is treated as noise")
        return out
    out["usable"] = True
    out["reason"] = (f"{mode}: found in {frac:.0%} of frames, sideways range "
                     f"{int(width_px)} px ({width_frac:.0%} of body height)")
    return out


def track_bar(frames, landmarks, width, height):
    """Try plate mode first, then hand mode. Returns (track, summary)."""
    body = body_height(landmarks)
    if body is None:
        return [None] * len(frames), {"mode": "none", "usable": False,
                                      "reason": "no reliable body found"}
    plate = plate_mode(frames, landmarks, width, height, body)
    s_plate = summarize(plate, body, "plate mode")
    if s_plate["usable"]:
        return smooth_track(plate), s_plate

    hands = hand_mode(landmarks)
    s_hand = summarize(hands, body, "hand mode (proxy: the wrist, not the bar)")
    if s_hand["usable"]:
        s_hand["note"] = "plate mode failed: " + s_plate["reason"]
        return smooth_track(hands), s_hand

    return [None] * len(frames), {
        "mode": "none", "usable": False,
        "reason": s_plate["reason"] + "; " + s_hand["reason"]}


if __name__ == "__main__":
    import sys
    from squat_core import load_video_and_pose
    path = sys.argv[1] if len(sys.argv) > 1 else "now2 cropped.mp4"
    out_name = sys.argv[2] if len(sys.argv) > 2 else "bar_tracker_output.mp4"
    data = load_video_and_pose(path)
    print("facing:", "right" if facing_direction(data["landmarks"]) > 0 else "left")
    track, summary = track_bar(data["frames"], data["landmarks"],
                               data["width"], data["height"])
    print(summary)
    out = cv2.VideoWriter(out_name, cv2.VideoWriter_fourcc(*"mp4v"),
                          data["fps"], (data["width"], data["height"]))
    trail = []
    for f, t in zip(data["frames"], track):
        if t is not None:
            trail.append((int(t[0]), int(t[1])))
            cv2.circle(f, trail[-1], 6, (0, 0, 255), -1)
        for a, b in zip(trail[:-1], trail[1:]):
            cv2.line(f, a, b, (0, 255, 255), 2)
        out.write(f)
    out.release()
    print("Saved:", out_name)