import sys
import numpy as np
from squat_core import (load_video_and_pose, find_rep_bottoms,
                        SHOULDER, HIP, MIN_VISIBILITY)

EAR = 7   # left ear landmark, used only as a labelled rough cross-check

# Engineering choices, not document requirements
WINDOW_AROUND_BOTTOM = 10     # frames on each side of the bottom to inspect
MIN_DETECTED_FRACTION = 0.7   # share of nearby frames that must have a pose
MIN_GOOD_FRAMES = 6           # frames with a visible shoulder and hip needed
MAX_SHOULDER_SPREAD_FRAC = 0.15  # limit on how much the shoulder moves relative to the hip, as a fraction of torso length
ASCENT_OFFSET_FRAMES = 12     # how far into the ascent to take the second reading


def angle_to_floor(p_hip, p_top):
    """Angle in degrees between the hip-to-top line and the horizontal floor.
    0 = lying flat, 90 = upright. Image y grows downward, so flip it."""
    dx = abs(p_top[0] - p_hip[0])
    dy = p_hip[1] - p_top[1]       # positive when the top point is above the hip
    return float(np.degrees(np.arctan2(dy, dx)))


def spread_of(xs, ys):
    """Size of the cloud of points: the 10th to 90th percentile range in x and y."""
    return float(np.hypot(np.percentile(xs, 90) - np.percentile(xs, 10),
                          np.percentile(ys, 90) - np.percentile(ys, 10)))


def measure_back_angle(landmarks, bottom, fps, n_frames):
    lo = max(0, bottom - WINDOW_AROUND_BOTTOM)
    hi = min(n_frames, bottom + WINDOW_AROUND_BOTTOM + 1)
    nearby = landmarks[lo:hi]
    detected = [l for l in nearby if l is not None]
    result = {"bottom_frame": bottom, "time_s": round(bottom / fps, 2),
              "pose_frames": f"{len(detected)} of {len(nearby)}"}

    good = [l for l in detected
            if l[SHOULDER][2] >= MIN_VISIBILITY and l[HIP][2] >= MIN_VISIBILITY]
    result["good_shoulder_frames"] = len(good)

    # Rough cross-check using the ear, labelled as such. Not the reference's torso line.
    ear_good = [l for l in detected
                if l[EAR][2] >= MIN_VISIBILITY and l[HIP][2] >= MIN_VISIBILITY]
    if ear_good:
        ear_angles = [angle_to_floor(l[HIP], l[EAR]) for l in ear_good]
        result["ear_to_hip_angle_deg"] = round(float(np.median(ear_angles)), 1)
    else:
        result["ear_to_hip_angle_deg"] = None

    if len(detected) / len(nearby) < MIN_DETECTED_FRACTION or len(good) < MIN_GOOD_FRAMES:
        result["verdict"] = "CANNOT ASSESS"
        result["reason"] = (f"pose in {len(detected)} of {len(nearby)} nearby frames; "
                            f"only {len(good)} with a visible shoulder and hip")
        return result

    # How steady is the shoulder? Measured relative to the hip, so the lifter's real
    # up-and-down movement is not counted as wobble. Only a changing torso shape or a
    # jumping shoulder dot counts.
    rx = np.array([l[SHOULDER][0] - l[HIP][0] for l in good])
    ry = np.array([l[SHOULDER][1] - l[HIP][1] for l in good])
    torso = float(np.median(np.hypot(rx, ry)))
    spread_frac = spread_of(rx, ry) / torso if torso > 0 else 1.0
    result["shoulder_spread_frac"] = round(spread_frac, 2)

    # For comparison only: the old measure, which counted real movement as wobble
    sx = np.array([l[SHOULDER][0] for l in good])
    sy = np.array([l[SHOULDER][1] for l in good])
    result["shoulder_spread_raw_frac"] = round(spread_of(sx, sy) / torso, 2) if torso > 0 else None

    angles = [angle_to_floor(l[HIP], l[SHOULDER]) for l in good]
    result["back_angle_deg"] = round(float(np.median(angles)), 1)
    result["back_angle_range_deg"] = round(float(np.percentile(angles, 90) - np.percentile(angles, 10)), 1)

    if spread_frac > MAX_SHOULDER_SPREAD_FRAC:
        result["verdict"] = "CANNOT ASSESS"
        result["reason"] = (f"shoulder point unsteady: relative to the hip it moved about {spread_frac:.0%} of "
                            f"torso length near the bottom (limit {MAX_SHOULDER_SPREAD_FRAC:.0%})")
        return result

    # Second reading a little way into the ascent, to show the change
    a_lo = min(n_frames - 1, bottom + ASCENT_OFFSET_FRAMES)
    asc = [l for l in landmarks[a_lo:a_lo + 5]
           if l is not None and l[SHOULDER][2] >= MIN_VISIBILITY and l[HIP][2] >= MIN_VISIBILITY]
    if asc:
        result["ascent_angle_deg"] = round(float(np.median(
            [angle_to_floor(l[HIP], l[SHOULDER]) for l in asc])), 1)
    result["verdict"] = "MEASURED (shoulder joint estimate, not the bar position)"
    result["reason"] = (f"pose in {len(detected)} of {len(nearby)} nearby frames; "
                        f"{len(good)} with a visible shoulder; spread {spread_frac:.0%} of torso")
    return result


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "squat 1st sample.mp4"
    data = load_video_and_pose(path)
    bottoms, _ = find_rep_bottoms(data["landmarks"], data["fps"])
    print(f"{path}: {len(bottoms)} reps found")
    for n, b in enumerate(bottoms, start=1):
        r = measure_back_angle(data["landmarks"], b, data["fps"], len(data["frames"]))
        print(f"\nRep {n}: bottom frame {r['bottom_frame']} ({r['time_s']} s) -> {r['verdict']}")
        print(f"   {r['reason']}")
        if "shoulder_spread_frac" in r:
            print(f"   shoulder spread relative to hip: {r['shoulder_spread_frac']:.0%} of torso "
                  f"(old measure, counting real movement: {r['shoulder_spread_raw_frac']:.0%})")
        if "back_angle_deg" in r:
            line = (f"   shoulder-to-hip angle to floor at bottom: {r['back_angle_deg']} degrees "
                    f"(varies by about {r['back_angle_range_deg']} degrees in this window)")
            if "ascent_angle_deg" in r:
                line += f"; early ascent: {r['ascent_angle_deg']} degrees"
            print(line)
        if r["ear_to_hip_angle_deg"] is not None:
            print(f"   rough cross-check, ear-to-hip angle: {r['ear_to_hip_angle_deg']} degrees "
                  f"(NOT the reference's back angle)")