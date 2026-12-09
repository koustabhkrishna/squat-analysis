import sys
import numpy as np
from squat_core import (load_video_and_pose, find_rep_bottoms, smooth,
                        HIP, KNEE, MIN_VISIBILITY)

# Hip drive, hip path only. The reference says to drive the hips straight up out of the
# bottom, not forward (ref pp. 1, 22-23, 35). From the hip dot alone we can only see how
# straight the hips travel. We cannot see whether the chest rose first, because that needs
# the shoulder, which is hidden on most videos.

# Engineering choices, not document requirements. Starting values, not yet tuned.
MAX_SIDEWAYS_FRAC = 0.40       # sideways travel of the hip as a share of how far it rose
MIN_DETECTED_FRACTION = 0.7    # share of ascent frames with a visible hip and knee
MIN_RISE_THIGH_FRAC = 0.30     # the hip must rise at least this share of a thigh length
MAX_THIGH_VARIATION = 0.30     # hip-to-knee distance may vary this much (10th to 90th percentile)
TOP_FRACTION = 0.15            # the ascent ends when the hip is within 15% of the way back to the top


def ascent_end(hip_y, b, fps):
    """First frame after the bottom where the hip is close to its standing height."""
    hi = min(len(hip_y), b + int(fps * 4))
    top = np.nanmin(hip_y[b:hi])
    cut = top + TOP_FRACTION * (hip_y[b] - top)
    e = b
    while e < hi - 1 and (np.isnan(hip_y[e]) or hip_y[e] > cut):
        e += 1
    return e


def measure_hip_drive(landmarks, bottom, fps, max_sideways=None):
    if max_sideways is None:
        max_sideways = MAX_SIDEWAYS_FRAC
    n = len(landmarks)
    hip_x = smooth([None if l is None or l[HIP][2] < MIN_VISIBILITY else l[HIP][0] for l in landmarks])
    hip_y = smooth([None if l is None or l[HIP][2] < MIN_VISIBILITY else l[HIP][1] for l in landmarks])
    e = ascent_end(hip_y, bottom, fps)
    result = {"bottom_frame": bottom, "ascent_end_frame": e}

    seg = landmarks[bottom:e + 1]
    good = [l for l in seg if l is not None
            and l[HIP][2] >= MIN_VISIBILITY and l[KNEE][2] >= MIN_VISIBILITY]
    result["good_frames"] = f"{len(good)} of {len(seg)}"
    if len(seg) < 5 or len(good) / len(seg) < MIN_DETECTED_FRACTION:
        result["verdict"] = "CANNOT ASSESS"
        result["reason"] = f"hip and knee clearly visible in only {len(good)} of {len(seg)} ascent frames"
        return result

    thigh = np.array([np.hypot(l[HIP][0] - l[KNEE][0], l[HIP][1] - l[KNEE][1]) for l in good])
    thigh_med = float(np.median(thigh))
    variation = float((np.percentile(thigh, 90) - np.percentile(thigh, 10)) / thigh_med) if thigh_med > 0 else 1.0
    result["thigh_variation"] = round(variation, 2)

    xs, ys = hip_x[bottom:e + 1], hip_y[bottom:e + 1]
    rise = float(hip_y[bottom] - np.nanmin(ys))
    sideways = float(np.nanmax(xs) - np.nanmin(xs))
    result["rise_px"] = round(rise)
    result["sideways_px"] = round(sideways)
    result["thigh_px"] = round(thigh_med)

    if rise < MIN_RISE_THIGH_FRAC * thigh_med:
        result["verdict"] = "CANNOT ASSESS"
        result["reason"] = f"the hip rose only {rise:.0f} px out of the bottom, too little to judge a direction"
        return result
    if variation > MAX_THIGH_VARIATION:
        result["verdict"] = "CANNOT ASSESS"
        result["reason"] = (f"the hip-to-knee distance changed by about {variation:.0%} during the ascent, "
                            f"so the hip dot is probably not steady (limit {MAX_THIGH_VARIATION:.0%})")
        return result

    ratio = sideways / rise
    result["sideways_frac"] = round(ratio, 2)
    if ratio <= max_sideways:
        result["verdict"] = "MEETS STANDARD (app's own limit)"
        result["reason"] = (f"the hip rose {rise:.0f} px and moved sideways {sideways:.0f} px "
                            f"({ratio:.0%} of the rise, limit {max_sideways:.0%})")
    else:
        result["verdict"] = "CANNOT ASSESS (sideways travel over the app's limit; the reference gives no number)"
        result["reason"] = (f"the hip rose {rise:.0f} px and moved sideways {sideways:.0f} px "
                            f"({ratio:.0%} of the rise, limit {max_sideways:.0%})")
    return result


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "now2 cropped.mp4"
    data = load_video_and_pose(path)
    bottoms, _ = find_rep_bottoms(data["landmarks"], data["fps"])
    print(f"{path}: {len(bottoms)} reps found")
    for k, b in enumerate(bottoms, start=1):
        r = measure_hip_drive(data["landmarks"], b, data["fps"])
        print(f"\nRep {k}: bottom frame {b}, ascent to frame {r['ascent_end_frame']} -> {r['verdict']}")
        print(f"   {r['reason']}")
        if "thigh_variation" in r:
            print(f"   check: hip-to-knee distance varied by {r['thigh_variation']:.0%} "
                  f"(thigh about {r['thigh_px']} px); frames used {r['good_frames']}")