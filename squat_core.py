import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL = "pose_landmarker_full.task"

# Landmark numbers (left side of the body; the lifter faces left in both samples)
SHOULDER, HIP, KNEE, ANKLE = 11, 23, 25, 27

# Engineering choices, not document requirements
SMOOTH_WINDOW = 5
MIN_DROP_FRACTION = 0.45 #changed from 0.55
MIN_VISIBILITY = 0.5


def load_video_and_pose(path):
    """Read every frame and run pose once. Returns a dict with frames and landmarks."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL),
        running_mode=vision.RunningMode.VIDEO,
    )
    frames, landmarks = [], []
    n = 0
    with vision.PoseLandmarker.create_from_options(options) as lm:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = lm.detect_for_video(image, int(n * 1000 / fps))
            n += 1
            frames.append(frame)
            if result.pose_landmarks:
                landmarks.append(np.array(
                    [(p.x * width, p.y * height, p.visibility)
                     for p in result.pose_landmarks[0]]))
            else:
                landmarks.append(None)
    cap.release()
    return {"frames": frames, "landmarks": landmarks, "fps": fps,
            "width": width, "height": height}


def smooth(series, window=SMOOTH_WINDOW):
    """Moving average that ignores missing values (None)."""
    out = np.full(len(series), np.nan)
    for i in range(len(series)):
        lo = max(0, i - window // 2)
        hi = min(len(series), i + window // 2 + 1)
        vals = [v for v in series[lo:hi] if v is not None]
        if vals:
            out[i] = np.mean(vals)
    return out


def find_rep_bottoms(landmarks, fps):
    """Find the bottom frame of each rep from smoothed hip height.
    In images y grows downward, so a bottom is a peak in hip y."""
    hip_y = smooth([None if l is None else l[HIP][1] for l in landmarks])
    valid = ~np.isnan(hip_y)
    if valid.sum() < 10:
        return [], hip_y
    min_drop = MIN_DROP_FRACTION * (np.nanmax(hip_y) - np.nanmin(hip_y))
    window = int(fps * 4)
    bottoms = []
    for i in range(1, len(hip_y) - 1):
        if not (valid[i] and valid[i - 1] and valid[i + 1]):
            continue
        if hip_y[i] >= hip_y[i - 1] and hip_y[i] > hip_y[i + 1]:
            left = np.nanmin(hip_y[max(0, i - window):i])
            right = np.nanmin(hip_y[i:min(len(hip_y), i + window)])
            if hip_y[i] - left >= min_drop and hip_y[i] - right >= min_drop:
                if not bottoms or i - bottoms[-1] > fps:
                    bottoms.append(i)
    return bottoms, hip_y


if __name__ == "__main__":
    # Quick self-test: python squat_core.py
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "squat 1st sample.mp4"
    data = load_video_and_pose(path)
    missing = sum(1 for l in data["landmarks"] if l is None)
    bottoms, _ = find_rep_bottoms(data["landmarks"], data["fps"])
    print(f"{len(data['frames'])} frames, {missing} with no pose.")
    print(f"Reps found: {len(bottoms)}")
    for n, b in enumerate(bottoms, start=1):
        print(f"  Rep {n}: bottom frame {b} ({b / data['fps']:.2f} s)")