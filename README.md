# Squat Check - AI squat analysis (local app)

Upload a side-view video of a barbell squat set. The app finds the reps, draws the skeleton and bar path on an
annotated video, and writes per-rep findings (depth, back angle, bar path, hip drive) from an editable skill file.
Where the video does not show enough, it says "cannot assess" instead of guessing.

## What is in here

| File | Job |
|---|---|
| `app.py` | The Streamlit page (upload, progress, annotated video, findings) |
| `analyze.py` | Runs the measurements and builds the evidence; draws the annotated video |
| `squat_core.py` | Reads the video, runs the pose model, finds rep bottoms |
| `back_angle.py`, `bar_tracker.py`, `hip_drive.py` | One measurement each |
| `findings.py` | Turns evidence into findings using the skill file |
| `skill_rules.json` | The skill file: criteria, wording, advice, source page citations, editable numbers |

## Setup (Windows, Python 3.11)

1. Install Python 3.11 and Git.
2. In the project folder, create and activate a virtual environment:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   ```
3. Install the packages:
   ```
   pip install -r requirements.txt
   ```
4. Download the MediaPipe pose model and save it in the project folder, next to `app.py`, with this exact name
   (`pose_landmarker_full.task`):
   https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
5. Run:
   ```
   streamlit run app.py
   ```
   The page opens at http://localhost:8501.

## API key

No API key is needed. The findings are written from fixed templates in `skill_rules.json`; no language model is
called and nothing is sent online. (An optional Gemini layer was not built. If one is added, the key must be set as
the environment variable `GEMINI_API_KEY` and never saved in a file.)

## Using it

- Film from the side, whole body in frame, camera still. MP4, under 90 seconds.
- Upload, press "Analyze my squat", wait for the five steps, then read the annotated video and findings.
- Each finding shows its result, measurement, when it happened (time and frame), explanation, advice, source page
  and whether it is based on an observed image feature or an estimated landmark.

## Changing the rules live

`skill_rules.json` is read on every analysis, so editing it changes results without touching code:
- `criteria.A1.accepted_range_deg`: back angle range treated as correct (default 31 to 59 degrees).
- `criteria.H1.max_sideways_frac`: allowed sideways hip travel as a share of the rise (default 0.40).
- Wording, advice and source citations for every criterion are in the same file.

Save the file, upload a video again, and the new rule applies.

## Honest limits

- Numeric limits (back angle range, bar-path and hip-drive tolerances, depth margin) are this app's own engineering
  choices, tuned on a few videos. The reference document gives no numbers for them, and the app says so.
- A side view cannot show stance width and toe angle, eye gaze, grip and wrists, or knees tracking over the feet.
  The app lists these as not assessable.
- Pose estimation is unreliable when a large plate covers the body; the app then reports "cannot assess".
- Bar path uses the plate centre when a plate is found, otherwise the wrist as a stand-in.
- Hip drive looks only at the path of the hip dot and cannot tell whether the chest rose first.

## Submission documents

- [Build note](submission/BUILD_NOTE.md): what was built, architecture, time and cost, trade-offs, the app's own numeric choices, known limitations, evidence and disclosure.
- [AI-use log](submission/AI_USE_LOG.md): what was delegated, what was done by hand, and the mistakes caught.
- Common sample: the assignment's YouTube video, Back Squat (side view), https://www.youtube.com/shorts/TRvg083BrXY. It could not be downloaded in India, so it was screen-recorded and cropped; its run is described in the build note.
