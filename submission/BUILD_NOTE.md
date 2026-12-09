# Squat Check: Build Note

Submission for the AI squat analysis assignment. Prepared 9 December 2026.

**Repository:** https://github.com/koustabhkrishna/squat-analysis

## What was built

A local web app (Streamlit) that takes a side-view video of a barbell squat set, finds each repetition and its bottom, draws the movement on an annotated video, and writes per-repetition findings from an editable skill file derived from the reference document. Each finding gives the repetition, the criterion with its reference page, a result (meets standard, does not meet standard, or cannot assess), the time and frame, the measurement, an explanation, and advice quoted from the reference. Where the video does not show enough, the app says so instead of guessing.

**Criteria assessed from a side view:** squat depth (D1), back angle (A1), vertical bar path (B1) and hip drive (H1, hip path only). **Listed as not assessable from a side view:** stance and toe angle, eye gaze, grip and wrists, knees tracking over the feet.

## Architecture

| Part | File | Job |
| --- | --- | --- |
| Interface | `app.py` | Upload, five-step progress status, annotated video, summary and findings |
| Pipeline | `analyze.py` | Runs the measurements per rep, builds one evidence record, draws the annotated video |
| Video and pose | `squat_core.py` | Reads frames, runs the pose model once, finds rep bottoms from hip height |
| Measurements | `back_angle.py`, `bar_tracker.py`, `hip_drive.py` | One module each |
| Findings | `findings.py` | Turns evidence into findings using the skill file |
| Skill | `skill_rules.json` | Criteria, source pages, standard as written, result wording, advice, editable numbers |

**Flow:** upload, pose on every frame, rep detection, per-rep measurements, evidence record, findings from templates, annotated video plus findings page.

## Model and tool choices

- **Pose:** MediaPipe Pose Landmarker (full model), run locally.
- **Video and bar tracking:** OpenCV (plate found by circle detection near the lifter's hip; the wrist is used as a labelled stand-in for the bar when no plate is found).
- **Interface:** Streamlit. One local Python app, no separate front end or back end.
- **Annotated video:** OpenCV drawing, re-encoded to H.264 with imageio-ffmpeg so browsers can play it.
- **No language model is called at runtime.** Every sentence in a finding comes from fixed wording in `skill_rules.json`; only numbers, frames, pages and reasons are filled in from the measurements. This grounds the claims by construction and lets a rule be changed without touching code. An optional model rewrite layer was considered and not built.

## Time and cost

- **Actual time:** about 20 hours of active work spread over several days, with long breaks (estimate by the builder, not a timer). The assignment suggested 4 to 6 hours. The excess is mostly because the builder is non-technical and set up Python, the pose model and Git from scratch, and because results were checked by eye against the video instead of trusted.
- **Build cost:** zero. Only free tools were used and no money was spent.
- **Cost per video:** zero. Analysis runs on the user's own computer and calls no paid service. A Gemini API key was created during development but is not used by the app.
- **What would fit in 6 hours:** depth, bar path and the skill file; leave out hip drive, the back angle range and the per-rep bar path tuning.

## Key trade-offs

- **Honesty over coverage.** The skill file allows only three results and never invents a threshold. Where the reference gives no number, the app reports the measurement and labels any limit as its own choice.
- **Local and free over hosted.** A hosted version would need a server for video processing. A reproducible local launch is documented in the README.
- **Templates over a language model.** Safer and cheaper, but the wording is less flexible.
- **Narrow set of rules.** Four criteria that a side view can measure, chosen with a MoSCoW pass. The others are listed as future work.

## Numeric choices that are the app's own (not from the reference)

The reference gives no numbers for these. Each was tuned on a few videos and is labelled as an engineering choice in the app.

- Back angle treated as correct: 31 to 59 degrees (45 plus or minus 14, around the reference's teaching example of about 45). Editable in `skill_rules.json`.
- Hip drive: sideways hip travel up to 40% of the rise. Editable in `skill_rules.json`.
- Bar path: sideways spread up to 30% and up-and-down travel up to 70% of body height, per rep, found in at least 60% of the rep's frames.
- Depth: a band of 25% of thigh length around the knee line is reported as almost at standard and is not called a pass or a fail.
- Shoulder steadiness limit for back angle: 15% of torso length, measured relative to the hip.
- Rep detection: minimum drop of 45% of the hip range.
- Rep detection range: the hip range that sets that minimum ignores the most extreme 3% of frames at each end, and two bottoms less than a second apart (or without a real rise between them) count as one rep, keeping the deepest.
- Which side of the body to read: the right side is used when its average visibility beats the left by more than 0.05.

## Known limitations

- **Plates over the body.** A large near-side plate hides the shoulder and hip, and the pose model guesses. On the two plate videos depth, back angle and hip drive came out as cannot assess, which is the intended behaviour.
- **Depth is a stand-in.** The reference test is the hip crease below the top of the kneecap. The app compares hip joint to knee joint. On the clean clip every rep landed in the almost-at-standard band, so the app has not shown a clear depth pass or fail on any video.
- **Rep 3 bar path (green plate video)** passes on the numbers, but the builder judged that rep to track less well by eye. Its pass is unconfirmed.
- **Right-facing lifters.** The pose model reads the side nearest the camera well and guesses on the far side, and the first version of the app read only the left side. On a mirrored copy of the green-plate video this gave 1 rep instead of 3. The app now picks the better-seen side automatically and uses a more robust rep count. On mirrored copies of both clips the rep counts match the originals (3 and 4). This was tested on mirrored copies of two existing clips and on the common sample, where the lifter really faces right, but not on a clean right-facing clip. **The bar path on a right-facing plate video is still weaker:** on the mirrored green-plate video rep 1 could not be assessed (plate found in 42 of 80 frames) and reps 2 and 3 showed 19% and 24% sideways drift against about 10% on the original. The plate search now works out which way the lifter faces, which helped rep 2 only a little. The likely cause is that the search box is placed from the hip dot, which the pose model often misplaces behind a plate, but this was not confirmed.
- **Bar path with no plate** uses the wrist, which is the hand path and not the bar path.
- **Hip drive** looks only at the path of the hip dot. The reference's named mistake, lifting the chest instead of driving the hips, needs the shoulder and is not checked.
- **Tested on few videos**, all screen recordings, mostly with the lifter facing left; right-facing was tested on mirrored copies and on the common sample. Not tested on original phone video.
- **Page numbers** in the skill file were read from extracted text and need a spot-check against the PDF images.
- **Common sample:** the YouTube video could not be downloaded in India, so it was screen-recorded and cropped to the video area. Its run is in the evidence section below.

## Evidence

All runs below were made with the finished app.

- **Common sample:** the assignment's video, Back Squat (side view), https://www.youtube.com/shorts/TRvg083BrXY. It could not be downloaded in India, so it was screen-recorded and cropped to the video area. The lifter faces right with a large plate in front of his chest. Raw recording: 2 reps found, 8 checks, 1 almost at standard and 7 that could not be assessed. Cropped version: 2 reps, 8 checks, 2 with a clear result (rep 1 hip drive, rep 2 bar path), 2 almost at standard (depth on both reps) and 4 that could not be assessed (back angle on both reps, rep 1 bar path, rep 2 hip drive). Cropping gave the pose model a closer view; where the plate hides the body the app still says cannot assess. Other clips used during development: `squat 1st sample.mp4`, `squat 2nd sample.mp4`, `now2 cropped.mp4` and `now2 cropped flipped.mp4`.
- **Clean clip** (`now2 cropped.mp4`, bare bar, 4 reps): reps found correctly; depth almost at standard on all four; back angle measured 54.5, 64.8, 53.3 and 63.5 degrees; bar path from the wrist; hip drive within the limit on all four. A mirrored copy (right side read) also gave 4 reps with the same split of results; back angle 57.2, 65.6, 56.6 and 63.3 degrees.
- **Difficult recording** (plate over the body): `squat 2nd sample.mp4`, 3 reps, left side read. Bar path from the plate centre passed on all three reps (sideways drift 10%, 9% and 20% of body height). Depth and back angle could not be assessed on any rep, and hip drive on two of three, with the reasons shown. The mirrored copy also gave 3 reps; its rep 1 bar path could not be assessed (plate found in 42 of 80 frames) and reps 2 and 3 passed with 19% and 24% drift.

## Disclosure of mocked and manual parts

- Nothing is mocked. The flow runs on a newly uploaded video.
- One manual step: the pose model file must be downloaded once (see the README).
- Hosting was not done. The app runs locally.
