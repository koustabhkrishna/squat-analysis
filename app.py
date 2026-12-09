import os
import shutil
import tempfile

import cv2
import streamlit as st

from analyze import analyze
from findings import build_report, load_json, RULES_FILE

MAX_SECONDS = 90     # longer videos are refused, to keep the analysis time reasonable

st.set_page_config(page_title="Squat Check", layout="wide")
st.title("Squat Check")
st.write("Upload a side-view video of a barbell squat set and get feedback "
         "grounded in one reference document. Where the video does not show "
         "enough, the app says so instead of guessing.")

with st.expander("Recording requirements", expanded=True):
    st.markdown(
        "- Film from the **side**, with the whole body in frame.\n"
        "- Keep the camera still, at about hip height.\n"
        "- The shoulder, hip and knee should not be hidden by the near-side plate.\n"
        "- Trim the video so it covers only the set.\n"
        "- Format: MP4. Short sets work best (under 90 seconds)."
    )

st.caption("How this works: the video is measured by a pose model and a few image checks. The wording of each "
           "finding comes from fixed rules and templates in the skill file (skill_rules.json), which is "
           "derived from the reference document. No AI model writes the findings, and nothing is sent "
           "to any online service.")

uploaded = st.file_uploader("Choose a video", type=["mp4"])


def video_seconds(path):
    """Length of the video in seconds, or None if it cannot be read."""
    cap = cv2.VideoCapture(path)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if fps and fps > 0 and frames and frames > 0:
            return frames / fps
        return None
    finally:
        cap.release()


if uploaded is not None:
    st.video(uploaded)
    if st.button("Analyze my squat"):
        work_dir = tempfile.mkdtemp()
        path = os.path.join(work_dir, "input.mp4")
        video_out = os.path.join(work_dir, "annotated.mp4")
        with open(path, "wb") as fh:
            fh.write(uploaded.getvalue())
        try:
            seconds = video_seconds(path)
            if seconds is not None and seconds > MAX_SECONDS:
                st.error(f"This video is {seconds:.0f} seconds long. Please trim it to the set "
                         f"itself, under {MAX_SECONDS} seconds, and upload it again.")
            else:
                try:
                    with st.status("Analyzing your video. This can take a few minutes.", expanded=True) as status:
                        def show(text):
                            status.write(text)
                        evidence = analyze(path, video_out, progress=show)
                        show("Writing the findings...")
                        rules = load_json(RULES_FILE)
                        report = build_report(evidence, rules)
                        video_bytes = None
                        if evidence.get("annotated_video") and os.path.exists(evidence["annotated_video"]):
                            with open(evidence["annotated_video"], "rb") as fh:
                                video_bytes = fh.read()
                        status.update(label="Analysis finished", state="complete", expanded=False)
                except Exception as e:
                    st.error("Sorry, this video could not be analyzed. "
                             "Check that it is a normal MP4 with a person in view.")
                    st.caption(f"Technical detail: {e}")
                else:
                    if evidence["reps_found"] == 0:
                        st.warning("No squat repetitions were found in this video, so there is nothing to "
                                   "check. Make sure the whole body is in frame from the side and the video "
                                   "shows at least one full squat.")
                    else:
                        if video_bytes is not None:
                            st.subheader("Annotated video")
                            if evidence.get("annotated_video_playable"):
                                st.video(video_bytes, format="video/mp4")
                            else:
                                st.warning("The annotated video was made, but it could not be converted to a "
                                           "format browsers play. You can download it and open it in a "
                                           "video player.")
                                st.download_button("Download annotated video", video_bytes,
                                                   file_name="annotated.mp4", mime="video/mp4")
                            st.caption("Green lines: shoulder, hip, knee and ankle as estimated by the pose "
                                       "model. Yellow line: the bar path inside each rep (the plate centre, "
                                       "or the wrist as a stand-in when no plate is found).")

                        st.subheader("Summary")
                        st.write(report["overall"])
                        st.subheader("Findings")
                        for f in report["findings"]:
                            label = f"Rep {f['rep']}" if f["rep"] is not None else "Whole video"
                            with st.expander(f"{label}: {f['criterion']} ({f['label']})"):
                                st.write(f["text"])
                                st.write("**What to do next:** " + f["advice"])
                                if f["when"]:
                                    st.caption(f"When: {f['when']}")
                                st.caption(f"Source: {f['source']}")
                                if f["basis"]:
                                    st.caption(f"Based on: {f['basis']}")
                        st.info(report["not_assessable_note"])
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)