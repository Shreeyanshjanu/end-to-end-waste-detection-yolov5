"""Streamlit entry point. No dataset, external API or user database is required."""

import csv
from datetime import datetime, timezone
from hashlib import sha256
from io import StringIO
import logging

import streamlit as st

from wasteDetection.inference import CONFIG, DETECTOR, ROOT, Classifier, get_points, read_photo

st.set_page_config(page_title="Smart Waste | Scanner", layout="wide")
st.html("""
<style>
.stMainBlockContainer {max-width:1080px; padding:2rem 2rem 4rem;}
header[data-testid="stHeader"] {background:transparent; height:0;}
.brand {letter-spacing:-.045em;font-size:1.45rem;font-weight:750;color:#085740}
.mast {display:flex;align-items:center;justify-content:space-between;
       border-bottom:1px solid #d3e1d8;padding-bottom:1rem;margin-bottom:.7rem}
.score {font-size:.94rem; color:#075440;background:#dff2e5;padding:.42rem .95rem;
        border-radius:2rem;font-weight:600}
.headline {font-size:clamp(2rem,4vw,2.7rem);font-weight:700;letter-spacing:-.045em;
           line-height:1.12;margin:0 0 .45rem}
.deck {color:#50675d;margin:0 0 .9rem;line-height:1.5}
.st-key-inputPanel,.st-key-resultPanel {background:white;padding:1.45rem!important;
         border-radius:1.2rem!important;border:1px solid #d8e4dc!important}
.st-key-inputPanel h3,.st-key-resultPanel h3 {letter-spacing:-.025em;font-size:1.24rem;padding:0 0 .6rem}
.st-key-resultPanel [data-testid="stImage"] img {max-height:290px;object-fit:contain}
.st-key-inputPanel [data-testid="stImage"] img {height:90px;object-fit:contain}
[data-testid="stFileUploaderDropzone"] {border:1.5px dashed #9dbcae;padding:1.3rem .95rem;
        display:flex;flex-direction:column;align-items:center;justify-content:center;
        height:auto!important;min-height:9rem;gap:.7rem}
.summary {display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;
          background:#e2f4e9;padding:1rem;border-radius:.75rem;gap:.5rem;color:#054e3a}
.summary strong {font-size:1.3rem;letter-spacing:-.025em}
.summary span {font-size:.92rem}
.stButton button[kind="primary"] {min-height:3rem;font-weight:650}
@media(max-width:700px){
 .stMainBlockContainer {padding:1.3rem 1rem 3rem}
 .st-key-inputPanel,.st-key-resultPanel {padding:1rem!important}
 .st-key-inputPanel [data-testid="stHorizontalBlock"] {flex-wrap:nowrap}
 .st-key-inputPanel [data-testid="stColumn"] {min-width:0}
 .brand {font-size:1.25rem} .score {font-size:.83rem}
}
</style>
""")


@st.cache_resource
def load_model(detection):
    if detection:
        from wasteDetection.detector import Detector
        return Detector()
    return Classifier()


def reset_session():
    st.session_state.history = []
    st.session_state.result = None
    st.session_state.example = "Drink can"
    st.session_state.generation += 1


def as_csv(history):
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(history[0]))
    writer.writeheader()
    writer.writerows(history)
    return stream.getvalue()


def scan(image, identity, detection):
    with st.spinner("Scanning photo…"):
        try:
            hits = load_model(detection).predict(image)
        except Exception:
            logging.exception("Could not run the selected waste model")
            st.error("Model unavailable. Check the model file and server logs, then try again.")
            return
    points = sum(get_points(hit.label) for hit in hits)
    if hits:
        st.session_state.history.insert(0, {
            "Time (UTC)": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "Model": "YOLOv5" if detection else "YOLOv8n-cls",
            "Result": ", ".join(hit.label for hit in hits),
            "Top confidence": f"{hits[0].confidence:.2%}",
            "Points": points,
        })
    st.session_state.result = (identity, hits, points)


state = st.session_state
if "history" not in state:
    state.generation = 0
    reset_session()

examples = {"Drink can": "drinkcan.png", "Food tin": "foodcan.png"}
header = st.empty()
detection = False
if DETECTOR.is_file():
    detection = st.toggle("Detect individual objects with YOLOv5")
description = (
    "Find waste items in a photo. Each detected object earns 2 points."
    if detection else "Photograph one item to identify its material and earn recycling points."
)
st.html(f'<h1 class="headline">Waste scanner</h1><div class="deck">{description}</div>')

left, right = st.columns([1, 1.08], gap="medium")
with left, st.container(key="inputPanel", border=True):
    st.subheader("Choose a photo", anchor=False)
    method = st.segmented_control(
        "Photo source", ["Upload", "Camera"], default="Upload",
        format_func=lambda item: ":material/upload: Upload" if item == "Upload" else ":material/photo_camera: Camera",
        label_visibility="collapsed", width="stretch", key=f"source{state.generation}",
    )
    if method == "Camera":
        photo = st.camera_input("Take a photo", key=f"camera{state.generation}")
        st.caption("If camera access is blocked, open the app directly or upload a photo.")
    else:
        photo = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"],
                                 label_visibility="collapsed", key=f"file{state.generation}")
    st.markdown("**Try a sample**")
    for column, (label, filename) in zip(st.columns(2), examples.items()):
        with column:
            st.image(str(ROOT / "examples" / filename), width="stretch")
            if st.button(label, width="stretch"):
                state.example = label
                state.generation += 1
                st.rerun()

with right, st.container(key="resultPanel", border=True):
    if photo is None and method == "Camera":
        st.subheader("Photo preview", anchor=False)
        st.info("Take a photo to preview it here.")
    else:
        if photo is None:
            data = (ROOT / "examples" / examples[state.example]).read_bytes()
            caption = f"Sample · {state.example}"
        else:
            data = photo.getvalue()
            caption = "Camera photo" if method == "Camera" else "Uploaded photo"
        identity = (sha256(data).hexdigest(), detection)
        try:
            image = read_photo(data)
        except ValueError as error:
            st.error(str(error))
        else:
            title = st.empty()
            preview = st.empty()
            controls = st.empty()
            if not state.result or state.result[0] != identity:
                title.subheader("Photo preview", anchor=False)
                preview.image(image, caption=caption, width="stretch")
                if controls.button("Scan waste", icon=":material/center_focus_strong:",
                                   type="primary", width="stretch", key=str(identity)):
                    scan(image, identity, detection)
            if state.result and state.result[0] == identity:
                controls.empty()
                _, hits, points = state.result
                title.subheader("Scan result", anchor=False)
                if detection:
                    from wasteDetection.detector import annotate
                    image = annotate(image, hits)
                preview.image(image, caption=caption, width="stretch")
                if not hits:
                    st.info("No objects above 50% confidence. Try another angle or better light.")
                else:
                    label = hits[0].label.title() if len(hits) == 1 else f"{len(hits)} objects"
                    st.html(f'<div class="summary"><strong>{label}</strong>'
                            f'<span>{hits[0].confidence:.2%} {"top " if detection else ""}confidence</span>'
                            f'<b>+{points} pts</b></div>')
                    if detection:
                        for hit in hits:
                            st.write(f"{hit.label} · {hit.confidence:.2%}")
                if st.button("New scan", icon=":material/refresh:", width="stretch"):
                    state.generation += 1
                    state.result = None
                    st.rerun()

total = sum(row["Points"] for row in state.history)
header.html(f'<div class="mast"><div class="brand">Smart Waste</div>'
            f'<div class="score">{total} session points</div></div>')
with st.expander(f"Scan history ({len(state.history)})", icon=":material/history:"):
    if state.history:
        st.dataframe(state.history, hide_index=True, width="stretch")
        with st.container(horizontal=True):
            st.download_button("Download CSV", as_csv(state.history), "waste-scans.csv",
                               "text/csv", icon=":material/download:", on_click="ignore")
            st.button("Clear session", on_click=reset_session, icon=":material/delete:")
    else:
        st.caption("Scan an item to start your history. Points and results last for this session only.")

if detection:
    st.caption("YOLOv5s · 13 object types · 50% confidence threshold · 2 points per detection.")
else:
    rewards = " · ".join(f"{key.title()} +{value}" for key, value in sorted(CONFIG["waste_points"].items()))
    st.caption(f"YOLOv8n-cls  /  {rewards}")
    st.caption("This model always picks one of these five materials, even for unrelated photos.")
