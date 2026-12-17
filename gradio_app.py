"""Native Gradio entry point for Hugging Face Spaces. No Streamlit server needed."""

import csv
from datetime import datetime, timezone
from functools import lru_cache
import logging
import os
from pathlib import Path
import tempfile

import gradio as gr

from wasteDetection.inference import CONFIG, DETECTOR, ROOT, Classifier, get_points, read_photo

os.environ.setdefault("YOLO_AUTOINSTALL", "false")
HEADERS = ["Time (UTC)", "Model", "Result", "Top confidence", "Points"]
INTRO = "Choose a photo or a sample, then select **Scan waste**."
EMPTY = "## 0 points\nNo scans in this session."
EXAMPLES = [str(ROOT / "examples" / name) for name in ("foodcan.png", "drinkcan.png")]


@lru_cache(maxsize=2)
def load_model(detection):
    if detection:
        from wasteDetection.detector import Detector

        return Detector()
    return Classifier()


def predict(path, detection, history):
    """Return a result and new session history. Never put user photos in model state."""
    if not path:
        raise gr.Error("Add a photo or select a sample first.")
    if detection and not DETECTOR.is_file():
        raise gr.Error("The optional YOLOv5 model is not installed.")
    try:
        image = read_photo(Path(path).read_bytes())
    except (OSError, ValueError) as exc:
        raise gr.Error("Use a valid JPG, PNG or WebP up to 10 MB and 20 megapixels.") from exc
    try:
        hits = load_model(detection).predict(image)
    except Exception as exc:
        logging.exception("Could not run waste model")
        raise gr.Error("Model unavailable. Check the model files and server logs.") from exc
    if not hits:
        return "No objects above 50% confidence. Try a clearer photo.", None, history

    points = sum(get_points(hit.label) for hit in hits)
    label = ", ".join(hit.label.title() for hit in hits)
    confidence = f"{hits[0].confidence:.2%}"
    row = [datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
           "YOLOv5" if detection else "YOLOv8n-cls", label, confidence, points]
    boxes = None
    if detection:
        from wasteDetection.detector import annotate

        boxes = annotate(image, hits)
        details = "\n".join(f"- {hit.label.title()}: {hit.confidence:.2%}" for hit in hits)
        result = f"## Detected: {len(hits)} · +{points} points\n{details}"
    else:
        result = f"## {label}\n**{confidence} confidence** · +{points} points"
    return result, boxes, [row, *history]


def export_csv(rows, cache):
    # Create unique files within Gradio's managed cache, never a shared history.csv.
    Path(cache).mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=cache, prefix="waste-scans-",
                                     suffix=".csv", encoding="utf-8", newline="", delete=False) as f:
        writer = csv.writer(f)
        writer.writerow(HEADERS)
        writer.writerows(rows)
        return f.name


def scan(path, detection, history):
    result, boxes, rows = predict(path, detection, history)
    count = len(rows)
    points = sum(row[-1] for row in rows)
    summary = f"## {points} points\n{count} scan{'s' if count != 1 else ''} in this session."
    download = export_csv(rows, download_button.GRADIO_CACHE) if rows else None
    return (result, gr.update(value=boxes, visible=boxes is not None),
            rows, rows, summary, gr.update(value=download, interactive=bool(rows)))


def reset():
    return (None, INTRO, gr.update(value=None, visible=False), [], [], EMPTY,
            gr.update(value=None, interactive=False))


def photo_changed(photo):
    return INTRO, gr.update(value=None, visible=False), gr.update(interactive=bool(photo))


with gr.Blocks(title="Smart Waste Scanner", analytics_enabled=False, delete_cache=(900, 3600)) as demo:
    history = gr.State([])
    gr.Markdown("# Smart Waste Scanner\nIdentify a material from one photo and track your recycling points.")
    with gr.Row(equal_height=False):
        with gr.Column(scale=6, min_width=270):
            photo = gr.Image(label="Waste photo", sources=["upload", "webcam"],
                             type="filepath", image_mode=None, format="png", height=300,
                             buttons=["fullscreen"])
            detection = gr.Checkbox(label="Detect objects with YOLOv5", value=False,
                                    visible=DETECTOR.is_file())
            submit = gr.Button("Scan waste", variant="primary", interactive=False)
            gr.Examples(examples=EXAMPLES, inputs=photo, label="Try a sample",
                        cache_examples=False, run_on_click=False)
        with gr.Column(scale=5, min_width=270):
            with gr.Group(elem_id="result-panel"):
                gr.Markdown("### Scan result", elem_id="result-title")
                result = gr.Markdown(INTRO, elem_id="scan-result")
                annotated = gr.Image(label="Detected objects", visible=False, interactive=False)
            with gr.Group():
                score = gr.Markdown(EMPTY, elem_id="score")
            guide = "\n".join(f"| {name.title()} | +{pts} |" for name, pts in
                              sorted(CONFIG["waste_points"].items(), key=lambda item: -item[1]))
            gr.Markdown("### Material points\n| Material | Points |\n|:--|--:|\n" + guide,
                        elem_id="points-guide")
            gr.Markdown("The classifier always chooses one of these five materials, even for unrelated photos.")
    with gr.Accordion("Scan history", open=False):
        table = gr.Dataframe(headers=HEADERS, value=[], interactive=False, wrap=True,
                             show_label=False, datatype=["str", "str", "str", "str", "number"])
        with gr.Row():
            download_button = gr.DownloadButton("Download CSV", interactive=False)
            clear = gr.Button("Clear session")
    gr.Markdown("Photos are processed on the server. Download your history before leaving or refreshing.")
    outputs = [result, annotated, history, table, score, download_button]
    submit.click(scan, [photo, detection, history], outputs, concurrency_limit=1, api_name="scan")
    clear.click(reset, outputs=[photo, *outputs], api_visibility="private")
    gr.on([photo.change, detection.change], photo_changed, inputs=[photo],
          outputs=[result, annotated, submit], queue=False, api_visibility="private")


if __name__ == "__main__":
    demo.queue(max_size=16).launch(
        theme=gr.themes.Soft(primary_hue="emerald", neutral_hue="slate",
                             font=["system-ui", "sans-serif"]),
        css="""
        .gradio-container {max-width: 1000px !important; margin: auto;}
        #result-panel > .styler, #score {padding: 1.1rem; border-radius: 14px;}
        #result-panel > .styler {background: var(--block-background-fill); border: 1px solid var(--border-color-primary);}
        #scan-result {padding-top: .6rem;}
        #score {background: #074c3b;}
        #score h2, #score p {color: white;}
        #scan-result h2 {font-weight: 700; color: var(--primary-600);}
        #points-guide table {width: 100%; display: table; margin-top: .5rem; border: 0;}
        #points-guide :is(th,td) {border: 0; border-bottom: 1px solid var(--border-color-primary); padding: .5rem;}
        #points-guide :is(th,td):last-child {text-align: right; font-weight: 600;}
        button.primary {background: #087558 !important; color: white !important;}
        """,
        max_file_size=10 * 1024 * 1024,
        footer_links=[],
    )
