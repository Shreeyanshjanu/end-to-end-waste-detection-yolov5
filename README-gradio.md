---
title: Smart Waste Scanner
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: "6.33.1"
python_version: "3.12"
app_file: gradio_app.py
suggested_hardware: cpu-basic
short_description: Identify waste from a photo and track recycling points.
tags:
  - image-classification
  - object-detection
  - recycling
  - yolov5
---

# Smart Waste Scanner | Gradio

Upload a clear photo of one item, use a webcam, or select a sample. Click **Scan waste** to see the predicted material, confidence and earned points. The food tin sample should return **Metal** and **15 points**.

This is the native Gradio edition of [Smart Waste Scanner](https://github.com/Shreeyanshjanu/end-to-end-waste-detection-yolov5). It shares the Streamlit version's Python inference modules, checkpoint and scoring configuration. It needs no Dockerfile, API key, database or training dataset.

## Deploy later on Hugging Face

1. If starting with the full GitHub repository, run `python package_space.py --sdk gradio`. If you already have **Smart-Waste-Gradio.zip**, skip the packaging step.
2. Extract the ZIP. Check that `gradio_app.py`, `README.md`, `requirements.txt`, `requirements-inference.txt`, `config.json` and the folders `models/`, `wasteDetection/` and `examples/` are at the top level.
3. Open [Create a new Space](https://huggingface.co/new-space). Pick **Gradio**, **CPU Basic**, and your preferred visibility. Use a blank Space.
4. Upload the **contents** of the extracted folder to the Space root, replacing the template README and requirements. Keep the subfolders intact. The ZIP itself cannot be used as an app entry point.
5. Commit the files and check the build logs. When the app loads, select the food tin and click **Scan waste**. Expand **Scan history** to verify the 15 points.

The [Gradio SDK](https://huggingface.co/docs/hub/main/spaces-sdks-gradio) uses the [YAML block at the start of this file](https://huggingface.co/docs/hub/spaces-config-reference). The entry point is `gradio_app.py`, not the Streamlit `app.py`. If copying files manually from GitHub, rename `README-gradio.md` to `README.md` and `requirements-gradio.txt` to `requirements.txt` on the Space. The ZIP already does this.

Alternatively, after creating your Gradio Space, use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/main/guides/cli) inside the extracted folder, substituting your Space ID:

```bash
python -m pip install -U huggingface_hub
hf auth login
hf upload YOUR_USERNAME/YOUR_SPACE . . --repo-type space
```

## Run locally

Use Python 3.12. Start a terminal inside the extracted folder and run:

```bash
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python gradio_app.py
```

From the **full GitHub checkout** install `requirements-gradio.txt` instead. Open the local URL printed by Gradio. The first scan loads the model on CPU. Run `python -m unittest discover -s tests -v` to check the classifier, point calculations, image handling, session logic, CSV export and optional detector post-processing. The Streamlit-only test is skipped when Streamlit is not installed.

## Models and limits

- **Included:** The [companion mobile project's](https://github.com/Shreeyanshjanu/waste-detection-yolov6-fastapi-flutter) YOLOv8n-cls classifier at `models/best.pt` predicts a single material. Class scores are not a guarantee of correct sorting. The classifier will still choose a material for an unrelated image.
- **Points:** Metal 15, glass 12, plastic 10, cardboard 8 and paper 8. Edit `config.json` to adjust rewards. Repeated scans can earn points; these are demo values.
- **Optional YOLOv5s:** To detect individual objects, add your trusted 13-class YOLOv5 ONNX export at `models/waste.onnx` and restart. Keep the bundled classifier in place. This adds a detector checkbox and annotated output. The trained YOLOv5 checkpoint is not included.
- **Detector export:** In the YOLOv5 training directory, run `python export.py --weights runs/train/yolov5s_results/weights/best.pt --imgsz 416 --batch-size 1 --opset 12 --include onnx --device cpu`. Copy the resulting ONNX file to the path above. The expected raw output is `[1,N,18]` with the original notebook's 13 labels. Confidence must exceed 50%; class-aware NMS uses IoU 0.45. Each detected item earns 2 points by default.
- **Images:** Use JPG, PNG or WebP up to 10 MB and 20 megapixels. If the embedded camera is blocked, open the Space app directly in a secure browser window and allow webcam access, or upload a photo instead.
- **Privacy:** The server processes photos, and Gradio temporarily caches uploaded files and CSV exports. The app schedules cache cleanup every 15 minutes for files older than an hour. History uses per-session state, not a shared account database. Download the CSV before refreshing or clearing your session. Clear session resets results and points; it is not an immediate cache purge.

## Troubleshooting

| Problem | Check |
|---|---|
| Space expects Docker or runs the wrong file | Use this ZIP's README at the root with `sdk: gradio` and `app_file: gradio_app.py`. |
| Missing package during build | Upload both requirements files and all three Python files inside `wasteDetection/`. |
| Classifier cannot load | Restore the original binary `models/best.pt`. A different checkpoint or a Git LFS pointer will fail the checksum. |
| No YOLOv5 checkbox | The optional `models/waste.onnx` is absent. The five-material classifier still works. |

Project by Shreeyansh Janu. See [LICENSE](LICENSE) for the repository terms. Review [Ultralytics licensing](https://ultralytics.com/license) and applicable model and image rights before redistribution.
