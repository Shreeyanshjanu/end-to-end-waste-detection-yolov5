---
title: Smart Waste Scanner
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
suggested_hardware: cpu-basic
short_description: Scan waste photos, identify materials and track recycling points.
tags:
  - streamlit
  - image-classification
  - object-detection
  - yolov5
  - recycling
---

# Smart Waste Scanner

Scan a photo of one waste item, see its predicted material and confidence, and track points in your browser session. Choose native Gradio or Streamlit with Docker on Hugging Face Spaces. Both apps use the same Python inference code and weights. Neither needs a Flutter build, separate FastAPI server, external database, dataset download or API key for inference.

**Try it:** Select **Food tin** and press **Scan waste**. The bundled model should return **Metal** and add **15 points**. Open **Scan history** to download your results as CSV.

![Streamlit scanner showing the food tin classified as metal and 15 points](docs/scanner.png)

## Which model is running?

The [YOLOv5 project](https://github.com/Shreeyanshjanu/end-to-end-waste-detection-yolov5) and the [Flutter and FastAPI project](https://github.com/Shreeyanshjanu/waste-detection-yolov6-fastapi-flutter) use different models. The first contains a training notebook but not its trained checkpoint. The second contains the five-material classifier used by the mobile app.

| Mode | Model file | What you get |
|---|---|---|
| Material classification (included) | `models/best.pt` | YOLOv8n-cls, one label per photo, confidence and points. No bounding boxes. |
| Object detection (optional) | `models/waste.onnx` | YOLOv5s, 13 object types, boxes and confidence for each detection. The switch appears only when this file exists. |

The classifier is the mobile backend's checkpoint, not a renamed YOLOv5 detector. The Python path retains `YOLO.predict`, `probs.top1`, `probs.top1conf` and the original point mapping. The checkpoint and `config.json` came from the companion project at commit `5d89ae36b087a06cff3173bac6424628b0874516`. The app verifies the checkpoint's SHA-256 before loading it.

## Deploy with Gradio (no Docker)

From the full GitHub checkout, run **`python package_space.py --sdk gradio`**. Extract `Smart-Waste-Gradio.zip`, create a [Gradio Space](https://huggingface.co/new-space) on CPU Basic and upload the extracted contents to its root. Do not upload the ZIP itself or the repository's Docker README.

The package uses `gradio_app.py` as its entry point. It renames `README-gradio.md` to `README.md` and `requirements-gradio.txt` to `requirements.txt` so Hugging Face selects Gradio instead of Docker. See the [Gradio deployment guide](README-gradio.md) for the exact files and settings.

To run from a full checkout in a Python 3.12 virtual environment:

```bash
python -m pip install -r requirements-gradio.txt
python gradio_app.py
```

To run from the **extracted Gradio ZIP**, install `requirements.txt` instead. The Streamlit-only ZIP does not contain the Gradio app.

## Deploy with Streamlit (Docker)

Hugging Face [recommends Docker for Streamlit](https://huggingface.co/docs/hub/spaces-sdks-streamlit). The [Docker Space configuration](https://huggingface.co/docs/hub/spaces-sdks-docker) at the top of this file and the Dockerfile both use port **7860**. Keep the YAML block at the very start of the README.

1. If you have the full repository, run `python package_space.py` from its root. If you already have `Smart-Waste-Space.zip`, skip this step.
2. Extract the ZIP. Make sure `app.py`, `README.md`, `Dockerfile` and the hidden `.streamlit` folder are at the same level.
3. Open [Create a new Space](https://huggingface.co/new-space). Choose a name and visibility, select **Docker**, choose a blank template and select **CPU Basic**.
4. Upload the **contents** of the extracted directory to the Space root, keeping the subfolders. Replace the template README and Dockerfile. Do not upload the ZIP itself or a parent directory.
5. Commit the files, follow the build logs, then open **App**. Test **Food tin → Scan waste → Metal**.

### Alternative: upload from a terminal

After creating the Docker Space, open a terminal **inside the extracted folder**. Replace `YOUR_USERNAME/YOUR_SPACE` with the actual Space ID. Use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/main/guides/cli) so hidden files and binary weights are included.

```bash
python -m pip install -U huggingface_hub
hf auth login
hf upload YOUR_USERNAME/YOUR_SPACE . . --repo-type space
```

The CLI needs write access to your Space. Never commit a token or put it in the Dockerfile. Re-run the packaging and upload steps after changes. The packaging script uses an explicit file list and excludes the notebooks, training samples, logs, environments and local secrets.

## Run locally

Use Python 3.12. From the extracted bundle or a checkout containing this README:

```bash
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.port 7860
```

Open [localhost:7860](http://localhost:7860). The first scan loads the checkpoint into memory; later scans reuse the model. Restart Streamlit after editing application files because file watching is disabled for deployment.

### Run with Docker

```bash
docker build -t smart-waste .
docker run --rm -p 7860:7860 smart-waste
```

The container runs as UID 1000 and installs CPU PyTorch, headless OpenCV, Ultralytics, Streamlit and ONNX Runtime. It validates the bundled classifier during the build. The entry point listens on `0.0.0.0:7860`.

## Using the scanner

1. Upload a JPG, PNG or WebP image, take a camera photo, or choose one of the two samples. The limit is 10 MB and 20 megapixels. Use one well-lit item for classification.
2. Check the preview and select **Scan waste**. The app corrects image orientation, converts to RGB and runs inference on the server CPU.
3. Read the result and select **New scan** to scan again. Opening the history panel does not award points again.
4. Expand **Scan history** to view the UTC time, model, labels, top confidence and points. Download CSV before refreshing or clearing the session.

| Material | Cardboard | Glass | Metal | Paper | Plastic |
|---|---:|---:|---:|---:|---:|
| Points | 8 | 12 | 15 | 8 | 10 |

These values are in `config.json`. The optional detector uses the fallback of 2 points for each detected object, since its object names do not match the material keys. No detections means no points.

**Limitations:** The classifier always chooses one of five materials. It can give a high score to a wrong label on food, people, empty backgrounds or mixed waste. Confidence is not accuracy, proof of recycling or a local disposal recommendation. Repeated scans can earn points; these are demonstration points, not verified rewards.

**Privacy:** Images are sent to the running Streamlit server for inference. The app does not write uploads to its own image library or database. History stores result metadata in session state, not photos. Refreshing, disconnecting or restarting may clear it. The mobile app's phone registration, facial login, JWTs, shared database and persistent balances are not part of this public demo. Never upload the mobile database or user records to a Space.

## Enable the original YOLOv5 detector

Use the **trained YOLOv5s checkpoint** from the Colab run, not the bundled five-class `models/best.pt`. In a matching YOLOv5 training environment, export a static, batch-one, float32 ONNX model without embedded NMS. The notebook used YOLOv5 revision `88af13e3`.

```bash
# In the yolov5 directory used for training:
python -m pip install onnx
python export.py --weights runs/train/yolov5s_results/weights/best.pt --imgsz 416 --batch-size 1 --opset 12 --include onnx --device cpu
```

1. Copy the generated `runs/train/yolov5s_results/weights/best.onnx` to **`models/waste.onnx`** next to the bundled classifier. Keep both files.
2. Restart locally, or regenerate the ZIP and upload the new files to the Space.
3. Turn on **Detect individual objects with YOLOv5**. If there is no switch, check the exact filename, case and location.

The adapter expects input `[1, 3, 416, 416]` and raw output `[1, N, 18]` (four box coordinates, objectness and 13 class scores). It resizes with padding, multiplies objectness by the best class score, filters above 0.50, applies per-class non-maximum suppression at IoU 0.45 and maps boxes back to the original photo.

Class IDs in order, starting at zero:

```text
banana, chilli, drinkcan, drinkpack, foodcan, lettuce, paperbag,
plasticbag, plasticbottle, plasticcontainer, sweetpotato, teabag, tissueroll
```

Only use trusted model files. The app checks class order when the ONNX export includes names. If metadata is absent, verify the order yourself before deploying.

## Original pipeline and experiment

The full GitHub repository retains the original Python package, notebooks, flowcharts and sample folders. These training resources are intentionally omitted from the smaller deployment ZIP.

| Path | Purpose |
|---|---|
| `gradio_app.py`, `README-gradio.md` | Native Gradio UI and its Hugging Face configuration |
| `requirements-inference.txt` | CPU inference dependencies shared by both apps |
| `app.py`, `.streamlit/config.toml` | Streamlit UI, camera, uploads, session history and CSV |
| `wasteDetection/inference.py` | Image checks, CPU classifier, checkpoint verification and scoring |
| `wasteDetection/detector.py` | Optional YOLOv5 ONNX inference and box drawing |
| `prepare_data.py`, `wasteDetection/pipeline/` | Original ingestion and validation entry point, separate from the web app |
| `wasteDetection/components/`, `entity/`, `constant/` | Data preparation steps, configuration and artifact definitions |
| `research/waste_detection.ipynb` | Colab experiment, training output and example detection command |
| `research/trials.ipynb`, `flowcharts/` | Download experiments and pipeline diagrams |
| `New folder/` | Small example dataset, not the training benchmark |
| `Dockerfile`, `.dockerignore`, `package_space.py` | Runtime image and reproducible upload bundle |
| `tests/test_scanner.py` | Offline model, input, scoring and post-processing tests |

### Data preparation versus training

The old `app.py` invoked `TrainPipeline`. That entry point is now `python prepare_data.py`. In a **separate** virtual environment, install `gdown from-root PyYAML` for this step. The original dependency list is retained in `requirements-training.txt` for reference; it is not the Space runtime.

The pipeline downloads the configured Drive archive, extracts it under `artifacts/` and writes a validation status. It needs permission to access the original dataset. It does **not** train or export a model. The original validation loop only reflects the last entry checked, so independently confirm `train/`, `valid/` and `data.yaml` before training.

Do not benchmark on the nine images under `New folder/train`: the validation images duplicate them, and the sample label IDs do not consistently match the 13-class YAML. Use the full dataset with correct labels and non-overlapping splits. The notebook also writes a custom YAML and references a different path in its training cell; make sure `--cfg` points to the file you created.

### Recorded YOLOv5 results

The saved notebook output reports 50 epochs with YOLOv5s, 416-pixel input, batch size 16, and validation on 459 images containing 702 objects. These are historical results from the notebook, **not** a new evaluation of the bundled classifier or this Streamlit app.

| Precision | Recall | mAP@0.50 | mAP@0.50:0.95 |
|---:|---:|---:|---:|
| 0.966 | 0.965 | 0.978 | 0.899 |

## Tests and troubleshooting

```bash
python -m pip check
python -m unittest discover -s tests -v
```

Tests run the real classifier on the sample images, check corrupt and oversized files, verify orientation and points, and exercise YOLOv5 box decoding with synthetic predictions. They do not measure accuracy on the missing YOLOv5 checkpoint.

| Symptom | What to check |
|---|---|
| Build cannot find a file | Upload the extracted contents at the root, including `.streamlit/config.toml`, both examples and the binary `models/best.pt`. |
| Classifier integrity check fails | Restore the original checkpoint. An HTML download page, a Git LFS pointer or YOLOv5 weights will fail the checksum. |
| Space starts but the app is unreachable | Verify `sdk: docker`, `app_port: 7860` and the Streamlit command in the Dockerfile. |
| Camera is blocked | Open the app directly over HTTPS and allow camera access, or use Upload. |
| Wrong label or no detection | Use a clear, centered subject. Check the selected model and expected class list. |
| Only one material appears | This is normal in classification mode. Multiple boxes require the separate ONNX detector. |

## Credits and license

Project by Shreeyansh Janu. See [LICENSE](LICENSE) for the repository's MIT terms. The bundled classifier comes from the author's companion project; third-party software, models and sample images may have separate terms. Review [Ultralytics licensing](https://ultralytics.com/license) and dataset rights before redistribution or commercial use.
