"""Python inference shared by the Gradio and Streamlit apps and offline checks."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from threading import Lock

from PIL import Image, ImageOps
from PIL.Image import open as open_image

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "config.json").read_text())
CHECKSUM = "67d1bb749b149cdab37944f838f8e7c6dd3f42a4c7e2628bc09fb7d48db3f652"
DETECTOR = ROOT / "models" / "waste.onnx"


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    box: tuple[int, int, int, int] | None = None


def read_photo(data: bytes) -> Image.Image:
    if len(data) > 10 * 1024 * 1024:
        raise ValueError("Choose an image under 10 MB.")
    try:
        # Keep Pillow's decoder: Ultralytics patches Image.open to try extra codecs.
        with open_image(BytesIO(data), formats=("JPEG", "PNG", "WEBP")) as image:
            if image.width * image.height > 20_000_000:
                raise ValueError("Choose a smaller photo (up to 20 megapixels).")
            return ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, SyntaxError, ImportError, Image.DecompressionBombError) as exc:
        raise ValueError("Cannot read this image. Try another JPG, PNG or WebP.") from exc


def get_points(waste_type: str) -> int:
    return CONFIG["waste_points"].get(waste_type, CONFIG["default_points"])


class Classifier:
    """Keep the mobile backend's YOLO.predict and top-1 scoring, without HTTP or SQL."""

    def __init__(self):
        from ultralytics import YOLO

        path = ROOT / CONFIG["model_path"]
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != CHECKSUM:
            raise ValueError("Restore the original models/best.pt from GitHub.")
        self.model = YOLO(str(path))
        self.lock = Lock()
        if self.model.task != "classify" or set(self.model.names.values()) != set(CONFIG["waste_points"]):
            raise ValueError("The classifier and config.json labels do not match.")

    def predict(self, image: Image.Image) -> list[Prediction]:
        with self.lock:
            try:
                results = self.model.predict(image, verbose=False, device="cpu")
                probs = results[0].probs
                waste_type = self.model.names[probs.top1]
                confidence = probs.top1conf.item()
                return [Prediction(waste_type, confidence)]
            finally:
                # Ultralytics predictors keep the last input and results. Cache only weights.
                self.model.predictor = None
