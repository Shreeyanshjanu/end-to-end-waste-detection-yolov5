"""Optional 13-class YOLOv5s detector from the original Colab notebook."""

import ast

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

from .inference import DETECTOR, Prediction

LABELS = (
    "banana", "chilli", "drinkcan", "drinkpack", "foodcan", "lettuce",
    "paperbag", "plasticbag", "plasticbottle", "plasticcontainer",
    "sweetpotato", "teabag", "tissueroll",
)
SIZE = 416


def letterbox(image):
    scale = SIZE / max(image.size)
    w, h = (max(1, round(side * scale)) for side in image.size)
    x, y = (SIZE - w) // 2, (SIZE - h) // 2
    canvas = Image.new("RGB", (SIZE, SIZE), (114, 114, 114))
    canvas.paste(image.resize((w, h), Image.Resampling.BILINEAR), (x, y))
    tensor = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255
    return tensor, (x, y, w / image.width, h / image.height)


def decode(output, transform, size, threshold=0.5):
    """Decode raw [cx, cy, w, h, objectness, class probabilities...] rows."""
    if output.ndim != 3 or output.shape[0] != 1 or output.shape[2] != 5 + len(LABELS):
        raise ValueError("Expected a YOLOv5 export with shape [1, N, 18].")
    rows = output[0]
    rows = rows[rows[:, 4] >= threshold]
    labels = rows[:, 5:].argmax(axis=1)
    scores = rows[:, 4] * rows[:, 5:].max(axis=1)
    x, y, sx, sy = transform
    width, height = size
    hits = []
    for cls in np.unique(labels):
        mask = (labels == cls) & (scores > threshold)
        if not mask.any():
            continue
        boxes = rows[mask, :4].copy()
        boxes[:, :2] -= boxes[:, 2:] / 2
        confidences = scores[mask]
        keep = cv2.dnn.NMSBoxes(boxes.tolist(), confidences.tolist(), threshold, 0.45)
        for index in np.asarray(keep).flatten():
            left, top, w, h = boxes[index]
            x1 = max(0, round((left - x) / sx))
            y1 = max(0, round((top - y) / sy))
            x2 = min(width - 1, round((left + w - x) / sx))
            y2 = min(height - 1, round((top + h - y) / sy))
            if x2 > x1 and y2 > y1:
                hits.append(Prediction(LABELS[cls], float(confidences[index]), (x1, y1, x2, y2)))
    return sorted(hits, key=lambda hit: hit.confidence, reverse=True)[:100]


class Detector:
    def __init__(self, path=DETECTOR):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0]
        if self.input.shape != [1, 3, SIZE, SIZE] or self.input.type != "tensor(float)":
            raise ValueError("Export a static 416 × 416 float32 model with batch size 1.")
        names = self.session.get_modelmeta().custom_metadata_map.get("names")
        if names:
            mapping = ast.literal_eval(names)
            if tuple(mapping[i] for i in range(len(mapping))) != LABELS:
                raise ValueError("Export with the original 13 labels in data.yaml order.")

    def predict(self, image):
        tensor, transform = letterbox(image)
        output = self.session.run(None, {self.input.name: tensor})[0]
        return decode(output, transform, image.size)


def annotate(image, hits):
    result = image.copy()
    draw = ImageDraw.Draw(result)
    line = max(2, round(max(image.size) / 260))
    font = ImageFont.load_default(size=max(12, line * 5))
    for hit in hits:
        x, y, _, _ = hit.box
        draw.rectangle(hit.box, outline="#00cd91", width=line)
        text = f"{hit.label} {hit.confidence:.0%}"
        y = max(0, y - font.size - 6)
        draw.rectangle(draw.textbbox((x, y), text, font=font, stroke_width=3), fill="#064f3c")
        draw.text((x, y), text, font=font, fill="white")
    return result
