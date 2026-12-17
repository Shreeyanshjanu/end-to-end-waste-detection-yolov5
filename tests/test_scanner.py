import unittest
from importlib.util import find_spec
from io import BytesIO

import numpy as np
from PIL import Image

from wasteDetection.inference import ROOT, Classifier, get_points, read_photo
from wasteDetection.detector import LABELS, annotate, decode, letterbox


class ScannerTests(unittest.TestCase):
    def test_actual_checkpoint_and_invalid_image_after_model_load(self):
        model = Classifier()
        for name in ["drinkcan", "foodcan"]:
            image = read_photo((ROOT / "examples" / f"{name}.png").read_bytes())
            hit, = model.predict(image)
            self.assertEqual(hit.label, "metal")
            self.assertGreater(hit.confidence, 0.90)
            self.assertEqual(get_points(hit.label), 15)
        self.assertIsNone(model.model.predictor)
        with self.assertRaisesRegex(ValueError, "Cannot read"):
            read_photo(b"bad image")

    def test_limits_and_orientation(self):
        with self.assertRaisesRegex(ValueError, "10 MB"):
            read_photo(bytes(10 * 1024 * 1024 + 1))
        buf = BytesIO()
        exif = Image.Exif()
        exif[274] = 6
        Image.new("L", (40, 20)).save(buf, "JPEG", exif=exif)
        image = read_photo(buf.getvalue())
        self.assertEqual(image.size, (20, 40))
        self.assertEqual(image.mode, "RGB")

    def test_rewards(self):
        self.assertEqual([get_points(c) for c in ("cardboard", "paper", "glass", "plastic")],
                         [8, 8, 12, 10])
        self.assertTrue(all(get_points(c) == 2 for c in LABELS))

    def test_nms_confidence_and_letterbox(self):
        image = Image.new("RGB", (832, 416))
        tensor, transform = letterbox(image)
        self.assertEqual(tensor.shape, (1, 3, 416, 416))
        self.assertEqual(tensor.dtype, np.float32)
        rows = np.zeros((1, 4, 18), np.float32)
        rows[0, :, :5] = [208, 208, 104, 52, 0.9]
        rows[0, :, 5] = [0.95, 0.85, 0.51, 0]
        rows[0, 3, 7] = 0.8
        hits = decode(rows, transform, image.size)
        self.assertEqual([h.label for h in hits], ["banana", "drinkcan"])
        self.assertAlmostEqual(hits[0].confidence, 0.855, places=5)
        self.assertEqual(hits[0].box, (312, 156, 520, 260))
        self.assertNotEqual(annotate(image, hits).getpixel((520, 260)), (0, 0, 0))

    def test_empty_and_wrong_output(self):
        self.assertEqual(decode(np.zeros((1, 10, 18)), (0, 0, 1, 1), (416, 416)), [])
        with self.assertRaises(ValueError):
            decode(np.zeros((1, 10, 85)), (0, 0, 1, 1), (416, 416))

    @unittest.skipUnless(find_spec("streamlit"), "Install the Streamlit requirements for this test")
    def test_streamlit_session(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        self.assertFalse(app.exception)
        next(b for b in app.button if b.label == "Scan waste").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state.history[0]["Points"], 15)
        app.run()
        self.assertEqual(len(app.session_state.history), 1)
        next(b for b in app.button if b.label == "Clear session").click().run()
        self.assertFalse(app.session_state.history)
