import csv
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

if find_spec("gradio"):
    import gradio_app as app


@unittest.skipUnless(find_spec("gradio"), "Install the Gradio requirements to run these tests")
class GradioTests(unittest.TestCase):
    def test_sample_history_and_csv(self):
        session = []
        result, boxes, rows = app.predict(app.EXAMPLES[0], False, session)
        self.assertIn("Metal", result)
        self.assertIsNone(boxes)
        self.assertEqual(session, [])
        self.assertEqual(rows[0][-1], 15)
        _, _, updated = app.predict(app.EXAMPLES[1], False, rows)
        self.assertEqual(len(rows), 1)
        self.assertEqual(sum(row[-1] for row in updated), 30)
        with tempfile.TemporaryDirectory() as cache:
            first = app.export_csv(rows, cache)
            second = app.export_csv(updated, cache)
            self.assertNotEqual(first, second)
            with open(second, encoding="utf-8") as f:
                records = list(csv.DictReader(f))
            self.assertEqual(len(records), 2)
            self.assertEqual(records[0]["Result"], "Metal")
            self.assertEqual(records[0]["Points"], "15")

    def test_invalid_input_and_controls(self):
        with self.assertRaises(app.gr.Error):
            app.predict(None, False, [])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "invalid.jpg"
            path.write_bytes(b"not an image")
            with self.assertRaises(app.gr.Error):
                app.predict(path, False, [])
        self.assertFalse(app.photo_changed(None)[2]["interactive"])
        self.assertTrue(app.photo_changed(app.EXAMPLES[0])[2]["interactive"])
        self.assertEqual(app.reset()[3:6], ([], [], app.EMPTY))

    def test_no_detection_preserves_history(self):
        with patch.object(app, "DETECTOR") as path, patch.object(app, "load_model") as load:
            path.is_file.return_value = True
            load.return_value.predict.return_value = []
            rows = [["time", "model", "Metal", "99%", 15]]
            result, boxes, updated = app.predict(app.EXAMPLES[0], True, rows)
            self.assertIn("No objects", result)
            self.assertIsNone(boxes)
            self.assertEqual(rows, updated)
