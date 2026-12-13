import base64
from io import BytesIO
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image
import pymupdf

from ocr2md.imaging import crop_box, encode_crop_jpeg_b64, load_image, render_pdf_page, save_crop_png
from ocr2md.layout import LayoutDetector


def _make_dummy_detector(labels: list[str], conf_thresh: float = 0.35) -> LayoutDetector:
    det = LayoutDetector.__new__(LayoutDetector)
    det.labels = labels
    det.conf_thresh = conf_thresh
    return det


class TestImaging(unittest.TestCase):
    def test_crop_box_clamping_and_degenerate(self):
        img = Image.new("RGB", (120, 100), color=(255, 255, 255))
        clamped = crop_box(img, (-20, -10, 200, 150))
        self.assertIsNotNone(clamped)
        self.assertEqual(clamped.size, (120, 100))

        self.assertIsNone(crop_box(img, (50, 10, 50, 40)))
        self.assertIsNone(crop_box(img, (60, 10, 50, 40)))
        self.assertIsNone(crop_box(img, (-20, -20, -5, -5)))
        self.assertIsNone(encode_crop_jpeg_b64(img, (60, 10, 50, 40)))

    def test_encode_crop_jpeg_b64_downscales_to_max_crop_side(self):
        img = Image.new("RGB", (3200, 1600), color=(20, 30, 40))
        b64_url = encode_crop_jpeg_b64(img, (0, 0, 3200, 1600), max_crop_side=800)
        self.assertIsNotNone(b64_url)
        prefix = "data:image/jpeg;base64,"
        self.assertTrue(b64_url.startswith(prefix))
        decoded = Image.open(BytesIO(base64.b64decode(b64_url[len(prefix):])))
        self.assertEqual(decoded.size, (800, 400))

    def test_load_image_rgb_and_rgba_white_background(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            rgba_path = tmp / "alpha.png"
            arr = np.zeros((10, 10, 4), dtype=np.uint8)
            arr[:5, :, :] = [0, 0, 0, 0]
            arr[5:, :, :] = [10, 20, 30, 255]
            Image.fromarray(arr, mode="RGBA").save(rgba_path)

            loaded = load_image(rgba_path)
            self.assertEqual(loaded.mode, "RGB")
            self.assertEqual(loaded.getpixel((0, 0)), (255, 255, 255))
            self.assertEqual(loaded.getpixel((0, 7)), (10, 20, 30))

            png_out = tmp / "saved.png"
            self.assertTrue(save_crop_png(loaded, (0, 5, 10, 10), png_out))
            with Image.open(png_out) as saved_img:
                self.assertEqual(saved_img.size, (10, 5))

    def test_render_pdf_page_caps_oversized_pages(self):
        captured = {}

        def fake_get_pixmap(matrix=None, alpha=False):
            captured["scale"] = (matrix.a, matrix.d)
            w = max(1, int(round(3000 * matrix.a)))
            h = max(1, int(round(4000 * matrix.d)))
            return SimpleNamespace(width=w, height=h, samples=b"\xff" * (w * h * 3))

        fake_page = SimpleNamespace(rect=SimpleNamespace(width=3000.0, height=4000.0), get_pixmap=fake_get_pixmap)
        img = render_pdf_page(fake_page, dpi=150, max_side=2400)
        self.assertLessEqual(max(img.size), 2400)
        self.assertAlmostEqual(captured["scale"][0], 2400 / 4000.0, places=5)

        sample_pdf = Path(__file__).resolve().parent.parent / "input" / "fupeng3.pdf"
        if sample_pdf.exists():
            with pymupdf.open(sample_pdf) as doc:
                real_img = render_pdf_page(doc[0], dpi=150, max_side=2400)
            self.assertEqual(max(real_img.size), 2400)


class TestLayoutPostprocess(unittest.TestCase):
    def test_postprocess_filters_sorts_and_resolves_overlaps(self):
        labels = ["text", "image", "inline_formula", "reference", "table"]
        det = _make_dummy_detector(labels, conf_thresh=0.35)

        raw = np.array([
            # cls_id, score, x1, y1, x2, y2, order
            [0, 0.20, 10, 10, 100, 40, 1],     # below conf_thresh -> dropped
            [3, 0.90, 10, 50, 100, 80, 2],     # reference -> dropped
            [0, 0.95, 10, 100, 200, 150, 5],   # text, order 5
            [0, 0.70, 11, 101, 199, 149, 6],   # same-class NMS duplicate -> dropped
            [2, 0.85, 20, 110, 80, 140, 4],    # inline_formula overlapping text > 0.5 -> dropped
            [4, 0.92, 10, 10, 200, 80, 3],     # table, order 3 (comes before order 5)
            [1, 0.99, 0, 0, 1000, 1000, 1],    # full-page background image > 0.93 -> dropped
            [0, 0.80, 10, 200, 13, 210, 7],    # width < 6 -> dropped
        ], dtype=np.float32)

        blocks = det.postprocess(raw, (1000, 1000))
        self.assertEqual([b.label for b in blocks], ["table", "text"])
        self.assertEqual(blocks[0].bbox, (10, 10, 200, 80))
        self.assertEqual(blocks[1].bbox, (10, 100, 200, 150))


if __name__ == "__main__":
    unittest.main()
