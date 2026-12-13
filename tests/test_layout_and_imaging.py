import base64
import hashlib
from io import BytesIO
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw
import pymupdf

from ocr2md.imaging import crop_box, encode_crop_jpeg_b64, extract_region, load_image, render_pdf_page, save_crop_png
from ocr2md.layout import (
    LABELS,
    LayoutBlock,
    LayoutDetector,
    PageGeometry,
    _filter_overlap_blocks,
    _layout_nms,
    d2ro_sort,
    ensure_model,
)


def _make_dummy_detector(labels: tuple[str, ...] = LABELS, conf_thresh: float = 0.35) -> LayoutDetector:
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
        with Image.open(BytesIO(base64.b64decode(b64_url[len(prefix):]))) as decoded:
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

    def test_extract_region_rectify_rotate90_and_perspective(self):
        # 1. 无损 90° 旋转纠偏：构造左上角红色、右上角蓝色的横图，逆时针旋转 90° 后恢复
        upright = Image.new("RGB", (60, 30), color=(255, 255, 255))
        for x in range(10):
            for y in range(10):
                upright.putpixel((x, y), (255, 0, 0))
                upright.putpixel((50 + x, y), (0, 0, 255))

        rot90 = upright.rotate(90, expand=True)
        geom90 = PageGeometry(roll=90.0, confidence=0.99)
        restored = extract_region(rot90, (0, 0, 30, 60), geometry=geom90, rectify=True)
        self.assertEqual(restored.size, (60, 30))
        self.assertGreater(restored.getpixel((5, 5))[0], 200)
        self.assertGreater(restored.getpixel((55, 5))[2], 200)

        # 2. 透视纠偏：绘制一个倾斜四边形（红TL -> 蓝TR -> 绿BR -> 白BL）并还原为正矩形
        canvas = Image.new("RGB", (200, 200), color=(255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        quad = ((40.0, 20.0), (160.0, 40.0), (140.0, 120.0), (20.0, 100.0))
        draw.polygon(quad, fill=(220, 220, 220))
        draw.ellipse((35, 15, 48, 28), fill=(255, 0, 0))    # TL red
        draw.ellipse((152, 35, 165, 48), fill=(0, 0, 255))  # TR blue

        geom_persp = PageGeometry(roll=8.0, confidence=0.99, shear=3.0)
        warped = extract_region(canvas, (20, 20, 160, 120), quad=quad, geometry=geom_persp, rectify=True)
        self.assertIsNotNone(warped)
        self.assertGreater(warped.getpixel((2, 2))[0], 180)
        self.assertGreater(warped.getpixel((warped.width - 3, 2))[2], 180)

        # 3. 异常超大 quad 回退至 crop_box，防止分配超大图像内存
        extreme_quad = ((0.0, 0.0), (1e6, 0.0), (1e6, 1e6), (0.0, 1e6))
        fallback = extract_region(canvas, (10, 20, 60, 80), quad=extreme_quad, geometry=geom_persp, rectify=True)
        self.assertIsNotNone(fallback)
        self.assertEqual(fallback.size, (50, 60))


class TestLayoutV4(unittest.TestCase):
    def test_page_geometry_rectify_modes(self):
        self.assertEqual(PageGeometry(roll=0.5, confidence=0.99).rectify_mode, "none")
        self.assertEqual(PageGeometry(roll=90.0, confidence=0.80).rectify_mode, "none")
        self.assertEqual(PageGeometry(roll=90.2, confidence=0.99).rectify_mode, "rotate90")
        self.assertEqual(PageGeometry(roll=-90.1, confidence=0.99).quadrant, 3)
        self.assertEqual(PageGeometry(roll=5.0, confidence=0.99).rectify_mode, "perspective")
        self.assertEqual(PageGeometry(roll=0.0, confidence=0.99, shear=2.5).rectify_mode, "perspective")
        self.assertEqual(PageGeometry(roll=0.0, confidence=0.99, keystone_x=0.05).rectify_mode, "perspective")

    def test_d2ro_sort_chains_and_cycle_prevention(self):
        # 节点 0->1, 2->3 为两条后继链；全局优先级 2 应在 0 之前，同时存在反向噪声边 1->0 需防环
        rel = np.array([
            [0.0, 5.0, -4.0, -4.0],
            [-5.0, 0.0, -4.0, -4.0],
            [4.0, 4.0, 0.0, 5.0],
            [4.0, 4.0, -5.0, 0.0],
        ], dtype=np.float32)
        suc = np.array([
            [-1e4, 8.0, -5.0, -5.0],
            [3.0, -1e4, -5.0, -5.0],   # 1->0 低分噪声环边
            [-5.0, -5.0, -1e4, 7.0],
            [-5.0, -5.0, -5.0, -1e4],
        ], dtype=np.float32)
        self.assertEqual(d2ro_sort(rel, suc), [2, 3, 0, 1])

    def test_postprocess_v4_quads_nms_and_d2ro(self):
        labels = ("text", "image", "inline_formula", "reference", "table", "paragraph_title")
        det = _make_dummy_detector(labels=labels, conf_thresh=0.35)

        # 构造 7 个候选（V4 10 列输出：cls, score, 4 corners）
        raw = np.array([
            [0, 0.20, 10, 10, 100, 10, 100, 40, 10, 40],       # 0: 低于阈值
            [3, 0.90, 10, 50, 100, 50, 100, 80, 10, 80],       # 1: reference -> 过滤
            [0, 0.95, 10, 200, 200, 200, 200, 260, 10, 260],   # 2: text (D2RO 应排第 2)
            [5, 0.65, 10, 200, 200, 200, 200, 260, 10, 260],   # 3: 同位置低分异类 NMS 重复 -> 剔除
            [2, 0.85, 20, 210, 80, 210, 80, 250, 20, 250],     # 4: 与 text 重叠 >0.5 的 inline_formula -> 剔除
            [4, 0.92, 10, 20, 200, 20, 200, 90, 10, 90],       # 5: table (D2RO 应排第 1)
            [1, 0.99, 0, 0, 1000, 0, 1000, 1000, 0, 1000],     # 6: 整页大图背景 -> 过滤
        ], dtype=np.float32)
        qidx = np.arange(7, dtype=np.int64)
        rel = np.zeros((7, 7), dtype=np.float32)
        rel[5, 2] = 10.0
        rel[2, 5] = -10.0
        suc = np.full((7, 7), -10.0, dtype=np.float32)
        np.fill_diagonal(suc, -1e4)
        suc[5, 2] = 8.0
        warp = np.array([[0.2, 0.99, 0.1, 0.0, 0.0]], dtype=np.float32)

        res = det.postprocess(raw, (1000, 1000), query_indices=qidx, rel_logits=rel, suc_logits=suc, warp_params=warp)
        self.assertEqual([b.label for b in res.blocks], ["table", "text"])
        self.assertEqual(res.blocks[0].bbox, (10, 20, 200, 90))
        self.assertEqual(res.blocks[1].bbox, (10, 200, 200, 260))
        self.assertEqual(len(res.blocks[0].quad), 4)
        self.assertEqual(res.geometry.rectify_mode, "none")

    def test_filter_overlap_keeps_larger_inline_formula_on_same_label_overlap(self):
        blocks = [
            LayoutBlock("inline_formula", 0.90, (10, 10, 90, 50)),   # 面积 3200
            LayoutBlock("inline_formula", 0.85, (15, 15, 85, 45)),   # 面积 2100，完全被前者包含
            LayoutBlock("text", 0.95, (10, 100, 200, 150)),
            LayoutBlock("inline_formula", 0.88, (20, 110, 80, 140)), # 与 text 重叠 >0.5 -> 剔除
        ]
        filtered = _filter_overlap_blocks(blocks)
        self.assertEqual([(b.label, b.bbox) for b in filtered], [
            ("inline_formula", (10, 10, 90, 50)),
            ("text", (10, 100, 200, 150)),
        ])

    def test_vectorized_layout_nms_same_and_diff_class_thresholds(self):
        cls_ids = np.array([0, 0, 1, 1], dtype=np.float32)
        scores = np.array([0.95, 0.80, 0.85, 0.70], dtype=np.float32)
        aabbs = np.array([
            [0.0, 0.0, 100.0, 100.0],  # 0: 最高分
            [0.0, 0.0, 85.0, 85.0],    # 1: 与 0 同类，IoU ≈ 0.72 >= 0.6 -> 抑制
            [0.0, 0.0, 90.0, 90.0],    # 2: 与 0 异类，IoU ≈ 0.81 < 0.98 -> 保留
            [0.0, 0.0, 100.0, 100.0],  # 3: 与 0 异类，IoU = 1.0 >= 0.98 -> 抑制
        ], dtype=np.float32)
        self.assertEqual(_layout_nms(cls_ids, scores, aabbs, iou_same=0.6, iou_diff=0.98), [0, 2])

    def test_ensure_model_downloads_with_pid_tmp_and_default_proxy_env(self):
        payload = b"dummy-onnx-model-bytes"
        expected_sha = hashlib.sha256(payload).hexdigest()
        client_kwargs = {}

        class FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def raise_for_status(self):
                return None

            def iter_bytes(self, chunk_size=1024):
                yield payload

        class FakeClient:
            def __init__(self, **kwargs):
                client_kwargs.update(kwargs)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def stream(self, method, url):
                return FakeResp()

        with tempfile.TemporaryDirectory() as tmpdir:
            target = Path(tmpdir) / "pp_doc_layoutv4.onnx"
            with (
                patch.dict("os.environ", {}, clear=True),
                patch("ocr2md.layout.DEFAULT_MODEL_PATH", target),
                patch("ocr2md.layout.MODEL_SHA256", expected_sha),
                patch("ocr2md.layout.httpx2.Client", FakeClient),
            ):
                resolved = ensure_model()
            self.assertEqual(resolved, target)
            self.assertEqual(target.read_bytes(), payload)
            self.assertNotIn("trust_env", client_kwargs)
            self.assertEqual(list(Path(tmpdir).glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
