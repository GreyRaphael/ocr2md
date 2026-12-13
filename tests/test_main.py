from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import cv2
import niquests
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import main as ocr_main
from main import DEFAULT_IGNORE_LABELS, OCR2MDProcessor


def make_layout(boxes=None, class_names=None, scores=None):
    return SimpleNamespace(boxes=boxes, class_names=class_names or [], scores=scores or [])


def make_resp(status_code: int = 200, content: str = ""):
    resp = MagicMock()
    resp.status_code = status_code
    resp.ok = 200 <= status_code < 300
    resp.text = content
    resp.json.return_value = {"choices": [{"message": {"content": content}}]}
    if not resp.ok:
        resp.raise_for_status.side_effect = niquests.HTTPError(f"HTTP {status_code}")
    return resp


class TestOCR2MD(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)
        self.img_path = self.root / "sample.png"
        self.pdf_path = self.root / "doc.pdf"
        self.out_dir = self.root / "out"
        cv2.imwrite(str(self.img_path), np.full((100, 100, 3), 240, dtype=np.uint8))
        self.pdf_path.write_bytes(b"%PDF-1.4\n")

    def tearDown(self):
        self.tmpdir.cleanup()

    def _make_proc(self, input_path=None, server_url="http://localhost:8080/v1", layout=None, dpi=150):
        proc = OCR2MDProcessor(
            input_path=str(input_path or self.img_path),
            server_url=server_url,
            model_name="PaddleOCR-Q4_K_M",
            ignore_labels=DEFAULT_IGNORE_LABELS,
            output_dir=self.out_dir,
            dpi=dpi,
            layout_engine=layout or MagicMock(),
        )
        self.addCleanup(proc.close)
        return proc

    def test_crop_clamping_and_payload(self):
        img = np.zeros((100, 120, 3), dtype=np.uint8)
        self.assertEqual(OCR2MDProcessor._crop_image(img, [-10, -5, 200, 150]).shape, (100, 120, 3))
        self.assertIsNone(OCR2MDProcessor._crop_image(img, [50, 10, 50, 40]))
        self.assertIsNone(OCR2MDProcessor._crop_to_base64(img, [60, 10, 50, 40]))

        proc = self._make_proc(server_url="http://example.com/v1///")
        self.assertEqual(proc.server_url, "http://example.com/v1")
        payload = proc._build_vlm_payload(img, [0, 0, 20, 20], "text")
        self.assertIsNotNone(payload)
        self.assertNotIn("top_k", payload)

    def test_process_page_happy_path(self):
        layout = MagicMock(return_value=make_layout(
            boxes=[[0, 0, 40, 20], [0, 20, 40, 40], [0, 40, 40, 60], [0, 60, 40, 80], [0, 80, 40, 95]],
            class_names=["header", "doc_title", "paragraph_title", "chart", "footnote"],
            scores=[0.9, 0.9, 0.9, 0.9, 0.9],
        ))
        client = MagicMock()
        client.post.side_effect = [make_resp(200, "Title"), make_resp(200, "Section"), make_resp(200, "Ref 1")]
        proc = self._make_proc(layout=layout)

        ok = proc._process_page(np.full((100, 100, 3), 255, dtype=np.uint8), "page1", client)
        self.assertTrue(ok)
        self.assertTrue((self.out_dir / "imgs" / "page1_chart_1.png").exists())
        self.assertEqual(
            (self.out_dir / "page1.md").read_text(encoding="utf-8"),
            "# Title\n\n## Section\n\n![chart](imgs/page1_chart_1.png)\n\n> [脚注]: Ref 1",
        )

    def test_process_page_partial_failure_401_and_empty(self):
        img = np.full((80, 80, 3), 255, dtype=np.uint8)
        layout = MagicMock(return_value=make_layout(boxes=[[0, 0, 30, 30], [0, 40, 30, 70]], class_names=["text", "text"], scores=[0.9, 0.9]))
        client = MagicMock()
        client.post.side_effect = [make_resp(200, "Ok"), make_resp(500, "Err")]
        proc = self._make_proc(layout=layout)
        self.assertFalse(proc._process_page(img, "p1", client))
        self.assertFalse((self.out_dir / "p1.md").exists())

        client_401 = MagicMock()
        client_401.post.side_effect = [make_resp(401, "Unauthorized"), make_resp(200, "Ok")]
        with self.assertRaises(PermissionError):
            proc._process_page(img, "p1", client_401)

        for empty in (make_layout(boxes=None), make_layout(boxes=[])):
            proc_empty = self._make_proc(layout=MagicMock(return_value=empty))
            self.assertTrue(proc_empty._process_page(img, "blank", MagicMock()))
            self.assertEqual((self.out_dir / "blank.md").read_text(encoding="utf-8"), "")

    def test_run_pdf_dpi_resume_and_single_page_failure(self):
        pix = SimpleNamespace(w=40, h=40, n=3, samples=np.full((40, 40, 3), 255, dtype=np.uint8).tobytes())
        pages = [MagicMock(), MagicMock(), MagicMock()]
        for p in pages:
            p.get_pixmap.return_value = pix
        doc = MagicMock()
        doc.__enter__.return_value = doc
        doc.__len__.return_value = 3
        doc.__getitem__.side_effect = lambda idx: pages[idx]

        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "page1.md").write_text("Cached 1", encoding="utf-8")

        layout = MagicMock(return_value=make_layout(boxes=[[0, 0, 20, 20]], class_names=["text"], scores=[0.9]))
        session = MagicMock()
        session.__enter__.return_value = session
        session.post.side_effect = [make_resp(500, "Fail"), make_resp(200, "Page 3")]

        with patch("pymupdf.open", return_value=doc), patch("main.niquests.Session", return_value=session):
            proc = self._make_proc(input_path=self.pdf_path, layout=layout, dpi=200)
            self.assertFalse(proc.run())

        doc.__exit__.assert_called_once()
        pages[0].get_pixmap.assert_not_called()
        pages[1].get_pixmap.assert_called_with(dpi=200, alpha=False)
        self.assertFalse((self.out_dir / "page2.md").exists())
        self.assertEqual((self.out_dir / "doc_full.md").read_text(encoding="utf-8"), "Cached 1\n\n---\n\nPage 3")

    def test_cli_exit_codes(self):
        self.assertEqual(ocr_main.main([str(self.root / "missing.pdf")]), 1)
        with patch("main.OCR2MDProcessor") as mock_cls:
            mock_cls.return_value.run.return_value = False
            self.assertEqual(ocr_main.main([str(self.img_path)]), 1)
            mock_cls.return_value.run.return_value = True
            self.assertEqual(ocr_main.main([str(self.img_path), "-o", str(self.out_dir)]), 0)


if __name__ == "__main__":
    unittest.main()
