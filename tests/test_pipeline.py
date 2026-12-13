import asyncio
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import httpx2
from PIL import Image

from ocr2md.layout import LayoutBlock
from ocr2md.pipeline import Config, process_document_async


def _make_pdf_doc(num_pages: int):
    pages = []
    for _ in range(num_pages):
        page = MagicMock()
        page.rect = SimpleNamespace(width=200.0, height=200.0)
        page.get_pixmap.return_value = SimpleNamespace(
            width=100,
            height=100,
            samples=b"\xff" * (100 * 100 * 3),
        )
        pages.append(page)
    doc = MagicMock()
    doc.__enter__.return_value = doc
    doc.__len__.return_value = num_pages
    doc.__getitem__.side_effect = lambda idx: pages[idx]
    return doc, pages


class TestPipeline(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)
        self.img_path = self.root / "sample.png"
        self.pdf_path = self.root / "doc.pdf"
        self.out_dir = self.root / "out"
        Image.new("RGB", (100, 100), color=(240, 240, 240)).save(self.img_path)
        self.pdf_path.write_bytes(b"%PDF-1.4\n")

    def tearDown(self):
        self.tmpdir.cleanup()

    async def test_single_image_happy_path(self):
        detector = MagicMock()
        detector.detect.return_value = [
            LayoutBlock("header", 0.9, (0, 0, 50, 15)),
            LayoutBlock("doc_title", 0.95, (0, 15, 50, 35)),
            LayoutBlock("paragraph_title", 0.92, (0, 35, 50, 55)),
            LayoutBlock("chart", 0.91, (0, 55, 50, 80)),
            LayoutBlock("footnote", 0.90, (0, 80, 50, 95)),
        ]

        prompts = []

        async def handler(request: httpx2.Request) -> httpx2.Response:
            body = json.loads(request.content)
            prompts.append(body["messages"][0]["content"][0]["text"])
            self.assertNotIn("top_k", body)
            return httpx2.Response(200, json={"choices": [{"message": {"content": f"R{len(prompts)}"}}]})

        cfg = Config(server_url="http://mock.local/v1///")
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as client:
            ok = await process_document_async(self.img_path, cfg, output_dir=self.out_dir, detector=detector, client=client)

        self.assertTrue(ok)
        self.assertTrue((self.out_dir / "imgs" / "sample_chart_1.png").exists())
        self.assertEqual(
            (self.out_dir / "sample.md").read_text(encoding="utf-8"),
            "# R1\n\n## R2\n\n![chart](imgs/sample_chart_1.png)\n\n> [脚注]: R3",
        )

    async def test_cross_page_overlap_concurrency(self):
        """证明 Page 2 的请求可以在 Page 1 慢请求尚未完成时并发发出并解除 Page 1 阻塞"""
        doc, _ = _make_pdf_doc(2)
        call_counter = 0

        def detect_side_effect(_img):
            nonlocal call_counter
            call_counter += 1
            tag = f"p{call_counter}"
            return [LayoutBlock("text", 0.9, (0, 0, 40, 40))]

        detector = MagicMock()
        detector.detect.side_effect = detect_side_effect

        p2_arrived = asyncio.Event()
        order = []

        async def handler(request: httpx2.Request) -> httpx2.Response:
            idx = len(order) + 1
            order.append(f"start-{idx}")
            if idx == 1:
                await asyncio.wait_for(p2_arrived.wait(), timeout=2.0)
                order.append("end-1")
                return httpx2.Response(200, json={"choices": [{"message": {"content": "Page 1 slow"}}]})
            p2_arrived.set()
            order.append("end-2")
            return httpx2.Response(200, json={"choices": [{"message": {"content": "Page 2 fast"}}]})

        cfg = Config(max_concurrency=4, prefetch_pages=2)
        with patch("ocr2md.pipeline.pymupdf.open", return_value=doc):
            async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as client:
                ok = await process_document_async(self.pdf_path, cfg, output_dir=self.out_dir, detector=detector, client=client)

        self.assertTrue(ok)
        self.assertEqual(order, ["start-1", "start-2", "end-2", "end-1"])
        self.assertEqual(
            (self.out_dir / "doc_full.md").read_text(encoding="utf-8"),
            "Page 1 slow\n\n---\n\nPage 2 fast",
        )

    async def test_partial_failure_401_and_retries(self):
        detector = MagicMock()
        detector.detect.return_value = [
            LayoutBlock("text", 0.9, (0, 0, 40, 40)),
            LayoutBlock("text", 0.9, (0, 50, 40, 90)),
        ]

        # 1. Partial failure does not write sample.md
        calls = 0

        async def fail_second(request: httpx2.Request) -> httpx2.Response:
            nonlocal calls
            calls += 1
            if calls == 1:
                return httpx2.Response(200, json={"choices": [{"message": {"content": "Ok"}}]})
            return httpx2.Response(400, text="Bad Request")

        cfg_no_retry = Config(max_retries=0)
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(fail_second)) as client:
            ok = await process_document_async(self.img_path, cfg_no_retry, output_dir=self.out_dir, detector=detector, client=client)
        self.assertFalse(ok)
        self.assertFalse((self.out_dir / "sample.md").exists())

        # 2. 401 raises PermissionError immediately without retrying
        detector_single = MagicMock()
        detector_single.detect.return_value = [LayoutBlock("text", 0.9, (0, 0, 40, 40))]
        auth_calls = 0

        async def unauth(request: httpx2.Request) -> httpx2.Response:
            nonlocal auth_calls
            auth_calls += 1
            return httpx2.Response(401, text="Unauthorized")

        cfg_retry = Config(max_retries=2)
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(unauth)) as client:
            with self.assertRaises(PermissionError):
                await process_document_async(self.img_path, cfg_retry, output_dir=self.out_dir, detector=detector_single, client=client)
        self.assertEqual(auth_calls, 1)

        # 3. Transient 503 retries and succeeds
        retry_calls = 0

        async def transient_503(request: httpx2.Request) -> httpx2.Response:
            nonlocal retry_calls
            retry_calls += 1
            if retry_calls < 3:
                return httpx2.Response(503, text="Busy")
            return httpx2.Response(200, json={"choices": [{"message": {"content": "Recovered"}}]})

        with patch("ocr2md.pipeline.asyncio.sleep", return_value=None) as mock_sleep:
            async with httpx2.AsyncClient(transport=httpx2.MockTransport(transient_503)) as client:
                ok_retry = await process_document_async(self.img_path, cfg_retry, output_dir=self.out_dir, detector=detector_single, client=client)
        self.assertTrue(ok_retry)
        self.assertEqual(retry_calls, 3)
        self.assertEqual(mock_sleep.call_count, 2)
        self.assertEqual((self.out_dir / "sample.md").read_text(encoding="utf-8"), "Recovered")

    async def test_empty_layout_and_pdf_resume_with_page_error(self):
        # Empty layout writes empty md
        detector_empty = MagicMock()
        detector_empty.detect.return_value = []
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(lambda r: httpx2.Response(200))) as client:
            ok_empty = await process_document_async(self.img_path, Config(), output_dir=self.out_dir, detector=detector_empty, client=client)
        self.assertTrue(ok_empty)
        self.assertEqual((self.out_dir / "sample.md").read_text(encoding="utf-8"), "")

        # PDF resume skips page1, page2 fails, page3 succeeds and merges
        pdf_out = self.root / "pdf_out"
        pdf_out.mkdir()
        (pdf_out / "page1.md").write_text("Cached 1", encoding="utf-8")

        doc, pages = _make_pdf_doc(3)
        detector_pdf = MagicMock()
        detector_pdf.detect.return_value = [LayoutBlock("text", 0.9, (0, 0, 40, 40))]
        seq = 0

        async def pdf_handler(request: httpx2.Request) -> httpx2.Response:
            nonlocal seq
            seq += 1
            if seq == 1:
                return httpx2.Response(500, text="Server error")
            return httpx2.Response(200, json={"choices": [{"message": {"content": "Page 3"}}]})

        with patch("ocr2md.pipeline.pymupdf.open", return_value=doc):
            async with httpx2.AsyncClient(transport=httpx2.MockTransport(pdf_handler)) as client:
                ok_pdf = await process_document_async(
                    self.pdf_path,
                    Config(max_retries=0),
                    output_dir=pdf_out,
                    detector=detector_pdf,
                    client=client,
                )

        self.assertFalse(ok_pdf)
        doc.__exit__.assert_called_once()
        pages[0].get_pixmap.assert_not_called()
        self.assertFalse((pdf_out / "page2.md").exists())
        self.assertEqual((pdf_out / "doc_full.md").read_text(encoding="utf-8"), "Cached 1\n\n---\n\nPage 3")


if __name__ == "__main__":
    unittest.main()
