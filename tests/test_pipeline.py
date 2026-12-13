import asyncio
import base64
from io import BytesIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import httpx2
from PIL import Image

from ocr2md.layout import LayoutBlock, LayoutResult, PageGeometry
from ocr2md.pipeline import Config, format_block, otsl_to_markdown, process_document_async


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


def _layout(blocks: list[LayoutBlock], geometry: PageGeometry | None = None) -> LayoutResult:
    return LayoutResult(blocks=blocks, geometry=geometry or PageGeometry())


class TestOTSLAndFormatting(unittest.TestCase):
    def test_otsl_simple_merged_and_passthrough(self):
        simple = "<fcel>Name<fcel>Score<nl><fcel>Alice<fcel>98 | A<nl>"
        self.assertEqual(
            otsl_to_markdown(simple),
            "| Name | Score |\n| --- | --- |\n| Alice | 98 \\| A |",
        )

        merged = (
            "<fcel>Header<lcel><fcel>Other<nl>"
            "<fcel>Left<fcel>Mid<ucel><nl>"
            "<ucel><xcel><fcel>Bottom<nl>"
        )
        # Verify merged 2x2 / colspan / rowspan cases
        merged2 = (
            "<fcel>Title<lcel><fcel>Side<nl>"
            "<fcel>Group<fcel>A<ucel><nl>"
            "<ucel><fcel>B<fcel>C<nl>"
        )
        html_out = otsl_to_markdown(merged2)
        self.assertIn('<td colspan="2">Title</td>', html_out)
        self.assertIn('<td rowspan="2">Group</td>', html_out)
        self.assertIn("<table>", html_out)

        # Cross-cell <xcel> 2x2 merge
        merged_xcel = (
            "<fcel>Big<lcel><fcel>R1<nl>"
            "<ucel><xcel><fcel>R2<nl>"
            "<fcel>X<fcel>Y<fcel>Z<nl>"
        )
        html_xcel = otsl_to_markdown(merged_xcel)
        self.assertIn('<td colspan="2" rowspan="2">Big</td>', html_xcel)
        self.assertNotIn("<xcel>", html_xcel)

        # Passthrough for already-formatted Markdown or HTML
        md_tbl = "| A | B |\n| --- | --- |\n| 1 | 2 |"
        self.assertEqual(otsl_to_markdown(md_tbl), md_tbl)
        self.assertEqual(format_block("algorithm", "for i in range(3):\n    pass"), "```\nfor i in range(3):\n    pass\n```")
        self.assertEqual(format_block("algorithm", "```python\nx=1\n```"), "```python\nx=1\n```")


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

    async def test_single_image_native_prompts_otsl_and_chart_png(self):
        detector = MagicMock()
        detector.detect.return_value = _layout([
            LayoutBlock("header", 0.9, (0, 0, 50, 15)),
            LayoutBlock("doc_title", 0.95, (0, 15, 50, 30)),
            LayoutBlock("paragraph_title", 0.92, (0, 30, 50, 45)),
            LayoutBlock("table", 0.98, (0, 45, 50, 65)),
            LayoutBlock("algorithm", 0.93, (0, 65, 50, 75)),
            LayoutBlock("chart", 0.91, (0, 75, 50, 88)),
            LayoutBlock("footnote", 0.90, (0, 88, 50, 98)),
        ])

        prompts = []
        responses = [
            "Title",
            "Section",
            "<fcel>Col1<fcel>Col2<nl><fcel>1<fcel>2<nl>",
            "x = 1",
            "Ref 1",
        ]

        async def handler(request: httpx2.Request) -> httpx2.Response:
            body = json.loads(request.content)
            prompts.append(body["messages"][0]["content"][0]["text"])
            self.assertNotIn("top_k", body)
            return httpx2.Response(200, json={"choices": [{"message": {"content": responses[len(prompts) - 1]}}]})

        cfg = Config(server_url="http://mock.local/v1///")
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as client:
            ok = await process_document_async(self.img_path, cfg, output_dir=self.out_dir, detector=detector, client=client)

        self.assertTrue(ok)
        self.assertEqual(prompts, ["OCR:", "OCR:", "Table Recognition:", "OCR:", "OCR:"])
        self.assertTrue((self.out_dir / "imgs" / "sample_chart_1.png").exists())
        self.assertEqual(
            (self.out_dir / "sample.md").read_text(encoding="utf-8"),
            "# Title\n\n## Section\n\n| Col1 | Col2 |\n| --- | --- |\n| 1 | 2 |\n\n```\nx = 1\n```\n\n![chart](imgs/sample_chart_1.png)\n\n> [脚注]: Ref 1",
        )

    async def test_parse_charts_and_rectify_flags(self):
        detector = MagicMock()
        detector.detect.return_value = _layout(
            [
                LayoutBlock("chart", 0.95, (0, 0, 30, 80)),
                LayoutBlock("image", 0.92, (40, 0, 80, 50)),
            ],
            geometry=PageGeometry(roll=90.0, confidence=0.99),
        )

        captured_prompts = []
        captured_sizes = []

        async def handler(request: httpx2.Request) -> httpx2.Response:
            body = json.loads(request.content)
            captured_prompts.append(body["messages"][0]["content"][0]["text"])
            b64_url = body["messages"][0]["content"][1]["image_url"]["url"]
            raw_bytes = base64.b64decode(b64_url.split(",", 1)[1])
            with Image.open(BytesIO(raw_bytes)) as sent_img:
                captured_sizes.append(sent_img.size)
            return httpx2.Response(200, json={"choices": [{"message": {"content": "| X | Y |\n| --- | --- |\n| 1 | 2 |"}}]})

        cfg = Config(rectify=True, parse_charts=True)
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as client:
            ok = await process_document_async(self.img_path, cfg, output_dir=self.out_dir, detector=detector, client=client)

        self.assertTrue(ok)
        self.assertEqual(captured_prompts, ["Chart Recognition:"])
        # 原裁切框 30x80 经 90° 纠偏后应旋转为 80x30
        self.assertEqual(captured_sizes, [(80, 30)])
        img_saved = self.out_dir / "imgs" / "sample_image_1.png"
        self.assertTrue(img_saved.exists())
        with Image.open(img_saved) as saved_pic:
            # 原 40x50 经 90° 纠偏后应为 50x40
            self.assertEqual(saved_pic.size, (50, 40))

    async def test_cross_page_overlap_concurrency(self):
        """证明 Page 2 的请求可以在 Page 1 慢请求尚未完成时并发发出并解除 Page 1 阻塞"""
        doc, _ = _make_pdf_doc(2)
        detector = MagicMock()
        detector.detect.side_effect = lambda _img: _layout([LayoutBlock("text", 0.9, (0, 0, 40, 40))])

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
        detector.detect.return_value = _layout([
            LayoutBlock("text", 0.9, (0, 0, 40, 40)),
            LayoutBlock("text", 0.9, (0, 50, 40, 90)),
        ])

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
        detector_single.detect.return_value = _layout([LayoutBlock("text", 0.9, (0, 0, 40, 40))])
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
        detector_empty = MagicMock()
        detector_empty.detect.return_value = _layout([])
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(lambda r: httpx2.Response(200))) as client:
            ok_empty = await process_document_async(self.img_path, Config(), output_dir=self.out_dir, detector=detector_empty, client=client)
        self.assertTrue(ok_empty)
        self.assertEqual((self.out_dir / "sample.md").read_text(encoding="utf-8"), "")

        pdf_out = self.root / "pdf_out"
        pdf_out.mkdir()
        (pdf_out / "page1.md").write_text("Cached 1", encoding="utf-8")

        doc, pages = _make_pdf_doc(3)
        detector_pdf = MagicMock()
        detector_pdf.detect.return_value = _layout([LayoutBlock("text", 0.9, (0, 0, 40, 40))])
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

    async def test_multipage_pdf_full_queue_no_deadlock(self):
        """回归测试：PDF 页数超过活跃页+队列容量（如 6 页, prefetch_pages=2）且队列被填满时不应死锁"""
        doc, _ = _make_pdf_doc(6)
        detector = MagicMock()
        detector.detect.side_effect = lambda _img: _layout([LayoutBlock("text", 0.9, (0, 0, 40, 40))])

        counter = 0

        async def slow_handler(request: httpx2.Request) -> httpx2.Response:
            nonlocal counter
            counter += 1
            idx = counter
            await asyncio.sleep(0.05)
            return httpx2.Response(200, json={"choices": [{"message": {"content": f"Page {idx}"}}]})

        cfg = Config(max_concurrency=4, prefetch_pages=2)
        with patch("ocr2md.pipeline.pymupdf.open", return_value=doc):
            async with httpx2.AsyncClient(transport=httpx2.MockTransport(slow_handler)) as client:
                ok = await asyncio.wait_for(
                    process_document_async(self.pdf_path, cfg, output_dir=self.out_dir, detector=detector, client=client),
                    timeout=3.0,
                )

        self.assertTrue(ok)
        self.assertEqual(counter, 6)
        for i in range(1, 7):
            self.assertTrue((self.out_dir / f"page{i}.md").exists())

    async def test_401_and_page_failure_cancel_in_flight_vlm_tasks_cleanly(self):
        """回归测试：401 跨页中止与单页区块失败均应取消在途 VLM 任务，不留孤儿任务"""
        # 1. 跨页 401：Page 2 挂起请求应被干净取消
        doc, _ = _make_pdf_doc(2)
        detector = MagicMock()
        detector.detect.side_effect = lambda _img: _layout([LayoutBlock("text", 0.9, (0, 0, 40, 40))])

        p2_started = asyncio.Event()
        p2_cancelled = False
        req_seq = 0

        async def cross_page_401_handler(request: httpx2.Request) -> httpx2.Response:
            nonlocal req_seq, p2_cancelled
            req_seq += 1
            if req_seq == 1:
                await asyncio.wait_for(p2_started.wait(), timeout=2.0)
                return httpx2.Response(401, text="Unauthorized")
            p2_started.set()
            try:
                await asyncio.sleep(10.0)
            except asyncio.CancelledError:
                p2_cancelled = True
                raise
            return httpx2.Response(200, json={"choices": [{"message": {"content": "never"}}]})

        cfg = Config(max_concurrency=4, prefetch_pages=2, max_retries=0)
        with patch("ocr2md.pipeline.pymupdf.open", return_value=doc):
            async with httpx2.AsyncClient(transport=httpx2.MockTransport(cross_page_401_handler)) as client:
                with self.assertRaises(PermissionError):
                    await asyncio.wait_for(
                        process_document_async(self.pdf_path, cfg, output_dir=self.out_dir, detector=detector, client=client),
                        timeout=2.0,
                    )
        self.assertTrue(p2_cancelled)

        # 2. 单页部分区块失败：同页其余挂起区块应快速取消，避免浪费算力
        detector_two = MagicMock()
        detector_two.detect.return_value = _layout([
            LayoutBlock("text", 0.9, (0, 0, 40, 40)),
            LayoutBlock("text", 0.9, (0, 50, 40, 90)),
        ])
        b2_started = asyncio.Event()
        b2_cancelled = False
        blk_seq = 0

        async def fail_fast_handler(request: httpx2.Request) -> httpx2.Response:
            nonlocal blk_seq, b2_cancelled
            blk_seq += 1
            if blk_seq == 1:
                await asyncio.wait_for(b2_started.wait(), timeout=2.0)
                return httpx2.Response(400, text="Bad Request")
            b2_started.set()
            try:
                await asyncio.sleep(10.0)
            except asyncio.CancelledError:
                b2_cancelled = True
                raise
            return httpx2.Response(200, json={"choices": [{"message": {"content": "never"}}]})

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(fail_fast_handler)) as client:
            ok = await asyncio.wait_for(
                process_document_async(self.img_path, cfg, output_dir=self.out_dir, detector=detector_two, client=client),
                timeout=2.0,
            )
        self.assertFalse(ok)
        self.assertTrue(b2_cancelled)


if __name__ == "__main__":
    unittest.main()
