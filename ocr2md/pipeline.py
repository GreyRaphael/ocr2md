import asyncio
from contextlib import nullcontext
from dataclasses import dataclass
import html
import logging
from pathlib import Path
import re
import time

import httpx2
from PIL import Image
import pymupdf

from .imaging import encode_crop_jpeg_b64, load_image, render_pdf_page, save_crop_png
from .layout import LayoutDetector, PageGeometry, get_detector


DEFAULT_SERVER_URL = "http://172.31.80.1:8080/v1"
DEFAULT_MODEL_NAME = "PaddleOCR-VL-1.8"
DEFAULT_IGNORE_LABELS = frozenset({
    "number",
    "header",
    "header_image",
    "footer",
    "footer_image",
    "aside_text",
})
IMAGE_LABELS = frozenset({"chart", "image"})
RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
OTSL_TOKEN_RE = re.compile(r"<(fcel|ecel|lcel|ucel|xcel)>")
OTSL_MARKERS = ("<fcel>", "<ecel>", "<lcel>", "<ucel>", "<xcel>", "<nl>")

# 与 PaddleOCR-VL-1.8 训练一致的原生任务指令前缀
PROMPT_MAPPING = {
    "text": "OCR:",
    "content": "OCR:",
    "doc_title": "OCR:",
    "paragraph_title": "OCR:",
    "abstract": "OCR:",
    "footnote": "OCR:",
    "vision_footnote": "OCR:",
    "figure_title": "OCR:",
    "reference_content": "OCR:",
    "vertical_text": "OCR:",
    "algorithm": "OCR:",
    "table": "Table Recognition:",
    "display_formula": "Formula Recognition:",
    "inline_formula": "Formula Recognition:",
    "chart": "Chart Recognition:",
    "seal": "Seal Recognition:",
}


@dataclass(slots=True)
class Config:
    """OCR2MD 处理配置"""

    server_url: str = DEFAULT_SERVER_URL
    model_name: str = DEFAULT_MODEL_NAME
    api_key: str | None = None
    dpi: int = 150
    max_page_side: int = 2400
    max_crop_side: int = 1600
    max_concurrency: int = 8
    prefetch_pages: int = 2
    timeout: float = 120.0
    max_retries: int = 2
    rectify: bool = False
    parse_charts: bool = False
    ignore_labels: frozenset[str] = DEFAULT_IGNORE_LABELS

    def __post_init__(self) -> None:
        if self.dpi <= 0:
            raise ValueError(f"dpi 必须为正整数，当前值: {self.dpi}")
        if self.max_page_side <= 0:
            raise ValueError(f"max_page_side 必须为正整数，当前值: {self.max_page_side}")
        if self.max_crop_side <= 0:
            raise ValueError(f"max_crop_side 必须为正整数，当前值: {self.max_crop_side}")
        if self.max_concurrency < 1:
            raise ValueError(f"max_concurrency 必须 >= 1，当前值: {self.max_concurrency}")
        if self.prefetch_pages < 1:
            raise ValueError(f"prefetch_pages 必须 >= 1，当前值: {self.prefetch_pages}")
        if self.timeout <= 0:
            raise ValueError(f"timeout 必须 > 0，当前值: {self.timeout}")
        if self.max_retries < 0:
            raise ValueError(f"max_retries 必须 >= 0，当前值: {self.max_retries}")
        self.server_url = self.server_url.rstrip("/")
        self.ignore_labels = frozenset(self.ignore_labels)


@dataclass(slots=True)
class PreparedPage:
    """CPU 预处理完成的单页任务数据（不保留原图以控制内存）"""

    stem: str
    page_idx: int
    total_pages: int | None
    items: list[tuple]
    is_empty: bool
    prep_elapsed: float


def build_vlm_payload(model_name: str, label: str, b64_image: str) -> dict:
    """构建标准 OpenAI 兼容的 VLM 请求 Payload"""
    prompt = PROMPT_MAPPING.get(label, "OCR:")
    return {
        "model": model_name,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": b64_image}},
                ],
            }
        ],
        "temperature": 0.0,
    }


def otsl_to_markdown(text: str) -> str:
    """将 PaddleOCR-VL-1.8 输出的 OTSL 表格标记转换为 Markdown 表格或含合并单元格的 HTML 表格"""
    stripped = text.strip()
    if not any(tok in stripped for tok in OTSL_MARKERS):
        return stripped

    grid: list[list[tuple[str, str]]] = []
    for raw_row in stripped.split("<nl>"):
        if not raw_row.strip():
            continue
        matches = list(OTSL_TOKEN_RE.finditer(raw_row))
        if not matches:
            continue
        row_cells: list[tuple[str, str]] = []
        for idx, match in enumerate(matches):
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw_row)
            tag = f"<{match.group(1)}>"
            val = raw_row[match.end():end].strip()
            row_cells.append((tag, val))
        grid.append(row_cells)

    if not grid:
        return stripped

    max_cols = max(len(r) for r in grid)
    for row in grid:
        while len(row) < max_cols:
            row.append(("<ecel>", ""))

    has_merges = any(tag in {"<lcel>", "<ucel>", "<xcel>"} for row in grid for tag, _ in row)
    if not has_merges:
        md_rows = []
        for row in grid:
            escaped = [val.replace("|", "\\|").replace("\r\n", "<br>").replace("\n", "<br>") for _, val in row]
            md_rows.append("| " + " | ".join(escaped) + " |")
        sep = "| " + " | ".join("---" for _ in range(max_cols)) + " |"
        return "\n".join([md_rows[0], sep, *md_rows[1:]])

    num_rows = len(grid)
    html_rows = ["<table>"]
    for r in range(num_rows):
        cells_html = []
        for c in range(max_cols):
            tag, val = grid[r][c]
            if tag in {"<lcel>", "<ucel>", "<xcel>"}:
                continue
            colspan = 1
            while c + colspan < max_cols and grid[r][c + colspan][0] == "<lcel>":
                colspan += 1
            rowspan = 1
            while r + rowspan < num_rows and grid[r + rowspan][c][0] == "<ucel>":
                rowspan += 1
            attrs = ""
            if colspan > 1:
                attrs += f' colspan="{colspan}"'
            if rowspan > 1:
                attrs += f' rowspan="{rowspan}"'
            cell_content = html.escape(val).replace("\r\n", "<br>").replace("\n", "<br>")
            cells_html.append(f"<td{attrs}>{cell_content}</td>")
        html_rows.append("  <tr>" + "".join(cells_html) + "</tr>")
    html_rows.append("</table>")
    return "\n".join(html_rows)


def format_block(label: str, content: str) -> str:
    """按版面元素类型格式化 Markdown 块"""
    text = content.strip()
    if not text:
        return ""
    if label == "table":
        return otsl_to_markdown(text)
    if label == "algorithm":
        return text if text.startswith("```") else f"```\n{text}\n```"
    if label == "doc_title":
        return text if text.startswith("#") else f"# {text}"
    if label == "paragraph_title":
        return text if text.startswith("#") else f"## {text}"
    if label in {"footnote", "vision_footnote"}:
        return f"> [脚注]: {text}"
    return text


def prepare_page(
    img: Image.Image,
    stem: str,
    page_idx: int,
    total_pages: int | None,
    imgs_dir: Path,
    detector: LayoutDetector,
    config: Config,
    logger: logging.Logger,
) -> PreparedPage:
    """在 CPU 执行单页版面分析、可选纠偏与插图保存/VLM 区块编码"""
    t0 = time.perf_counter()
    detected = detector.detect(img)
    if isinstance(detected, list):
        blocks, geometry = detected, PageGeometry()
    else:
        blocks, geometry = detected.blocks, detected.geometry

    if not blocks:
        return PreparedPage(
            stem=stem,
            page_idx=page_idx,
            total_pages=total_pages,
            items=[],
            is_empty=True,
            prep_elapsed=time.perf_counter() - t0,
        )

    items: list[tuple] = []
    chart_counter = 0
    for block in blocks:
        if block.label in config.ignore_labels:
            continue

        save_as_image = block.label == "image" or (block.label == "chart" and not config.parse_charts)
        if save_as_image:
            chart_counter += 1
            img_name = f"{stem}_{block.label}_{chart_counter}.png"
            img_save_path = imgs_dir / img_name
            if not save_crop_png(
                img,
                block.bbox,
                img_save_path,
                quad=block.quad,
                geometry=geometry,
                rectify=config.rectify,
            ):
                logger.warning(f"[{stem}] 插图 [{block.label}] 裁剪区域无效，已跳过")
                continue
            items.append(("chart", f"![{block.label}](imgs/{img_name})"))
            logger.info(f"提取插图到: {img_save_path}")
            continue

        b64_img = encode_crop_jpeg_b64(
            img,
            block.bbox,
            max_crop_side=config.max_crop_side,
            quad=block.quad,
            geometry=geometry,
            rectify=config.rectify,
        )
        if b64_img is None:
            logger.warning(f"[{stem}] 区块 [{block.label}] 裁剪区域无效，已跳过")
            continue
        items.append(("vlm", block.label, build_vlm_payload(config.model_name, block.label, b64_img)))

    return PreparedPage(
        stem=stem,
        page_idx=page_idx,
        total_pages=total_pages,
        items=items,
        is_empty=False,
        prep_elapsed=time.perf_counter() - t0,
    )


async def request_vlm_block(
    client: httpx2.AsyncClient,
    sem: asyncio.Semaphore,
    config: Config,
    payload: dict,
    label: str,
    logger: logging.Logger,
) -> str:
    """异步请求单块 VLM 识别，支持瞬态错误指数退避重试（退避期间不占用并发槽）"""
    url = f"{config.server_url}/chat/completions"

    for attempt in range(config.max_retries + 1):
        try:
            async with sem:
                response = await client.post(url, json=payload, timeout=config.timeout)
        except httpx2.RequestError as exc:
            if attempt < config.max_retries:
                delay = min(2.0**attempt, 8.0)
                logger.warning(
                    f"区块 [{label}] 请求异常 ({exc})，{delay:.1f}s 后重试 ({attempt + 1}/{config.max_retries})"
                )
                await asyncio.sleep(delay)
                continue
            raise

        if response.status_code == 401:
            msg = f"401 Unauthorized, 检查 API Key: {response.text}"
            logger.error(msg)
            raise PermissionError(msg)

        if response.status_code in RETRYABLE_STATUS_CODES:
            if attempt < config.max_retries:
                delay = min(2.0**attempt, 8.0)
                logger.warning(
                    f"区块 [{label}] 服务端返回 {response.status_code}，{delay:.1f}s 后重试 ({attempt + 1}/{config.max_retries})"
                )
                await asyncio.sleep(delay)
                continue
            logger.error(f"Server Error ({response.status_code}): {response.text}")
            response.raise_for_status()

        if not response.is_success:
            logger.error(f"Server Error ({response.status_code}): {response.text}")
            response.raise_for_status()

        data = response.json()
        return (data["choices"][0]["message"].get("content") or "").strip()

    raise RuntimeError(f"区块 [{label}] 请求在重试后仍未成功")


def _setup_logger(output_dir: Path) -> logging.Logger:
    log_file = output_dir / "ocr2md.log"
    logger = logging.getLogger(f"ocr2md.{output_dir.resolve()}")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)

    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(formatter)
    ch = logging.StreamHandler()
    ch.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


def _close_logger(logger: logging.Logger) -> None:
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)


async def process_document_async(
    input_path: str | Path,
    config: Config,
    output_dir: str | Path | None = None,
    detector: LayoutDetector | None = None,
    client: httpx2.AsyncClient | None = None,
) -> bool:
    """异步处理 PDF 或图片文档：CPU 预取 + 跨页共享 VLM 并发池"""
    path_obj = Path(input_path)
    if not path_obj.exists() or not path_obj.is_file():
        raise FileNotFoundError(f"输入文件不存在或非文件: {input_path}")

    base_stem = path_obj.stem
    out_dir = Path(output_dir) if output_dir is not None else Path(f"output_{base_stem}")
    imgs_dir = out_dir / "imgs"
    imgs_dir.mkdir(parents=True, exist_ok=True)

    logger = _setup_logger(out_dir)
    start = time.perf_counter()
    page_stems: list[str] = []
    failed_pages: list[str] = []
    completed_count = 0

    try:
        active_detector = detector if detector is not None else get_detector()
        headers = {"Authorization": f"Bearer {config.api_key}"} if config.api_key else {}
        client_cm = (
            nullcontext(client)
            if client is not None
            else httpx2.AsyncClient(
                http2=True,
                timeout=config.timeout,
                limits=httpx2.Limits(
                    max_connections=config.max_concurrency,
                    max_keepalive_connections=config.max_concurrency,
                ),
                headers=headers,
                trust_env=False,
            )
        )

        block_sem = asyncio.Semaphore(config.max_concurrency)
        page_sem = asyncio.Semaphore(config.prefetch_pages + 1)
        queue: asyncio.Queue[PreparedPage | None] = asyncio.Queue(maxsize=config.prefetch_pages)

        async with client_cm as active_client:
            async def _produce() -> None:
                try:
                    if path_obj.suffix.lower() == ".pdf":
                        logger.info("正在逐页加载并处理 PDF...")
                        try:
                            doc_cm = pymupdf.open(path_obj)
                        except Exception as exc:
                            logger.error(f"打开 PDF 失败: {exc}")
                            failed_pages.append(base_stem)
                            return

                        with doc_cm as doc:
                            total_pages = len(doc)
                            pad_len = max(1, len(str(total_pages)))
                            for i in range(total_pages):
                                stem = f"page{(i + 1):0{pad_len}d}"
                                page_stems.append(stem)

                                expected_md = out_dir / f"{stem}.md"
                                if expected_md.exists():
                                    logger.info(f"[{stem}] 已存在，跳过处理 (断点续传)")
                                    continue

                                try:
                                    def _prep_pdf_page(page_index: int = i, page_stem: str = stem) -> PreparedPage:
                                        img = render_pdf_page(
                                            doc[page_index],
                                            dpi=config.dpi,
                                            max_side=config.max_page_side,
                                        )
                                        return prepare_page(
                                            img,
                                            stem=page_stem,
                                            page_idx=page_index + 1,
                                            total_pages=total_pages,
                                            imgs_dir=imgs_dir,
                                            detector=active_detector,
                                            config=config,
                                            logger=logger,
                                        )

                                    prepared = await asyncio.to_thread(_prep_pdf_page)
                                except Exception as exc:
                                    logger.error(f"[{stem}] 渲染或版面分析失败: {exc}")
                                    failed_pages.append(stem)
                                    continue

                                await queue.put(prepared)
                    else:
                        page_stems.append(base_stem)
                        try:
                            def _prep_img() -> PreparedPage:
                                img = load_image(path_obj)
                                return prepare_page(
                                    img,
                                    stem=base_stem,
                                    page_idx=1,
                                    total_pages=None,
                                    imgs_dir=imgs_dir,
                                    detector=active_detector,
                                    config=config,
                                    logger=logger,
                                )

                            prepared = await asyncio.to_thread(_prep_img)
                        except Exception as exc:
                            logger.error(f"读取或分析图片失败 ({path_obj}): {exc}")
                            failed_pages.append(base_stem)
                            return

                        await queue.put(prepared)
                except asyncio.CancelledError:
                    raise
                finally:
                    try:
                        queue.put_nowait(None)
                    except asyncio.QueueFull:
                        pass

            async def _run_page(prepared: PreparedPage) -> None:
                nonlocal completed_count
                vlm_start = time.perf_counter()
                output_file = out_dir / f"{prepared.stem}.md"

                if prepared.is_empty:
                    logger.warning(f"[{prepared.stem}] 未检测到任何版面元素")
                    output_file.write_text("", encoding="utf-8")
                    completed_count += 1
                    total_elapsed = time.perf_counter() - start
                    logger.info(
                        f"[{prepared.stem}] 完成, 耗时: {prepared.prep_elapsed:.2f}s, {output_file}"
                    )
                    return

                vlm_tasks: list[asyncio.Task[str]] = []
                ordered_entries: list[tuple[str, str, asyncio.Task[str] | None]] = []

                for item in prepared.items:
                    if item[0] == "chart":
                        ordered_entries.append(("chart", item[1], None))
                    else:
                        _, label, payload = item
                        task = asyncio.create_task(
                            request_vlm_block(active_client, block_sem, config, payload, label, logger)
                        )
                        vlm_tasks.append(task)
                        ordered_entries.append(("vlm", label, task))

                # 优先感知 401 PermissionError，一旦触发立即取消本页其余任务
                pending: set[asyncio.Task[str]] = set(vlm_tasks)
                while pending:
                    done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_EXCEPTION)
                    for finished in done:
                        exc = finished.exception()
                        if isinstance(exc, PermissionError):
                            for rem in pending:
                                rem.cancel()
                            if pending:
                                await asyncio.gather(*pending, return_exceptions=True)
                            raise exc

                had_errors = False
                markdown_chunks: list[str] = []
                for kind, value, task in ordered_entries:
                    if kind == "chart":
                        markdown_chunks.append(value)
                        continue
                    assert task is not None
                    exc = task.exception()
                    if exc is not None:
                        logger.error(f"处理区块 [{value}] 失败: {exc}")
                        had_errors = True
                        continue
                    formatted = format_block(value, task.result())
                    if formatted:
                        markdown_chunks.append(formatted)

                if had_errors:
                    logger.error(f"[{prepared.stem}] 存在失败区块，跳过写入 {output_file} 以便后续重试")
                    failed_pages.append(prepared.stem)
                    return

                output_file.write_text("\n\n".join(markdown_chunks), encoding="utf-8")
                completed_count += 1
                page_elapsed = prepared.prep_elapsed + (time.perf_counter() - vlm_start)
                total_elapsed = time.perf_counter() - start
                avg_speed = total_elapsed / completed_count
                progress_str = (
                    f" ({prepared.page_idx}/{prepared.total_pages})"
                    if prepared.total_pages
                    else f" ({prepared.page_idx})"
                )
                logger.info(
                    f"{progress_str}, 耗时: {page_elapsed:.2f}s, "
                    f"累计耗时: {total_elapsed:.2f}s, 累计平均速度: {avg_speed:.2f} s/page, {output_file}"
                )

            async def _run_page_guarded(prepared: PreparedPage) -> None:
                try:
                    await _run_page(prepared)
                finally:
                    page_sem.release()

            async def _consume(tg: asyncio.TaskGroup) -> None:
                while True:
                    prepared = await queue.get()
                    if prepared is None:
                        break
                    await page_sem.acquire()
                    tg.create_task(_run_page_guarded(prepared))

            try:
                async with asyncio.TaskGroup() as tg:
                    tg.create_task(_produce())
                    tg.create_task(_consume(tg))
            except* PermissionError as eg:
                raise eg.exceptions[0]

        if len(page_stems) > 1:
            combined_md_path = out_dir / f"{base_stem}_full.md"
            combined_content = []
            for stem in page_stems:
                page_md = out_dir / f"{stem}.md"
                if page_md.exists():
                    combined_content.append(page_md.read_text(encoding="utf-8"))

            if combined_content:
                combined_md_path.write_text("\n\n---\n\n".join(combined_content), encoding="utf-8")
                logger.info(f"多页 Markdown 已合并至: {combined_md_path}")

        if failed_pages:
            logger.warning(f"以下页面处理失败: {', '.join(failed_pages)}")

        logger.info(f"全部完成！总计耗时: {time.perf_counter() - start:.2f} 秒")
        return len(failed_pages) == 0
    finally:
        _close_logger(logger)


def process_document(
    input_path: str | Path,
    config: Config | None = None,
    output_dir: str | Path | None = None,
    detector: LayoutDetector | None = None,
) -> bool:
    """同步调用入口：执行异步跨页流水线"""
    return asyncio.run(
        process_document_async(
            input_path=input_path,
            config=config or Config(),
            output_dir=output_dir,
            detector=detector,
        )
    )
