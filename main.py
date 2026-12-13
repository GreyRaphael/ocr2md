import argparse
import base64
from functools import lru_cache
import logging
import os
from pathlib import Path
import sys
import time

import cv2
import niquests
import numpy as np
from rapid_layout import EngineType, ModelType, RapidLayout, RapidLayoutInput


DEFAULT_SERVER_URL = "http://172.31.80.1:8080/v1"
DEFAULT_MODEL_NAME = "PaddleOCR-Q4_K_M"
DEFAULT_IGNORE_LABELS = [
    "number",
    "header",
    "header_image",
    "footer",
    "footer_image",
    "aside_text",
]


@lru_cache(maxsize=1)
def get_layout_engine() -> RapidLayout:
    """初始化并缓存 RapidLayout 引擎，保证全局只加载一次模型"""
    return RapidLayout(
        cfg=RapidLayoutInput(
            model_type=ModelType.PP_DOC_LAYOUTV3,
            engine_type=EngineType.ONNXRUNTIME,
            conf_thresh=0.35,
            iou_thresh=0.35,
        )
    )


class OCR2MDProcessor:
    """
    轻量级 OCR 转 Markdown 处理器。
    结合了 PP-DocLayoutV3 的本地极速版面分析与远端大模型 (如 llama.cpp) 的并发 OCR 能力。
    """

    # 针对不同排版元素的专用提示词映射
    PROMPT_MAPPING = {
        "text": "OCR:",
        "content": "OCR:",
        "doc_title": "OCR:",
        "paragraph_title": "OCR:",
        "table": "Convert this table into a Markdown table:",
        "display_formula": "Formula Recognition:",
        "inline_formula": "Formula Recognition:",
        "seal": "Seal Recognition:",
        "algorithm": "Convert this algorithm into a Markdown code block, strictly preserving indentation:",
    }

    def __init__(
        self,
        input_path: str,
        server_url: str,
        model_name: str,
        ignore_labels: list[str],
        api_key: str | None = None,
        output_dir: str | Path | None = None,
        dpi: int = 150,
        layout_engine: RapidLayout | None = None,
    ):
        """初始化处理器，绑定所有上下文状态"""
        if dpi <= 0:
            raise ValueError(f"dpi 必须为正整数，当前值: {dpi}")

        self.input_path = input_path
        self.server_url = server_url.rstrip("/")
        self.model_name = model_name
        self.ignore_labels = set(ignore_labels)
        self.api_key = api_key
        self.dpi = dpi

        # 路径与目录初始化
        self.path_obj = Path(input_path)
        self.base_stem = self.path_obj.stem
        self.output_dir = Path(output_dir) if output_dir is not None else Path(f"output_{self.base_stem}")
        self.imgs_dir = self.output_dir / "imgs"

        # 提前检查文件是否存在以避免生成空目录
        if not self.path_obj.exists() or not self.path_obj.is_file():
            raise FileNotFoundError(f"输入文件不存在或非文件: {input_path}")

        self.imgs_dir.mkdir(parents=True, exist_ok=True)

        # 初始化日志和版面分析模型
        self.logger = self._setup_logger()
        self.layout_engine = layout_engine if layout_engine is not None else get_layout_engine()

    def _setup_logger(self) -> logging.Logger:
        """配置双路输出日志 (控制台 + 文件)"""
        log_file = self.output_dir / "ocr2md.log"
        logger = logging.getLogger(self.base_stem)
        logger.setLevel(logging.INFO)
        logger.propagate = False

        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)

        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setLevel(logging.INFO)
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)

        formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        fh.setFormatter(formatter)
        ch.setFormatter(formatter)

        logger.addHandler(fh)
        logger.addHandler(ch)
        return logger

    def close(self) -> None:
        """关闭并清理日志句柄"""
        for handler in list(self.logger.handlers):
            handler.close()
            self.logger.removeHandler(handler)

    @staticmethod
    def _crop_image(img_cv: np.ndarray, bbox: list | np.ndarray) -> np.ndarray | None:
        """将边界框限制在图像有效范围内并裁剪，无效或退化区域返回 None"""
        if len(bbox) < 4:
            return None
        h, w = img_cv.shape[:2]
        x1, y1, x2, y2 = (int(v) for v in bbox[:4])
        x1 = max(0, min(w, x1))
        x2 = max(0, min(w, x2))
        y1 = max(0, min(h, y1))
        y2 = max(0, min(h, y2))
        if x2 <= x1 or y2 <= y1:
            return None
        return img_cv[y1:y2, x1:x2]

    @classmethod
    def _crop_to_base64(cls, img_cv: np.ndarray, bbox: list | np.ndarray) -> str | None:
        """将 numpy 图片矩阵根据边界框裁剪，并返回高质量 JPEG 的 Base64 编码"""
        cropped = cls._crop_image(img_cv, bbox)
        if cropped is None:
            return None
        # 使用 JPG 95 质量，肉眼无损且比 PNG base64 体积小 50% 以上
        ok, buffer = cv2.imencode(".jpg", cropped, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        if not ok:
            return None
        img_str = base64.b64encode(buffer).decode("utf-8")
        return f"data:image/jpeg;base64,{img_str}"

    @classmethod
    def _save_crop_image(cls, img_cv: np.ndarray, bbox: list | np.ndarray, save_path: Path) -> bool:
        """将图片裁剪并保存到本地"""
        cropped = cls._crop_image(img_cv, bbox)
        if cropped is None:
            return False
        return bool(cv2.imwrite(str(save_path), cropped))

    def _build_vlm_payload(self, img_cv: np.ndarray, box: list | np.ndarray, label: str) -> dict | None:
        """构建用于发送给大模型的 JSON Payload"""
        base64_image = self._crop_to_base64(img_cv, box)
        if base64_image is None:
            return None
        prompt = self.PROMPT_MAPPING.get(label, "OCR:")
        return {
            "model": self.model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": base64_image}},
                    ],
                }
            ],
            "temperature": 0.0,
        }

    def _log_page_completion(
        self,
        image_stem: str,
        output_file: Path,
        page_elapsed: float,
        global_start: float | None,
        current_page_idx: int | None,
        total_pages: int | None,
        processed_pages_count: int | None,
    ) -> None:
        """记录单页完成耗时与平均速度"""
        stats_count = processed_pages_count if processed_pages_count is not None else current_page_idx

        if global_start is not None and stats_count is not None and stats_count > 0:
            total_elapsed = time.time() - global_start
            avg_speed = total_elapsed / stats_count
            progress_str = f" ({current_page_idx}/{total_pages})" if total_pages else f" ({current_page_idx})"
            log_msg = (
                f"{progress_str}, 耗时: {page_elapsed:.2f}s, "
                f"累计耗时: {total_elapsed:.2f}s, 累计平均速度: {avg_speed:.2f} s/page"
            )
        else:
            log_msg = f"[{image_stem}] 完成, 耗时: {page_elapsed:.2f}s"
        self.logger.info(f"{log_msg}, {output_file}")

    def _process_page(
        self,
        img_cv: np.ndarray,
        image_stem: str,
        client: niquests.Session,
        global_start: float | None = None,
        current_page_idx: int | None = None,
        total_pages: int | None = None,
        processed_pages_count: int | None = None,
    ) -> bool:
        """处理单一页面：版面分析 -> 切割图表保存 -> 并发 OCR 识别 -> 生成 Markdown"""
        page_start = time.time()
        output_file = self.output_dir / f"{image_stem}.md"

        # 1. 运行本地版面分析模型
        results = self.layout_engine(img_cv)
        if results.boxes is None or len(results.boxes) == 0:
            self.logger.warning(f"[{image_stem}] 未检测到任何版面元素")
            output_file.write_text("", encoding="utf-8")
            self._log_page_completion(
                image_stem, output_file, time.time() - page_start,
                global_start, current_page_idx, total_pages, processed_pages_count,
            )
            return True

        items_to_process: list[tuple] = []
        chart_counter = 0
        had_errors = False

        # 2. 利用复用 Session 并发抛出所有网络 IO 请求
        for box, label, _ in zip(results.boxes, results.class_names, results.scores):
            if label in self.ignore_labels:
                continue

            if label in {"chart", "image"}:
                chart_counter += 1
                img_name = f"{image_stem}_{label}_{chart_counter}.png"
                img_save_path = self.imgs_dir / img_name
                if not self._save_crop_image(img_cv, box, img_save_path):
                    self.logger.warning(f"[{image_stem}] 插图 [{label}] 裁剪区域无效，已跳过")
                    continue
                items_to_process.append(("chart", f"![{label}](imgs/{img_name})"))
                self.logger.info(f"提取插图到: {img_save_path}")
                continue

            payload = self._build_vlm_payload(img_cv, box, label)
            if payload is None:
                self.logger.warning(f"[{image_stem}] 区块 [{label}] 裁剪区域无效，已跳过")
                continue

            try:
                # multiplexed=True 时 post 不阻塞，立即返回 Lazy Response
                response = client.post(
                    f"{self.server_url}/chat/completions",
                    json=payload,
                    timeout=120.0,
                )
                items_to_process.append(("vlm", label, response))
            except Exception as exc:
                self.logger.error(f"发送区块 [{label}] 请求失败: {exc}")
                had_errors = True

        # 阻塞统一等待这页的并发请求全部结束
        try:
            client.gather()
        except Exception as exc:
            self.logger.error(f"[{image_stem}] 并发请求等待失败: {exc}")
            return False

        # 3. 按原始版面顺序组合 Markdown
        markdown_chunks: list[str] = []
        for item in items_to_process:
            if item[0] == "chart":
                markdown_chunks.append(item[1])
                continue

            _, label, response = item
            # 鉴权失败立即向上抛出，避免继续发送无效请求
            if response.status_code == 401:
                error_msg = f"401 Unauthorized, 检查 API Key: {response.text}"
                self.logger.error(error_msg)
                raise PermissionError(error_msg)

            try:
                if not response.ok:
                    self.logger.error(f"Server Error ({response.status_code}): {response.text}")
                response.raise_for_status()
                content = (response.json()["choices"][0]["message"].get("content") or "").strip()
                if not content:
                    continue

                if label == "doc_title":
                    markdown_chunks.append(content if content.startswith("#") else f"# {content}")
                elif label == "paragraph_title":
                    markdown_chunks.append(content if content.startswith("#") else f"## {content}")
                elif label in {"footnote", "vision_footnote"}:
                    markdown_chunks.append(f"> [脚注]: {content}")
                else:
                    markdown_chunks.append(content)
            except Exception as exc:
                self.logger.error(f"处理区块 [{label}] 失败: {exc}")
                had_errors = True

        # 任意区块识别失败时不落盘，避免残缺页破坏断点续传
        if had_errors:
            self.logger.error(f"[{image_stem}] 存在失败区块，跳过写入 {output_file} 以便后续重试")
            return False

        # 4. 保存并记录耗时日志
        output_file.write_text("\n\n".join(markdown_chunks), encoding="utf-8")
        self._log_page_completion(
            image_stem, output_file, time.time() - page_start,
            global_start, current_page_idx, total_pages, processed_pages_count,
        )
        return True

    def run(self) -> bool:
        """启动文档处理流程；全部成功返回 True，存在失败返回 False"""
        start = time.time()
        page_stems: list[str] = []
        failed_pages: list[str] = []
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

        # 在整个文档处理生命周期内复用同一个 HTTP/2 Session，避免跨页 TLS 握手开销
        with niquests.Session(multiplexed=True, retries=2, headers=headers) as client:
            client.trust_env = False

            if self.path_obj.suffix.lower() == ".pdf":
                try:
                    import pymupdf
                except ImportError:
                    self.logger.error("处理 PDF 需要安装 pymupdf-lite: uv add pymupdf-lite")
                    return False

                self.logger.info("正在逐页加载并处理 PDF...")
                try:
                    doc_cm = pymupdf.open(self.input_path)
                except Exception as exc:
                    self.logger.error(f"打开 PDF 失败: {exc}")
                    return False

                with doc_cm as doc:
                    total_pages = len(doc)
                    pad_len = max(1, len(str(total_pages)))
                    processed_count = 0

                    for i in range(total_pages):
                        current_stem = f"page{(i + 1):0{pad_len}d}"
                        page_stems.append(current_stem)

                        expected_md = self.output_dir / f"{current_stem}.md"
                        if expected_md.exists():
                            self.logger.info(f"[{current_stem}] 已存在，跳过处理 (断点续传)")
                            continue

                        processed_count += 1
                        try:
                            pix = doc[i].get_pixmap(dpi=self.dpi, alpha=False)
                            img_array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
                            if pix.n == 3:
                                img_cv = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
                            else:
                                img_cv = cv2.cvtColor(img_array, cv2.COLOR_GRAY2BGR)

                            ok = self._process_page(
                                img_cv,
                                current_stem,
                                client=client,
                                global_start=start,
                                current_page_idx=i + 1,
                                total_pages=total_pages,
                                processed_pages_count=processed_count,
                            )
                            if not ok:
                                failed_pages.append(current_stem)
                        except PermissionError:
                            raise
                        except Exception as exc:
                            self.logger.error(f"[{current_stem}] 处理失败: {exc}")
                            failed_pages.append(current_stem)
            else:
                img_cv = cv2.imread(self.input_path)
                if img_cv is None:
                    self.logger.error(f"读取图片失败: {self.input_path}")
                    return False

                page_stems.append(self.base_stem)
                try:
                    ok = self._process_page(
                        img_cv,
                        self.base_stem,
                        client=client,
                        global_start=start,
                        current_page_idx=1,
                    )
                    if not ok:
                        failed_pages.append(self.base_stem)
                except PermissionError:
                    raise
                except Exception as exc:
                    self.logger.error(f"[{self.base_stem}] 处理失败: {exc}")
                    failed_pages.append(self.base_stem)

        # 合并多页 Markdown
        if len(page_stems) > 1:
            combined_md_path = self.output_dir / f"{self.base_stem}_full.md"
            combined_content = []
            for stem in page_stems:
                page_md = self.output_dir / f"{stem}.md"
                if page_md.exists():
                    combined_content.append(page_md.read_text(encoding="utf-8"))

            if combined_content:
                combined_md_path.write_text("\n\n---\n\n".join(combined_content), encoding="utf-8")
                self.logger.info(f"多页 Markdown 已合并至: {combined_md_path}")

        if failed_pages:
            self.logger.warning(f"以下页面处理失败: {', '.join(failed_pages)}")

        self.logger.info(f"全部完成！总计耗时: {time.time() - start:.2f} 秒")
        return len(failed_pages) == 0


def build_arg_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器"""
    parser = argparse.ArgumentParser(description="OCR2MD: Lightweight document processing pipeline")
    parser.add_argument(
        "input",
        nargs="?",
        type=str,
        default="input/formula-handwritten.webp",
        help="Path to the input image or PDF file",
    )
    parser.add_argument(
        "--server-url",
        type=str,
        default=os.environ.get("OCR2MD_SERVER_URL", DEFAULT_SERVER_URL),
        help=f"VLM server url (env: OCR2MD_SERVER_URL, default: {DEFAULT_SERVER_URL})",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=os.environ.get("OCR2MD_MODEL_NAME", DEFAULT_MODEL_NAME),
        help=f"VLM model name (env: OCR2MD_MODEL_NAME, default: {DEFAULT_MODEL_NAME})",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=os.environ.get("OCR2MD_API_KEY") or os.environ.get("OPENAI_API_KEY"),
        help="Optional API key for the VLM server (env: OCR2MD_API_KEY or OPENAI_API_KEY)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="Output directory path (default: output_<input_stem>)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="PDF rendering DPI (default: 150)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI 主入口，返回标准进程退出码"""
    args = build_arg_parser().parse_args(argv)
    processor: OCR2MDProcessor | None = None
    try:
        processor = OCR2MDProcessor(
            input_path=args.input,
            server_url=args.server_url,
            model_name=args.model_name,
            ignore_labels=DEFAULT_IGNORE_LABELS,
            api_key=args.api_key,
            output_dir=args.output,
            dpi=args.dpi,
        )
        return 0 if processor.run() else 1
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        if processor is not None:
            processor.close()


if __name__ == "__main__":
    sys.exit(main())
