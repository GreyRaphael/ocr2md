import argparse
import os
import sys

from ocr2md import Config, process_document
from ocr2md.pipeline import DEFAULT_MODEL_NAME, DEFAULT_SERVER_URL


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
    parser.add_argument(
        "--max-page-side",
        type=int,
        default=2400,
        help="Maximum long edge in pixels for rendered PDF pages (default: 2400)",
    )
    parser.add_argument(
        "--max-crop-side",
        type=int,
        default=1600,
        help="Maximum long edge in pixels for cropped blocks sent to VLM (default: 1600)",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=8,
        help="Maximum concurrent VLM requests across active pages (default: 8)",
    )
    parser.add_argument(
        "--rectify",
        action="store_true",
        help="Enable PP-DocLayoutV4 geometric rectification for rotated or skewed pages",
    )
    parser.add_argument(
        "--parse-charts",
        action="store_true",
        help="Parse charts into structured tables via PaddleOCR-VL-1.8 Chart Recognition",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI 主入口，返回标准进程退出码"""
    args = build_arg_parser().parse_args(argv)
    try:
        config = Config(
            server_url=args.server_url,
            model_name=args.model_name,
            api_key=args.api_key,
            dpi=args.dpi,
            max_page_side=args.max_page_side,
            max_crop_side=args.max_crop_side,
            max_concurrency=args.max_concurrency,
            rectify=args.rectify,
            parse_charts=args.parse_charts,
        )
        return 0 if process_document(args.input, config=config, output_dir=args.output) else 1
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
