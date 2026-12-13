import argparse
import os
import sys

from ocr2md import Config, process_document


def build_arg_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器"""
    defaults = Config()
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
        default=os.environ.get("OCR2MD_SERVER_URL", defaults.server_url),
        help=f"VLM server url (env: OCR2MD_SERVER_URL, default: {defaults.server_url})",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=os.environ.get("OCR2MD_MODEL_NAME", defaults.model_name),
        help=f"VLM model name (env: OCR2MD_MODEL_NAME, default: {defaults.model_name})",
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
        default=defaults.dpi,
        help=f"PDF rendering DPI (default: {defaults.dpi})",
    )
    parser.add_argument(
        "--max-page-side",
        type=int,
        default=defaults.max_page_side,
        help=f"Maximum long edge in pixels for rendered PDF pages (default: {defaults.max_page_side})",
    )
    parser.add_argument(
        "--max-crop-side",
        type=int,
        default=defaults.max_crop_side,
        help=f"Maximum long edge in pixels for cropped blocks sent to VLM (default: {defaults.max_crop_side})",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=defaults.max_concurrency,
        help=f"Maximum concurrent VLM requests across active pages (default: {defaults.max_concurrency})",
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
