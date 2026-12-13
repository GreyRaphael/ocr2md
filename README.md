# OCR2MD

一个极致轻量、高性能的文档转 Markdown 工具，可将复杂排版的 PDF 文档与图片快速转换为结构化的 Markdown 文件。

## 核心架构与依赖

项目仅保留 **5 个直接依赖**（`httpx2[http2]`、`numpy`、`onnxruntime`、`pillow`、`pymupdf-lite`），无 `opencv-python`、`rapid-layout` 或 `niquests` 等冗余重依赖：

1. **独立本地版面推理（[ocr2md/layout.py](ocr2md/layout.py)）**：基于 `onnxruntime` + `Pillow` + `numpy` 原生运行 `PP-DocLayoutV3`（CPU）。首次运行会自动流式下载并校验 SHA256 至 `~/.cache/ocr2md/pp_doc_layoutv3.onnx`（可通过 `OCR2MD_MODEL_PATH` 指定本地模型路径）。
2. **分辨率限幅与安全图像处理（[ocr2md/imaging.py](ocr2md/imaging.py)）**：
   - 使用 `pymupdf-lite` 按 `--dpi` 与 `--max-page-side`（默认 `2400px`）限制渲染页面最大长边，防止扫描版大尺寸 PDF 内存与计算膨胀。
   - 裁剪边界框自动限幅并过滤退化框；透明图片以白底合成；发送给 VLM 的区块长边按 `--max-crop-side`（默认 `1600px`）等比限幅并以 JPEG 95 Base64 编码。
3. **异步跨页流水线并发（[ocr2md/pipeline.py](ocr2md/pipeline.py)）**：基于 `httpx2[http2]` 与 `asyncio` 实现生产者-消费者流水线——CPU 预取后续页面的版面结果并立即释放原图内存，所有活跃页面共享同一个 `--max-concurrency` 并发池向 VLM 服务发请求，并支持瞬态错误指数退避重试与 401 鉴权失败快速中止。
4. **页级断点续传**：自动跳过已生成的 `pageXX.md`，单页内仅当所有区块识别成功时才写入对应 `.md`。

## 目录结构

```text
ocr2md/
├── __init__.py       # 公共接口导出 (Config, LayoutDetector, process_document 等)
├── imaging.py        # Pillow + pymupdf-lite 图像加载、限幅渲染与裁剪编码
├── layout.py         # PP-DocLayoutV3 ONNX 模型下载校验与前后处理推理
└── pipeline.py       # httpx2[http2] 异步跨页生产者-消费者流水线
main.py               # 轻量命令行入口
tests/                # 单元测试 (imaging/layout、pipeline、CLI)
```

## 快速开始

使用 `uv` 直接运行：

```bash
uv run main.py input/your_file.pdf
```

默认输出目录为 `output_<输入文件名>/`（可通过 `-o` / `--output` 自定义），包含以下内容：

- `imgs/`：自动提取的图表与插图（无损 `.png` 格式）。
- `page01.md`, `page02.md`, ...：补零命名的单页格式化 Markdown 结果。
- `<输入文件名>_full.md`：多页文档合并后的完整 Markdown 文件。
- `ocr2md.log`：包含每页耗时与平均速度统计的运行日志。

## 参数与环境变量配置

可以通过命令行参数或环境变量覆盖 VLM 服务端与流水线配置：

```bash
uv run main.py input/example.pdf \
    --server-url http://172.31.80.1:8080/v1 \
    --api-key sk-xxxxxx \
    --model-name PaddleOCR-Q4_K_M \
    -o output_example \
    --dpi 150 \
    --max-page-side 2400 \
    --max-crop-side 1600 \
    --max-concurrency 8
```

### 命令行参数

- `input`：输入图片或 PDF 文件路径（可选，默认：`input/formula-handwritten.webp`）。
- `--server-url`：VLM 服务端地址（环境变量 `OCR2MD_SERVER_URL`，默认：`http://172.31.80.1:8080/v1`）。
- `--model-name`：VLM 模型名称（环境变量 `OCR2MD_MODEL_NAME`，默认：`PaddleOCR-Q4_K_M`）。
- `--api-key`：VLM 服务端可选 API Key（环境变量 `OCR2MD_API_KEY` 或 `OPENAI_API_KEY`）。
- `-o`, `--output`：自定义输出目录路径（默认：`output_<输入文件名>`）。
- `--dpi`：PDF 渲染分辨率 DPI（默认：`150`）。
- `--max-page-side`：PDF 渲染页最大长边像素上限（默认：`2400`）。
- `--max-crop-side`：发送给 VLM 的单个裁剪区块最大长边像素上限（默认：`1600`）。
- `--max-concurrency`：跨页共享的最大并发 VLM 请求数（默认：`8`）。

### 环境变量

- `OCR2MD_SERVER_URL`：`--server-url` 默认值。
- `OCR2MD_MODEL_NAME`：`--model-name` 默认值。
- `OCR2MD_API_KEY` / `OPENAI_API_KEY`：`--api-key` 默认值。
- `OCR2MD_MODEL_PATH`：可选，指定本地 `pp_doc_layoutv3.onnx` 模型路径以跳过缓存下载。

## 测试

运行全量单元测试：

```bash
uv run python -m unittest discover -s tests -v
```
