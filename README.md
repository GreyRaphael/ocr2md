# OCR2MD

一个极致轻量、高性能的文档转 Markdown 工具，全面拥抱 **PP-DocLayoutV4** 与 **PaddleOCR-VL-1.8**，可将复杂排版 PDF、扫描件与手机拍照文档快速转换为结构化 Markdown。

## 核心架构与依赖

项目仅保留 **5 个直接依赖**（`httpx2[http2]`、`numpy`、`onnxruntime`、`pillow`、`pymupdf-lite`），无 `opencv-python`、`rapid-layout` 或 `niquests` 等冗余重依赖：

1. **PP-DocLayoutV4 独立版面推理（[ocr2md/layout.py](ocr2md/layout.py)）**：
   - 基于 `onnxruntime` + `Pillow` + `numpy` 原生运行官方 `PP-DocLayoutV4`（无 Mask 分支，直接回归四点四边形）。
   - 内置 **D²RO**（局部直接后继 + 全局反对称优先矩阵）双关系阅读顺序解码，多栏排版顺序更稳。
   - 输出页面几何形变参数，支持通过 `--rectify` 按需启用无损 90° 旋转或透视纠偏。
   - 首次运行自动流式下载并校验 SHA256 至 `~/.cache/ocr2md/pp_doc_layoutv4.onnx`（可通过 `OCR2MD_MODEL_PATH` 覆盖）。
2. **分辨率限幅与纯 Pillow 图像纠偏（[ocr2md/imaging.py](ocr2md/imaging.py)）**：
   - `pymupdf-lite` 按 `--dpi` 与 `--max-page-side`（默认 `2400px`）限制渲染长边，避免扫描版大尺寸 PDF 内存与计算膨胀。
   - VLM 输入区块按 `--max-crop-side`（默认 `1600px`）等比限幅并以 JPEG 95 Base64 编码；透明图片白底合成。
3. **适配 PaddleOCR-VL-1.8 与异步跨页流水线（[ocr2md/pipeline.py](ocr2md/pipeline.py)）**：
   - 默认模型名为 `PaddleOCR-VL-1.8`，使用原生任务指令前缀（`OCR:`、`Table Recognition:`、`Formula Recognition:`、`Chart Recognition:`、`Seal Recognition:`）。
   - 内置 `otsl_to_markdown` 解析器，自动将 OTSL 表格输出（`<fcel>` / `<nl>` / `<lcel>` / `<ucel>` / `<xcel>`）转为 Markdown 表格，含合并单元格时自动转为带 `colspan`/`rowspan` 的 HTML `<table>`。
   - 支持 `--parse-charts` 将图表直接识别为结构化表格（默认保存无损 `.png` 插图）。
   - 基于 `httpx2[http2]` + `asyncio` 生产者-消费者流水线：CPU 预取后续页面并立即释放原图内存，跨页共享 `--max-concurrency` 并发池，支持瞬态重试与 401 快速中止。
4. **页级断点续传**：自动跳过已完成的 `pageXX.md`，单页内全部区块识别成功才落盘。

## 目录结构

```text
ocr2md/
├── __init__.py       # 公共接口导出 (Config, LayoutDetector, LayoutResult, otsl_to_markdown 等)
├── imaging.py        # Pillow + pymupdf-lite 限幅渲染、裁剪与 90°/透视纠偏
├── layout.py         # PP-DocLayoutV4 ONNX 模型下载校验、D²RO 阅读顺序与几何参数解析
└── pipeline.py       # httpx2[http2] 异步跨页流水线、原生提示词与 OTSL 表格转换
main.py               # 轻量命令行入口
tests/                # 单元测试 (layout/imaging、pipeline/OTSL、CLI)
```

## 快速开始

使用 `uv` 直接运行：

```bash
uv run main.py input/your_file.pdf
```

若处理手机拍照、歪斜或旋转页面，可开启几何纠偏；若希望把图表也转为数据表格，可开启图表识别：

```bash
uv run main.py input/photo_doc.jpg --rectify --parse-charts
```

默认输出目录为 `output_<输入文件名>/`（可通过 `-o` / `--output` 自定义），包含以下内容：

- `imgs/`：自动提取的插图与未启用 `--parse-charts` 时的图表（无损 `.png` 格式）。
- `page01.md`, `page02.md`, ...：补零命名的单页格式化 Markdown 结果。
- `<输入文件名>_full.md`：多页文档合并后的完整 Markdown 文件。
- `ocr2md.log`：包含每页耗时与平均速度统计的运行日志。

## 参数与环境变量配置

可以通过命令行参数或环境变量覆盖 VLM 服务端与流水线配置：

```bash
uv run main.py input/example.pdf \
    --server-url http://172.31.80.1:8080/v1 \
    --api-key sk-xxxxxx \
    --model-name PaddleOCR-VL-1.8 \
    -o output_example \
    --dpi 150 \
    --max-page-side 2400 \
    --max-crop-side 1600 \
    --max-concurrency 8 \
    --rectify \
    --parse-charts
```

### 命令行参数

- `input`：输入图片或 PDF 文件路径（可选，默认：`input/formula-handwritten.webp`）。
- `--server-url`：VLM 服务端地址（环境变量 `OCR2MD_SERVER_URL`，默认：`http://172.31.80.1:8080/v1`）。
- `--model-name`：VLM 模型名称（环境变量 `OCR2MD_MODEL_NAME`，默认：`PaddleOCR-VL-1.8`）。
- `--api-key`：VLM 服务端可选 API Key（环境变量 `OCR2MD_API_KEY` 或 `OPENAI_API_KEY`）。
- `-o`, `--output`：自定义输出目录路径（默认：`output_<输入文件名>`）。
- `--dpi`：PDF 渲染分辨率 DPI（默认：`150`）。
- `--max-page-side`：PDF 渲染页最大长边像素上限（默认：`2400`）。
- `--max-crop-side`：发送给 VLM 的单个裁剪区块最大长边像素上限（默认：`1600`）。
- `--max-concurrency`：跨页共享的最大并发 VLM 请求数（默认：`8`）。
- `--rectify`：启用 PP-DocLayoutV4 页面旋转/透视几何纠偏（默认关闭）。
- `--parse-charts`：使用 PaddleOCR-VL-1.8 `Chart Recognition:` 将图表解析为结构化表格（默认保存为 PNG）。

### 环境变量

- `OCR2MD_SERVER_URL`：`--server-url` 默认值。
- `OCR2MD_MODEL_NAME`：`--model-name` 默认值。
- `OCR2MD_API_KEY` / `OPENAI_API_KEY`：`--api-key` 默认值。
- `OCR2MD_MODEL_PATH`：可选，指定本地 `pp_doc_layoutv4.onnx` 模型路径以跳过缓存下载。

## 测试

运行全量单元测试：

```bash
uv run python -m unittest discover -s tests -v
```
