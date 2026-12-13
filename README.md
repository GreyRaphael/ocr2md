# OCR2MD

一个高性能、轻量级的文档转换工具，可将复杂排版的 PDF 文档与图片快速转换为结构化的 Markdown 文件。

## 核心架构

`ocr2md` 围绕高并发速度与低内存占用设计：

1. **本地版面分析**：使用 `rapid-layout`（ONNX `PP-DocLayoutV3`）在 CPU 上完全离线识别文档版面元素（标题、段落、表格、公式、图表、脚注、算法等）。
2. **零磁盘 I/O 与安全裁剪**：直接在内存中完成边界框限幅裁剪（过滤越界与退化框），并使用高质量 JPEG（95 质量）压缩以降低网络传输体积。
3. **多路复用并发识别**：基于 `niquests` 的 HTTP/2 多路复用会话（内建 `retries=2` 重试）并发发送各版面区块的识别请求，充分压榨目标 VLM 服务端（如 `llama.cpp`）吞吐量。
4. **懒加载与断点续传**：按可配置 DPI（`--dpi`，默认 `150`）逐页渲染并释放 PDF 页面以防止内存溢出（OOM）；支持按页断点续传，自动跳过已完成的 `pageXX.md`。

## 快速开始

使用 `uv` 直接运行：

```bash
uv run main.py input/your_file.pdf
```

默认输出目录为 `output_<输入文件名>/`（可通过 `-o` / `--output` 自定义），包含以下内容：

- `imgs/`：自动提取的图表与插图（无损 `.png` 格式）。
- `page01.md`, `page02.md`, ...：补零命名的单页格式化 Markdown 结果（单页内仅当全部区块识别成功时才落盘）。
- `<输入文件名>_full.md`：多页文档合并后的完整 Markdown 文件。
- `ocr2md.log`：包含每页耗时与平均速度统计的运行日志。

## 参数与环境变量配置

可以通过命令行参数或环境变量覆盖 VLM 服务端与渲染配置：

```bash
uv run main.py input/example.pdf \
    --server-url http://172.31.80.1:8080/v1 \
    --api-key sk-xxxxxx \
    --model-name PaddleOCR-Q4_K_M \
    -o output_example \
    --dpi 150
```

### 命令行参数

- `input`：输入图片或 PDF 文件路径（可选，默认：`input/formula-handwritten.webp`）。
- `--server-url`：VLM 服务端地址（环境变量 `OCR2MD_SERVER_URL`，默认：`http://172.31.80.1:8080/v1`）。
- `--model-name`：VLM 模型名称（环境变量 `OCR2MD_MODEL_NAME`，默认：`PaddleOCR-Q4_K_M`）。
- `--api-key`：VLM 服务端可选 API Key（环境变量 `OCR2MD_API_KEY` 或 `OPENAI_API_KEY`）。
- `-o`, `--output`：自定义输出目录路径（默认：`output_<输入文件名>`）。
- `--dpi`：PDF 渲染分辨率 DPI（默认：`150`）。

---

## 性能参考

*基于面向对象架构与多路复用并发请求 + 懒加载方案的实测耗时：*

**当前版本（ocr2md）：**
- **fupeng3.pdf**（6 页）：31.02s（约 5.17s/页）
- **fupeng3_1.png**：31.31s
- **test_footnote.png**：4.94s
- **test_formula.jpg**：9.22s
- **test_table_1.png**：5.69s
- **formula-handwritten.webp**：16.16s
