from dataclasses import dataclass
from functools import lru_cache
import hashlib
import os
from pathlib import Path

import httpx2
import numpy as np
import onnxruntime as ort
from PIL import Image


MODEL_URL = (
    "https://www.modelscope.cn/models/RapidAI/RapidLayout/resolve/v1.2.0/"
    "onnx/pp_doc_layout/pp_doc_layoutv3.onnx"
)
MODEL_SHA256 = "250dbad1dfb9e4983fab75e1bf5085cd56ec3f41d5c7d0f8623ec74856e7aa67"
DEFAULT_MODEL_PATH = Path.home() / ".cache" / "ocr2md" / "pp_doc_layoutv3.onnx"
INPUT_SIZE = (800, 800)


@dataclass(frozen=True, slots=True)
class LayoutBlock:
    """版面检测输出的单个区域块"""

    label: str
    score: float
    bbox: tuple[int, int, int, int]


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_model(model_path: str | Path | None = None) -> Path:
    """确保 PP-DocLayoutV3 ONNX 模型存在且校验通过，缺失时自动流式下载并验证 SHA256"""
    env_path = os.environ.get("OCR2MD_MODEL_PATH")
    target = Path(model_path or env_path) if (model_path or env_path) else DEFAULT_MODEL_PATH

    if model_path or env_path:
        if target.is_file():
            return target
        raise FileNotFoundError(f"指定的版面模型文件不存在: {target}")

    if target.is_file() and _file_sha256(target) == MODEL_SHA256:
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.tmp")
    digest = hashlib.sha256()
    try:
        with httpx2.Client(follow_redirects=True, timeout=120.0, trust_env=False) as client:
            with client.stream("GET", MODEL_URL) as resp:
                resp.raise_for_status()
                with tmp_path.open("wb") as f:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                        f.write(chunk)
                        digest.update(chunk)
        actual_sha = digest.hexdigest()
        if actual_sha != MODEL_SHA256:
            raise ValueError(f"模型 SHA256 校验失败: 期望 {MODEL_SHA256}, 实际 {actual_sha}")
        tmp_path.replace(target)
        return target
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _box_iou_inclusive(box1: np.ndarray, box2: np.ndarray) -> float:
    x1 = max(float(box1[0]), float(box2[0]))
    y1 = max(float(box1[1]), float(box2[1]))
    x2 = min(float(box1[2]), float(box2[2]))
    y2 = min(float(box1[3]), float(box2[3]))
    inter = max(0.0, x2 - x1 + 1.0) * max(0.0, y2 - y1 + 1.0)
    area1 = max(0.0, float(box1[2]) - float(box1[0]) + 1.0) * max(0.0, float(box1[3]) - float(box1[1]) + 1.0)
    area2 = max(0.0, float(box2[2]) - float(box2[0]) + 1.0) * max(0.0, float(box2[3]) - float(box2[1]) + 1.0)
    union = area1 + area2 - inter
    return inter / union if union > 0.0 else 0.0


def _layout_nms(boxes: np.ndarray, iou_same: float = 0.6, iou_diff: float = 0.98) -> list[int]:
    order = np.argsort(boxes[:, 1])[::-1]
    keep: list[int] = []
    while order.size > 0:
        curr = int(order[0])
        keep.append(curr)
        if order.size == 1:
            break
        curr_cls = boxes[curr, 0]
        curr_coords = boxes[curr, 2:6]
        remaining: list[int] = []
        for idx in order[1:]:
            i = int(idx)
            thresh = iou_same if boxes[i, 0] == curr_cls else iou_diff
            if _box_iou_inclusive(curr_coords, boxes[i, 2:6]) < thresh:
                remaining.append(i)
        order = np.array(remaining, dtype=order.dtype)
    return keep


def _overlap_small_ratio(b1: tuple[int, int, int, int], b2: tuple[int, int, int, int]) -> float:
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0
    area1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    area2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    ref = min(area1, area2)
    return inter / ref if ref > 0 else 0.0


def _filter_overlap_blocks(blocks: list[LayoutBlock]) -> list[LayoutBlock]:
    candidates = [
        b
        for b in blocks
        if b.label != "reference" and (b.bbox[2] - b.bbox[0]) >= 6 and (b.bbox[3] - b.bbox[1]) >= 6
    ]
    dropped: set[int] = set()
    n = len(candidates)

    for i in range(n):
        if i in dropped:
            continue
        for j in range(i + 1, n):
            if i in dropped or j in dropped:
                continue
            bi, bj = candidates[i], candidates[j]
            ratio = _overlap_small_ratio(bi.bbox, bj.bbox)
            if bi.label == "inline_formula" or bj.label == "inline_formula":
                if ratio > 0.5:
                    if bi.label == "inline_formula":
                        dropped.add(i)
                    if bj.label == "inline_formula":
                        dropped.add(j)
                continue
            if ratio > 0.7:
                if (bi.label == "image" or bj.label == "image") and bi.label != bj.label:
                    continue
                area_i = (bi.bbox[2] - bi.bbox[0]) * (bi.bbox[3] - bi.bbox[1])
                area_j = (bj.bbox[2] - bj.bbox[0]) * (bj.bbox[3] - bj.bbox[1])
                dropped.add(j if area_i >= area_j else i)

    return [b for idx, b in enumerate(candidates) if idx not in dropped]


class LayoutDetector:
    """基于 onnxruntime + Pillow + numpy 的轻量 PP-DocLayoutV3 推理器"""

    def __init__(self, model_path: str | Path | None = None, conf_thresh: float = 0.35):
        resolved = ensure_model(model_path)
        sess_opt = ort.SessionOptions()
        sess_opt.log_severity_level = 4
        sess_opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            str(resolved),
            sess_options=sess_opt,
            providers=["CPUExecutionProvider"],
        )
        self.conf_thresh = conf_thresh
        meta = self.session.get_modelmeta().custom_metadata_map
        self.labels = meta.get("character", "").splitlines()
        self._output_names = [out.name for out in self.session.get_outputs()[:2]]

    @staticmethod
    def preprocess(img: Image.Image) -> tuple[dict[str, np.ndarray], tuple[int, int]]:
        rgb = img.convert("RGB")
        orig_w, orig_h = rgb.size
        resized = rgb.resize(INPUT_SIZE, Image.Resampling.BICUBIC)
        # PP-DocLayoutV3 训练与导出使用 BGR 顺序，数值归一化到 [0, 1]
        arr = np.asarray(resized, dtype=np.float32)[:, :, ::-1] * (1.0 / 255.0)
        image_tensor = np.ascontiguousarray(arr.transpose(2, 0, 1)[None, ...], dtype=np.float32)
        inputs = {
            "im_shape": np.array([[float(INPUT_SIZE[1]), float(INPUT_SIZE[0])]], dtype=np.float32),
            "image": image_tensor,
            "scale_factor": np.array([[INPUT_SIZE[1] / orig_h, INPUT_SIZE[0] / orig_w]], dtype=np.float32),
        }
        return inputs, (orig_w, orig_h)

    def postprocess(self, raw_boxes: np.ndarray, img_size: tuple[int, int]) -> list[LayoutBlock]:
        if raw_boxes.size == 0:
            return []

        boxes = raw_boxes.copy()
        boxes[:, 2:6] = np.round(boxes[:, 2:6])
        boxes = boxes[(boxes[:, 1] > self.conf_thresh) & (boxes[:, 0] > -1)]
        if boxes.size == 0:
            return []

        boxes = boxes[_layout_nms(boxes[:, :6], iou_same=0.6, iou_diff=0.98)]

        orig_w, orig_h = img_size
        if len(boxes) > 1 and boxes.shape[1] in (6, 7, 8):
            area_thres = 0.82 if orig_w > orig_h else 0.93
            image_idx = self.labels.index("image") if "image" in self.labels else None
            img_area = orig_w * orig_h
            kept = []
            for box in boxes:
                if image_idx is not None and int(box[0]) == image_idx:
                    cx1 = max(0.0, float(box[2]))
                    cy1 = max(0.0, float(box[3]))
                    cx2 = min(float(orig_w), float(box[4]))
                    cy2 = min(float(orig_h), float(box[5]))
                    if max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1) <= area_thres * img_area:
                        kept.append(box)
                else:
                    kept.append(box)
            if kept:
                boxes = np.array(kept)

        if boxes.shape[1] == 8:
            boxes = boxes[np.lexsort((-boxes[:, 7], boxes[:, 6])), :6]
        elif boxes.shape[1] == 7:
            boxes = boxes[np.argsort(boxes[:, 6]), :6]

        blocks: list[LayoutBlock] = []
        for box in boxes:
            cls_id = int(box[0])
            if not (0 <= cls_id < len(self.labels)):
                continue
            x1 = max(0, int(box[2]))
            y1 = max(0, int(box[3]))
            x2 = min(orig_w, int(box[4]))
            y2 = min(orig_h, int(box[5]))
            if x2 <= x1 or y2 <= y1:
                continue
            blocks.append(LayoutBlock(label=self.labels[cls_id], score=float(box[1]), bbox=(x1, y1, x2, y2)))

        return _filter_overlap_blocks(blocks)

    def detect(self, img: Image.Image) -> list[LayoutBlock]:
        inputs, img_size = self.preprocess(img)
        outputs = self.session.run(self._output_names, inputs)
        num_boxes = int(outputs[1][0]) if len(outputs) > 1 and np.asarray(outputs[1]).size > 0 else len(outputs[0])
        raw_boxes = np.asarray(outputs[0][:num_boxes])
        return self.postprocess(raw_boxes, img_size)


@lru_cache(maxsize=1)
def get_detector(model_path: str | None = None, conf_thresh: float = 0.35) -> LayoutDetector:
    """初始化并缓存全局唯一的 LayoutDetector 实例"""
    return LayoutDetector(model_path=model_path, conf_thresh=conf_thresh)
