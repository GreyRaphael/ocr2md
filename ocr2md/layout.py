from dataclasses import dataclass
from functools import lru_cache
import hashlib
import os
from pathlib import Path

import httpx2
import numpy as np
import onnxruntime as ort
from PIL import Image


MODEL_URL = "https://www.modelscope.cn/models/PaddlePaddle/PP-DocLayoutV4_onnx/resolve/master/inference.onnx"
MODEL_SHA256 = "88729081d05408c7435a0c8766dc62f03d655767cca220bae00742e7a0cdf49a"
DEFAULT_MODEL_PATH = Path.home() / ".cache" / "ocr2md" / "pp_doc_layoutv4.onnx"
INPUT_SIZE = (800, 800)

# PP-DocLayoutV4 官方 25 类版面标签（inference.yml）
LABELS: tuple[str, ...] = (
    "abstract",
    "algorithm",
    "aside_text",
    "chart",
    "content",
    "display_formula",
    "doc_title",
    "figure_title",
    "footer",
    "footer_image",
    "footnote",
    "formula_number",
    "header",
    "header_image",
    "image",
    "inline_formula",
    "number",
    "paragraph_title",
    "reference",
    "reference_content",
    "seal",
    "table",
    "text",
    "vertical_text",
    "vision_footnote",
)


@dataclass(frozen=True, slots=True)
class PageGeometry:
    """PP-DocLayoutV4 预测的页面级几何形变参数"""

    roll: float = 0.0
    confidence: float = 0.0
    shear: float = 0.0
    keystone_x: float = 0.0
    keystone_y: float = 0.0

    @property
    def quadrant(self) -> int:
        """90 度象限方向：0=正立, 1=+90°CCW, 2=180°, 3=-90°CCW"""
        return int(round(self.roll / 90.0)) % 4

    @property
    def residual_roll(self) -> float:
        """相对最近 90° 象限的残余偏转角（±45° 内）"""
        return self.roll - round(self.roll / 90.0) * 90.0

    @property
    def rectify_mode(self) -> str:
        """按照 PP-DocLayoutV4 官方 4 分支策略决定页面纠偏模式"""
        if self.confidence < 0.9:
            return "none"
        if (
            abs(self.residual_roll) >= 2.0
            or abs(self.shear) >= 2.0
            or abs(self.keystone_x) >= 0.035
            or abs(self.keystone_y) >= 0.035
        ):
            return "perspective"
        if self.quadrant != 0:
            return "rotate90"
        return "none"


@dataclass(frozen=True, slots=True)
class LayoutBlock:
    """版面检测输出的单个区域块（含轴对齐外接框与四点多边形角点）"""

    label: str
    score: float
    bbox: tuple[int, int, int, int]
    quad: tuple[tuple[float, float], ...] | None = None


@dataclass(frozen=True, slots=True)
class LayoutResult:
    """版面检测与页面几何估计结果"""

    blocks: list[LayoutBlock]
    geometry: PageGeometry


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_model(model_path: str | Path | None = None) -> Path:
    """确保 PP-DocLayoutV4 ONNX 模型存在且校验通过，缺失时自动流式下载并验证 SHA256"""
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
        with httpx2.Client(follow_redirects=True, timeout=180.0, trust_env=False) as client:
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


def _layout_nms(
    cls_ids: np.ndarray,
    scores: np.ndarray,
    aabbs: np.ndarray,
    iou_same: float = 0.6,
    iou_diff: float = 0.98,
) -> list[int]:
    order = np.argsort(scores)[::-1]
    keep: list[int] = []
    while order.size > 0:
        curr = int(order[0])
        keep.append(curr)
        if order.size == 1:
            break
        curr_cls = cls_ids[curr]
        curr_box = aabbs[curr]
        remaining: list[int] = []
        for idx in order[1:]:
            i = int(idx)
            thresh = iou_same if cls_ids[i] == curr_cls else iou_diff
            if _box_iou_inclusive(curr_box, aabbs[i]) < thresh:
                remaining.append(i)
        order = np.array(remaining, dtype=order.dtype)
    return keep


def d2ro_sort(rel_logits: np.ndarray, suc_logits: np.ndarray) -> list[int]:
    """D²RO 双关系阅读顺序解码：先构造无环后继链，再用全局反对称优先矩阵排序"""
    n = rel_logits.shape[0]
    if n <= 1:
        return list(range(n))

    # 1. 从局部直接后继关系抽取无环 1 对 1 链
    edges = [
        (float(suc_logits[i, j]), i, j)
        for i in range(n)
        for j in range(n)
        if i != j and suc_logits[i, j] > 0.0
    ]
    edges.sort(reverse=True)
    nxt: dict[int, int] = {}
    prv: dict[int, int] = {}
    for _, i, j in edges:
        if i in nxt or j in prv:
            continue
        cur = j
        while cur in nxt:
            cur = nxt[cur]
        if cur == i:
            continue
        nxt[i] = j
        prv[j] = i

    chains: list[list[int]] = []
    for i in range(n):
        if i not in prv:
            chain = [i]
            cur = i
            while cur in nxt:
                cur = nxt[cur]
                chain.append(cur)
            chains.append(chain)

    # 2. 使用全局反对称优先矩阵 rel_logits 对多条链进行拓扑投票排序
    if len(chains) > 1:
        m = len(chains)
        votes = np.zeros(m, dtype=np.float64)
        for a in range(m):
            for b in range(a + 1, m):
                mean_rel = float(np.mean(rel_logits[np.ix_(chains[a], chains[b])]))
                if mean_rel >= 0.0:
                    votes[a] += 1.0 + 1e-4 * mean_rel
                else:
                    votes[b] += 1.0 - 1e-4 * mean_rel
        chain_order = np.argsort(-votes, kind="stable")
        chains = [chains[int(idx)] for idx in chain_order]

    return [node for chain in chains for node in chain]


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
    """基于 onnxruntime + Pillow + numpy 的轻量 PP-DocLayoutV4 推理器"""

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
        meta_labels = meta.get("character", "").splitlines()
        self.labels = tuple(meta_labels) if meta_labels else LABELS

    @staticmethod
    def preprocess(img: Image.Image) -> tuple[dict[str, np.ndarray], tuple[int, int]]:
        rgb = img.convert("RGB")
        orig_w, orig_h = rgb.size
        resized = rgb.resize(INPUT_SIZE, Image.Resampling.BICUBIC)
        # 保持与 PaddleX DETR 预处理一致的 BGR 通道顺序，归一化到 [0, 1]
        arr = np.asarray(resized, dtype=np.float32)[:, :, ::-1] * (1.0 / 255.0)
        image_tensor = np.ascontiguousarray(arr.transpose(2, 0, 1)[None, ...], dtype=np.float32)
        inputs = {
            "im_shape": np.array([[float(INPUT_SIZE[1]), float(INPUT_SIZE[0])]], dtype=np.float32),
            "image": image_tensor,
            "scale_factor": np.array([[INPUT_SIZE[1] / orig_h, INPUT_SIZE[0] / orig_w]], dtype=np.float32),
        }
        return inputs, (orig_w, orig_h)

    @staticmethod
    def _parse_geometry(warp_params: np.ndarray | None) -> PageGeometry:
        if warp_params is None or warp_params.size < 5:
            return PageGeometry()
        vals = warp_params.reshape(-1)
        return PageGeometry(
            roll=float(vals[0]),
            confidence=float(vals[1]),
            shear=float(vals[2]),
            keystone_x=float(vals[3]),
            keystone_y=float(vals[4]),
        )

    def postprocess(
        self,
        raw_boxes: np.ndarray,
        img_size: tuple[int, int],
        query_indices: np.ndarray | None = None,
        rel_logits: np.ndarray | None = None,
        suc_logits: np.ndarray | None = None,
        warp_params: np.ndarray | None = None,
    ) -> LayoutResult:
        geometry = self._parse_geometry(warp_params)
        if raw_boxes.size == 0:
            return LayoutResult(blocks=[], geometry=geometry)

        keep_mask = (raw_boxes[:, 1] > self.conf_thresh) & (raw_boxes[:, 0] > -1)
        if not np.any(keep_mask):
            return LayoutResult(blocks=[], geometry=geometry)

        boxes = raw_boxes[keep_mask]
        qidx = query_indices[keep_mask] if query_indices is not None else np.arange(len(boxes), dtype=np.int64)

        quads = boxes[:, 2:10].reshape(-1, 4, 2)
        aabbs = np.column_stack([
            np.round(quads[:, :, 0].min(axis=1)),
            np.round(quads[:, :, 1].min(axis=1)),
            np.round(quads[:, :, 0].max(axis=1)),
            np.round(quads[:, :, 1].max(axis=1)),
        ])

        # 先做 Layout NMS 去除同槽位重复类别，再执行 D²RO 排序
        nms_keep = _layout_nms(boxes[:, 0], boxes[:, 1], aabbs, iou_same=0.6, iou_diff=0.98)
        boxes = boxes[nms_keep]
        qidx = qidx[nms_keep]
        quads = quads[nms_keep]
        aabbs = aabbs[nms_keep]

        orig_w, orig_h = img_size
        if len(boxes) > 1:
            area_thres = 0.82 if orig_w > orig_h else 0.93
            image_idx = self.labels.index("image") if "image" in self.labels else None
            img_area = orig_w * orig_h
            keep_large: list[int] = []
            for idx, (box, aabb) in enumerate(zip(boxes, aabbs)):
                if image_idx is not None and int(box[0]) == image_idx:
                    cx1 = max(0.0, float(aabb[0]))
                    cy1 = max(0.0, float(aabb[1]))
                    cx2 = min(float(orig_w), float(aabb[2]))
                    cy2 = min(float(orig_h), float(aabb[3]))
                    if max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1) <= area_thres * img_area:
                        keep_large.append(idx)
                else:
                    keep_large.append(idx)
            if keep_large:
                boxes = boxes[keep_large]
                qidx = qidx[keep_large]
                quads = quads[keep_large]
                aabbs = aabbs[keep_large]

        if len(boxes) > 1 and rel_logits is not None and suc_logits is not None:
            order = d2ro_sort(rel_logits[np.ix_(qidx, qidx)], suc_logits[np.ix_(qidx, qidx)])
            boxes = boxes[order]
            quads = quads[order]
            aabbs = aabbs[order]

        blocks: list[LayoutBlock] = []
        for box, quad_pts, aabb in zip(boxes, quads, aabbs):
            cls_id = int(box[0])
            if not (0 <= cls_id < len(self.labels)):
                continue
            x1 = max(0, int(aabb[0]))
            y1 = max(0, int(aabb[1]))
            x2 = min(orig_w, int(aabb[2]))
            y2 = min(orig_h, int(aabb[3]))
            if x2 <= x1 or y2 <= y1:
                continue
            quad_tuple = tuple((float(pt[0]), float(pt[1])) for pt in quad_pts)
            blocks.append(
                LayoutBlock(
                    label=self.labels[cls_id],
                    score=float(box[1]),
                    bbox=(x1, y1, x2, y2),
                    quad=quad_tuple,
                )
            )

        return LayoutResult(blocks=_filter_overlap_blocks(blocks), geometry=geometry)

    def detect(self, img: Image.Image) -> LayoutResult:
        inputs, img_size = self.preprocess(img)
        outputs = self.session.run(None, inputs)
        num_boxes = int(outputs[1][0]) if len(outputs) > 1 and np.asarray(outputs[1]).size > 0 else len(outputs[0])
        raw_boxes = np.asarray(outputs[0][:num_boxes])
        query_indices = np.asarray(outputs[2][0, :num_boxes]) if len(outputs) > 2 else None
        rel_logits = np.asarray(outputs[3][0]) if len(outputs) > 3 else None
        suc_logits = np.asarray(outputs[4][0]) if len(outputs) > 4 else None
        warp_params = np.asarray(outputs[5]) if len(outputs) > 5 else None
        return self.postprocess(
            raw_boxes,
            img_size,
            query_indices=query_indices,
            rel_logits=rel_logits,
            suc_logits=suc_logits,
            warp_params=warp_params,
        )


@lru_cache(maxsize=1)
def get_detector(model_path: str | None = None, conf_thresh: float = 0.35) -> LayoutDetector:
    """初始化并缓存全局唯一的 LayoutDetector 实例"""
    return LayoutDetector(model_path=model_path, conf_thresh=conf_thresh)
