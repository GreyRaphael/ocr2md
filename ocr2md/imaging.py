import base64
from io import BytesIO
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import pymupdf

from .layout import PageGeometry


def load_image(path: Path) -> Image.Image:
    """加载本地图片并应用 EXIF 方向校正，透明通道以白底合成后输出 RGB"""
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        has_alpha = img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info)
        if has_alpha:
            rgba = img.convert("RGBA")
            white_bg = Image.new("RGB", rgba.size, (255, 255, 255))
            white_bg.paste(rgba, mask=rgba.getchannel("A"))
            return white_bg
        return img.convert("RGB")


def render_pdf_page(page: pymupdf.Page, dpi: int = 150, max_side: int = 2400) -> Image.Image:
    """按目标 DPI 与最大长边上限渲染单页 PDF，避免超大扫描页导致内存与推理膨胀"""
    long_edge = max(page.rect.width, page.rect.height)
    scale = dpi / 72.0
    if max_side > 0 and long_edge > 0:
        scale = min(scale, max_side / long_edge)
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def crop_box(img: Image.Image, bbox: tuple[int, int, int, int]) -> Image.Image | None:
    """按边界框限幅裁剪，若区域无效或退化则返回 None"""
    w, h = img.size
    x1 = max(0, min(w, int(bbox[0])))
    y1 = max(0, min(h, int(bbox[1])))
    x2 = max(0, min(w, int(bbox[2])))
    y2 = max(0, min(h, int(bbox[3])))
    if x2 <= x1 or y2 <= y1:
        return None
    return img.crop((x1, y1, x2, y2))


def _perspective_coeffs(
    dst_pts: list[tuple[float, float]],
    src_pts: tuple[tuple[float, float], ...],
) -> list[float]:
    """求解 PIL Image.Transform.PERSPECTIVE 所需的 8 个映射系数（dst -> src）"""
    matrix = []
    rhs = []
    for (x, y), (X, Y) in zip(dst_pts, src_pts):
        matrix.append([x, y, 1.0, 0.0, 0.0, 0.0, -X * x, -X * y])
        matrix.append([0.0, 0.0, 0.0, x, y, 1.0, -Y * x, -Y * y])
        rhs.extend([X, Y])
    coeffs = np.linalg.solve(np.array(matrix, dtype=np.float64), np.array(rhs, dtype=np.float64))
    return coeffs.tolist()


def _apply_quadrant_rotation(img: Image.Image, quadrant: int) -> Image.Image:
    """按预测象限做无损 90° 倍数反向旋转纠偏"""
    q = quadrant % 4
    if q == 1:
        return img.transpose(Image.Transpose.ROTATE_270)
    if q == 2:
        return img.transpose(Image.Transpose.ROTATE_180)
    if q == 3:
        return img.transpose(Image.Transpose.ROTATE_90)
    return img


def extract_region(
    img: Image.Image,
    bbox: tuple[int, int, int, int],
    quad: tuple[tuple[float, float], ...] | None = None,
    geometry: PageGeometry | None = None,
    rectify: bool = False,
) -> Image.Image | None:
    """按 bbox 裁剪区域；启用 rectify 时依据 PP-DocLayoutV4 几何参数执行无损旋转或透视纠偏"""
    mode = geometry.rectify_mode if (rectify and geometry is not None) else "none"

    if mode == "perspective" and quad is not None and len(quad) == 4:
        tl, tr, br, bl = quad
        w_out = max(1, int(round(max(math.hypot(tr[0] - tl[0], tr[1] - tl[1]), math.hypot(br[0] - bl[0], br[1] - bl[1])))))
        h_out = max(1, int(round(max(math.hypot(bl[0] - tl[0], bl[1] - tl[1]), math.hypot(br[0] - tr[0], br[1] - tr[1])))))
        max_dim = max(img.size) * 2
        if w_out <= max_dim and h_out <= max_dim:
            dst_pts = [(0.0, 0.0), (float(w_out), 0.0), (float(w_out), float(h_out)), (0.0, float(h_out))]
            try:
                coeffs = _perspective_coeffs(dst_pts, quad)
                warped = img.transform(
                    (w_out, h_out),
                    Image.Transform.PERSPECTIVE,
                    coeffs,
                    Image.Resampling.BICUBIC,
                    fillcolor=(255, 255, 255),
                )
                return _apply_quadrant_rotation(warped, geometry.quadrant)
            except np.linalg.LinAlgError:
                pass

    cropped = crop_box(img, bbox)
    if cropped is None:
        return None
    if mode == "rotate90" and geometry is not None:
        return _apply_quadrant_rotation(cropped, geometry.quadrant)
    return cropped


def encode_crop_jpeg_b64(
    img: Image.Image,
    bbox: tuple[int, int, int, int],
    max_crop_side: int = 1600,
    quality: int = 95,
    quad: tuple[tuple[float, float], ...] | None = None,
    geometry: PageGeometry | None = None,
    rectify: bool = False,
) -> str | None:
    """裁剪（及可选纠偏）后按最大边长等比限幅，编码为 JPEG Base64 Data URL"""
    cropped = extract_region(img, bbox, quad=quad, geometry=geometry, rectify=rectify)
    if cropped is None:
        return None
    if max_crop_side > 0 and max(cropped.size) > max_crop_side:
        cropped.thumbnail((max_crop_side, max_crop_side), Image.Resampling.LANCZOS)
    buf = BytesIO()
    rgb = cropped if cropped.mode == "RGB" else cropped.convert("RGB")
    rgb.save(buf, format="JPEG", quality=quality)
    encoded = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


def save_crop_png(
    img: Image.Image,
    bbox: tuple[int, int, int, int],
    save_path: Path,
    quad: tuple[tuple[float, float], ...] | None = None,
    geometry: PageGeometry | None = None,
    rectify: bool = False,
) -> bool:
    """裁剪（及可选纠偏）并保存为无损 PNG"""
    cropped = extract_region(img, bbox, quad=quad, geometry=geometry, rectify=rectify)
    if cropped is None:
        return False
    cropped.save(save_path, format="PNG")
    return True
