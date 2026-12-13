import base64
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps
import pymupdf


def load_image(path: Path) -> Image.Image:
    """加载本地图片并应用 EXIF 方向校正，透明通道以白底合成后输出 RGB"""
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        has_alpha = img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info)
        if has_alpha:
            rgba = img.convert("RGBA")
            white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            return Image.alpha_composite(white_bg, rgba).convert("RGB")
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


def encode_crop_jpeg_b64(
    img: Image.Image,
    bbox: tuple[int, int, int, int],
    max_crop_side: int = 1600,
    quality: int = 95,
) -> str | None:
    """裁剪区域并按最大边长等比限幅后，编码为 JPEG Base64 Data URL"""
    cropped = crop_box(img, bbox)
    if cropped is None:
        return None
    if max_crop_side > 0 and max(cropped.size) > max_crop_side:
        cropped = cropped.copy()
        cropped.thumbnail((max_crop_side, max_crop_side), Image.Resampling.LANCZOS)
    buf = BytesIO()
    cropped.convert("RGB").save(buf, format="JPEG", quality=quality)
    encoded = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


def save_crop_png(img: Image.Image, bbox: tuple[int, int, int, int], save_path: Path) -> bool:
    """裁剪区域并保存为无损 PNG"""
    cropped = crop_box(img, bbox)
    if cropped is None:
        return False
    cropped.save(save_path, format="PNG")
    return True
