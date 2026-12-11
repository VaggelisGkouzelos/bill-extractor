"""Synthetic degradations that imitate real-world phone photos and scans of a bill."""

from __future__ import annotations

import io
from typing import Callable

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

BACKGROUND = (92, 84, 74)  # table surface behind a photographed page


def _perspective_coeffs(src: list[tuple[float, float]], dst: list[tuple[float, float]]) -> list[float]:
    """Coefficients for PIL's PERSPECTIVE transform mapping output points dst -> input points src."""
    rows = []
    for (x, y), (u, v) in zip(dst, src):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    a = np.array(rows, dtype=float)
    b = np.array(src, dtype=float).reshape(8)
    return np.linalg.solve(a, b).tolist()


def tilt(img: Image.Image, degrees: float = 7) -> Image.Image:
    return img.rotate(degrees, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=BACKGROUND)


def sideways(img: Image.Image) -> Image.Image:
    return img.rotate(90, expand=True)


def perspective(img: Image.Image, strength: float = 0.08) -> Image.Image:
    """Page photographed at an angle: the top edge is narrower than the bottom."""
    w, h = img.size
    pad = int(w * strength)
    canvas = Image.new("RGB", (w + 2 * pad, h + 2 * pad), BACKGROUND)
    canvas.paste(img, (pad, pad))
    cw, ch = canvas.size
    page = [(pad, pad), (pad + w, pad), (pad + w, pad + h), (pad, pad + h)]
    shrink = int(w * strength)
    target = [(pad + shrink, pad + shrink // 2), (pad + w - shrink, pad),
              (pad + w, pad + h), (pad, pad + h - shrink // 3)]
    coeffs = _perspective_coeffs(page, target)
    return canvas.transform((cw, ch), Image.Transform.PERSPECTIVE, coeffs,
                            Image.Resampling.BICUBIC, fillcolor=BACKGROUND)


def blur(img: Image.Image, radius: float = 2.0) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(radius))


def dark(img: Image.Image) -> Image.Image:
    img = ImageEnhance.Brightness(img).enhance(0.45)
    return ImageEnhance.Contrast(img).enhance(0.6)


def shadow(img: Image.Image) -> Image.Image:
    """Uneven lighting: a diagonal shadow across the page."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    grad = (xx / w + yy / h) / 2
    factor = 0.35 + 0.65 * grad
    return Image.fromarray(np.clip(arr * factor[..., None], 0, 255).astype(np.uint8))


def noise(img: Image.Image, sigma: float = 18.0, seed: int = 0) -> Image.Image:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    rng = np.random.default_rng(seed)
    arr = arr + rng.normal(0, sigma, arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def low_res(img: Image.Image, long_edge: int = 650) -> Image.Image:
    scale = long_edge / max(img.size)
    small = img.resize((round(img.width * scale), round(img.height * scale)), Image.Resampling.BILINEAR)
    return small.resize(img.size, Image.Resampling.BILINEAR)


def jpeg(img: Image.Image, quality: int = 12) -> Image.Image:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def phone_photo(img: Image.Image) -> Image.Image:
    """Realistic combination: angle, slight blur, uneven light, compression."""
    return jpeg(shadow(blur(perspective(tilt(img, 3), 0.06), 1.2)), 55)


VARIANTS: dict[str, Callable[[Image.Image], Image.Image]] = {
    "clean": lambda img: img,
    "tilt_7deg": tilt,
    "sideways_90": sideways,
    "perspective": perspective,
    "blur_light": lambda img: blur(img, 2.0),
    "blur_heavy": lambda img: blur(img, 5.0),
    "dark": dark,
    "shadow": shadow,
    "noise": noise,
    "low_res_650px": low_res,
    "jpeg_q12": jpeg,
    "phone_photo": phone_photo,
}


def to_jpeg_bytes(img: Image.Image, quality: int = 92, exif_orientation: int | None = None) -> bytes:
    buf = io.BytesIO()
    kwargs = {}
    if exif_orientation is not None:
        exif = Image.Exif()
        exif[0x0112] = exif_orientation
        kwargs["exif"] = exif
    img.convert("RGB").save(buf, format="JPEG", quality=quality, **kwargs)
    return buf.getvalue()


def exif_rotated_jpeg(img: Image.Image) -> bytes:
    """How phones store a portrait photo: pixels rotated, plus an EXIF tag saying how to show it.

    Orientation 6 means "rotate 90° clockwise to display", so the stored pixels are
    rotated 90° counter-clockwise.
    """
    return to_jpeg_bytes(img.rotate(90, expand=True), exif_orientation=6)
