"""Convert uploaded PDF/JPG/PNG files into size-bounded JPEG page images."""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from pathlib import Path

import pymupdf
from PIL import Image, ImageOps

SUPPORTED_EXTENSIONS = {".pdf", ".jpg", ".jpeg", ".png"}
MAX_FILE_BYTES = 20 * 1024 * 1024
PDF_RENDER_DPI = 200


class UnsupportedFileError(ValueError):
    pass


def _image_tokens(w: int, h: int) -> int:
    # Anthropic vision cost: one token per 28x28 px patch.
    return -(-w // 28) * -(-h // 28)


@dataclass
class PreparedImage:
    jpeg_bytes: bytes
    width: int
    height: int

    @property
    def base64(self) -> str:
        return base64.standard_b64encode(self.jpeg_bytes).decode("ascii")

    @property
    def estimated_tokens(self) -> int:
        return _image_tokens(self.width, self.height)


def _fit_image(img: Image.Image, max_edge: int, token_budget: int) -> Image.Image:
    """Downscale so the long edge is <= max_edge and the token count <= token_budget."""
    w, h = img.size
    scale = min(1.0, max_edge / max(w, h))
    scale = min(scale, (token_budget * 28 * 28 / (w * h)) ** 0.5)
    while _image_tokens(round(w * scale), round(h * scale)) > token_budget:
        scale *= 0.99
    if scale >= 1:
        return img
    return img.resize((round(w * scale), round(h * scale)), Image.Resampling.LANCZOS)


def _to_prepared(img: Image.Image, max_edge: int, token_budget: int) -> PreparedImage:
    img = ImageOps.exif_transpose(img)  # phone photos store rotation in EXIF
    img = img.convert("RGB")
    img = _fit_image(img, max_edge, token_budget)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return PreparedImage(jpeg_bytes=buf.getvalue(), width=img.width, height=img.height)


def _pdf_to_images(data: bytes, max_pages: int, max_edge: int, token_budget: int) -> list[PreparedImage]:
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise UnsupportedFileError(f"Δεν ήταν δυνατό να ανοίξει το PDF: {exc}") from exc
    if doc.needs_pass:
        raise UnsupportedFileError("Το PDF προστατεύεται με κωδικό.")
    if doc.page_count == 0:
        raise UnsupportedFileError("Το PDF δεν έχει σελίδες.")

    images = []
    for page in doc.pages(0, min(max_pages, doc.page_count)):
        pix = page.get_pixmap(dpi=PDF_RENDER_DPI)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        images.append(_to_prepared(img, max_edge, token_budget))
    doc.close()
    return images


def prepare_file(
    data: bytes,
    filename: str,
    max_pages: int = 2,
    max_edge: int = 1568,
    token_budget: int = 1568,
) -> list[PreparedImage]:
    if len(data) > MAX_FILE_BYTES:
        raise UnsupportedFileError("Το αρχείο ξεπερνά τα 20 MB.")

    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileError(f"Μη υποστηριζόμενος τύπος αρχείου: {ext or '(χωρίς κατάληξη)'}")

    # Detect the type from content, not the extension.
    if data[:5] == b"%PDF-":
        return _pdf_to_images(data, max_pages, max_edge, token_budget)

    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception as exc:
        raise UnsupportedFileError(f"Το αρχείο δεν είναι έγκυρη εικόνα: {exc}") from exc
    return [_to_prepared(img, max_edge, token_budget)]


def prepare_path(
    path: str | Path, max_pages: int = 2, max_edge: int = 1568, token_budget: int = 1568
) -> list[PreparedImage]:
    path = Path(path)
    return prepare_file(path.read_bytes(), path.name, max_pages, max_edge, token_budget)
