"""
OCR fallback extraction.

OCR is used ONLY when PDF-native text is missing/insufficient (scanned
page) or when raster interpretation is otherwise required. It is never
the first choice — see `pdf_native.has_sufficient_native_text`.

Backed by Tesseract via `pytesseract`. Swapping in PaddleOCR later only
requires a new function with the same return shape
(`list[RawTextItem]`), since nothing outside this module should know
which OCR engine ran.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from backend.cv_extraction.coordinates import pixel_bbox_to_page_bbox
from backend.cv_extraction.raw_types import RawTextItem, SourceKind
from backend.tools.logging_config import get_logger

if TYPE_CHECKING:  # pragma: no cover
    from PIL import Image

logger = get_logger(__name__)

DEFAULT_OCR_DPI = 300.0


def _import_ocr_stack():
    try:
        import pytesseract
        from PIL import Image  # noqa: F401
    except ImportError as exc:  # pragma: no cover - environment issue, not logic
        raise RuntimeError(
            "pytesseract and Pillow are required for OCR fallback. Install with "
            "`pip install pytesseract pillow` and ensure the tesseract binary is on PATH."
        ) from exc
    return pytesseract


def rasterize_page(page, dpi: float = DEFAULT_OCR_DPI) -> "Image.Image":
    """Rasterize a PyMuPDF page to a PIL Image at the given DPI."""
    from PIL import Image

    zoom = dpi / 72.0
    matrix = _matrix(zoom)
    pix = page.get_pixmap(matrix=matrix, alpha=False)
    mode = "RGB" if pix.n < 4 else "RGBA"
    img = Image.frombytes(mode, (pix.width, pix.height), pix.samples)
    return img.convert("RGB")


def _matrix(zoom: float):
    import fitz  # type: ignore

    return fitz.Matrix(zoom, zoom)


def ocr_page(
    image: "Image.Image",
    page_number: int,
    dpi: float = DEFAULT_OCR_DPI,
    min_confidence: float = 0.0,
) -> list[RawTextItem]:
    """
    Run OCR on a rasterized page image and return word-level text items
    with bounding boxes converted back to PAGE_POINTS space.
    """
    pytesseract = _import_ocr_stack()
    try:
        data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
    except Exception as exc:
        logger.warning("OCR failed for page", extra={"page": page_number, "error": str(exc)})
        return []

    items: list[RawTextItem] = []
    n = len(data.get("text", []))
    for i in range(n):
        text = data["text"][i]
        if not text or not text.strip():
            continue
        try:
            conf = float(data["conf"][i])
        except (ValueError, TypeError):
            conf = -1.0
        confidence = max(0.0, min(1.0, conf / 100.0)) if conf >= 0 else 0.0
        if confidence < min_confidence:
            continue
        x, y, w, h = (
            data["left"][i],
            data["top"][i],
            data["width"][i],
            data["height"][i],
        )
        bbox = pixel_bbox_to_page_bbox(x, y, x + w, y + h, dpi)
        items.append(
            RawTextItem(
                text=text,
                bounding_box=bbox,
                page=page_number,
                source=SourceKind.OCR,
                ocr_confidence=confidence,
            )
        )
    return items


def needs_ocr(has_native_text: bool, native_text_char_count: int, force: bool = False) -> bool:
    """
    Decide whether a page needs the OCR fallback.

    Used when: PDF is scanned, vector text is missing, extraction is
    incomplete, or the caller explicitly requests raster interpretation.
    """
    if force:
        return True
    return (not has_native_text) or native_text_char_count < 3


__all__ = [
    "DEFAULT_OCR_DPI",
    "rasterize_page",
    "ocr_page",
    "needs_ocr",
]
