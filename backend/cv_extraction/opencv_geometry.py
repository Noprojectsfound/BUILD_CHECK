"""
OpenCV raster/geometry evidence.

OpenCV is an EVIDENCE SOURCE, never the final semantic decision maker.
It supplements vector extraction (which can be sparse or entirely
absent on a scanned plan) with line/contour/connected-component
detection on the rasterized page, for wall evidence and geometry
verification.

Everything here returns raw pixel-space detections already converted to
PAGE_POINTS via `coordinates.py` — callers never see raw pixel
coordinates.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from backend.cv_extraction.coordinates import pixel_bbox_to_page_bbox, pixel_to_page_point
from backend.cv_extraction.raw_types import RawLine, RawPolygon, RawRectangle, SourceKind
from backend.schemas.geometry import Line, Point, Polygon
from backend.tools.logging_config import get_logger

if TYPE_CHECKING:  # pragma: no cover
    import numpy as np

logger = get_logger(__name__)


def _import_cv2():
    try:
        import cv2  # type: ignore
        import numpy as np  # noqa: F401
    except ImportError as exc:  # pragma: no cover - environment issue, not logic
        raise RuntimeError(
            "opencv-python and numpy are required for OpenCV evidence extraction. "
            "Install with `pip install opencv-python-headless numpy`."
        ) from exc
    return cv2


def pil_to_gray_array(image) -> "np.ndarray":
    import numpy as np

    arr = np.array(image.convert("L"))
    return arr


def detect_lines(
    image,
    page_number: int,
    dpi: float,
    canny_low: int = 50,
    canny_high: int = 150,
    hough_threshold: int = 80,
    min_line_length: int = 40,
    max_line_gap: int = 8,
) -> list[RawLine]:
    """Canny edge detection + probabilistic Hough transform for straight lines."""
    cv2 = _import_cv2()
    import numpy as np

    gray = pil_to_gray_array(image)
    edges = cv2.Canny(gray, canny_low, canny_high)
    raw_lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=hough_threshold,
        minLineLength=min_line_length,
        maxLineGap=max_line_gap,
    )
    results: list[RawLine] = []
    if raw_lines is None:
        return results
    for seg in raw_lines:
        x1, y1, x2, y2 = np.ravel(seg)
        start = pixel_to_page_point(float(x1), float(y1), dpi)
        end = pixel_to_page_point(float(x2), float(y2), dpi)
        results.append(
            RawLine(
                line=Line(start=start, end=end),
                page=page_number,
                source=SourceKind.OPENCV_RASTER,
            )
        )
    return results


def detect_contours(
    image,
    page_number: int,
    dpi: float,
    min_area_px: float = 400.0,
    approx_epsilon_ratio: float = 0.01,
) -> tuple[list[RawPolygon], list[RawRectangle]]:
    """
    Connected-component / contour detection for wall evidence and raster
    geometry verification. Near-rectangular contours are also reported
    as RawRectangle for convenience.
    """
    cv2 = _import_cv2()

    gray = pil_to_gray_array(image)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    polygons: list[RawPolygon] = []
    rectangles: list[RawRectangle] = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area_px:
            continue
        perimeter = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, approx_epsilon_ratio * perimeter, True)
        if len(approx) < 3:
            continue
        pts_px = [(float(p[0][0]), float(p[0][1])) for p in approx]
        points = [pixel_to_page_point(x, y, dpi) for x, y in pts_px]
        try:
            polygon = Polygon(points=points)
        except Exception:  # pragma: no cover - degenerate polygon
            continue
        polygons.append(
            RawPolygon(
                polygon=polygon,
                page=page_number,
                source=SourceKind.OPENCV_RASTER,
                is_closed=True,
                area_pts2=polygon.area,
            )
        )
        if len(approx) == 4:
            x, y, w, h = cv2.boundingRect(cnt)
            rectangles.append(
                RawRectangle(
                    bounding_box=pixel_bbox_to_page_bbox(x, y, x + w, y + h, dpi),
                    page=page_number,
                    source=SourceKind.OPENCV_RASTER,
                )
            )

    return polygons, rectangles


def geometry_evidence_for_page(image, page_number: int, dpi: float) -> dict:
    """Convenience wrapper returning every OpenCV evidence type for a page."""
    lines = detect_lines(image, page_number, dpi)
    polygons, rectangles = detect_contours(image, page_number, dpi)
    return {"lines": lines, "polygons": polygons, "rectangles": rectangles}


__all__ = [
    "pil_to_gray_array",
    "detect_lines",
    "detect_contours",
    "geometry_evidence_for_page",
]
