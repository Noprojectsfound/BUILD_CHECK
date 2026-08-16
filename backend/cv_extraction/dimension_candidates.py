"""
Dimension candidate detection.

A number is NOT automatically a dimension. This module only flags text
that LOOKS like a measurement (a numeric value plausibly paired with a
length/area unit, or a feet-inches mark) and preserves it as an
unresolved `DimensionCandidate` — raw text, numeric value, unit hint,
bounding box, page, nearby geometry, orientation, confidence.

It NEVER decides what the number means (FRONT_SETBACK, PLOT_WIDTH,
BUILDING_WIDTH, ...). That semantic assignment is a spatial-reasoning /
Phase 3 concern.
"""

from __future__ import annotations

import re

from backend.cv_extraction.raw_types import DimensionCandidate, RawLine, RawTextItem

# Feet-inches marks: 12'-6", 12' 6", 12'6"
_FEET_INCHES_RE = re.compile(
    r"(?P<feet>\d+(?:\.\d+)?)\s*'\s*-?\s*(?P<inches>\d+(?:\.\d+)?)\s*\"?"
)

# Plain numeric value optionally followed by a unit token.
_NUMERIC_UNIT_RE = re.compile(
    r"(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>mm|cm|m|ft|feet|in|inch|inches|sq\.?\s?ft|sqft|"
    r"sq\.?\s?m|sqm|sq\.?\s?mt|'|\")?",
    re.IGNORECASE,
)

_UNIT_NORMALIZATION = {
    "mm": "mm",
    "cm": "cm",
    "m": "m",
    "ft": "ft",
    "feet": "ft",
    "in": "in",
    "inch": "in",
    "inches": "in",
    "'": "ft",
    '"': "in",
}


def _normalize_unit(raw_unit: str | None) -> str | None:
    if not raw_unit:
        return None
    key = raw_unit.strip().lower().replace(" ", "")
    if key in ("sqft", "sq.ft", "sq.ft."):
        return "sq_ft"
    if key in ("sqm", "sq.m", "sq.mt", "sq.m."):
        return "sq_m"
    return _UNIT_NORMALIZATION.get(key, key or None)


def _confidence_for(unit: str | None, is_feet_inches: bool, ocr_confidence: float | None) -> float:
    base = 0.55
    if is_feet_inches:
        base = 0.85
    elif unit is not None:
        base = 0.75
    if ocr_confidence is not None:
        # Blend text-plausibility confidence with OCR read confidence.
        base = (base + ocr_confidence) / 2.0
    return round(min(1.0, max(0.0, base)), 3)


def detect_dimension_candidates(
    text_items: list[RawTextItem],
    lines: list[RawLine] | None = None,
    proximity_pts: float = 24.0,
) -> list[DimensionCandidate]:
    """
    Scan raw text items for plausible numeric measurements.

    `lines` (dimension/geometry lines already extracted) is used only to
    populate `nearby_geometry_ids` for auditability — it does not gate
    whether something counts as a candidate, since not every dimension
    annotation sits next to an explicit dimension line.
    """
    lines = lines or []
    candidates: list[DimensionCandidate] = []

    for item in text_items:
        text = item.text.strip()
        if not text:
            continue

        fi_match = _FEET_INCHES_RE.search(text)
        if fi_match:
            feet = float(fi_match.group("feet"))
            inches = float(fi_match.group("inches"))
            if 0 <= inches < 12:
                numeric_value = feet + inches / 12.0
                candidates.append(
                    _build_candidate(
                        item=item,
                        numeric_value=numeric_value,
                        unit_hint="ft_in",
                        lines=lines,
                        proximity_pts=proximity_pts,
                        is_feet_inches=True,
                    )
                )
                continue

        num_match = _NUMERIC_UNIT_RE.search(text)
        if not num_match:
            continue
        try:
            value = float(num_match.group("value"))
        except ValueError:
            continue
        unit = _normalize_unit(num_match.group("unit"))
        candidates.append(
            _build_candidate(
                item=item,
                numeric_value=value,
                unit_hint=unit,
                lines=lines,
                proximity_pts=proximity_pts,
                is_feet_inches=False,
            )
        )

    return candidates


def _build_candidate(
    item: RawTextItem,
    numeric_value: float,
    unit_hint: str | None,
    lines: list[RawLine],
    proximity_pts: float,
    is_feet_inches: bool,
) -> DimensionCandidate:
    nearby_ids = _nearby_geometry_ids(item, lines, proximity_pts)
    confidence = _confidence_for(unit_hint, is_feet_inches, item.ocr_confidence)
    return DimensionCandidate(
        raw_text=item.text,
        numeric_value=numeric_value,
        unit_hint=unit_hint,
        bounding_box=item.bounding_box,
        page=item.page,
        source=item.source,
        nearby_geometry_ids=nearby_ids,
        orientation_degrees=item.orientation_degrees,
        confidence=confidence,
    )


def _nearby_geometry_ids(
    item: RawTextItem, lines: list[RawLine], proximity_pts: float
) -> list[int]:
    if not lines:
        return []
    center = item.bounding_box.center
    nearby: list[int] = []
    for idx, raw_line in enumerate(lines):
        if raw_line.page != item.page:
            continue
        if _point_near_line(center.x, center.y, raw_line, proximity_pts):
            nearby.append(idx)
    return nearby


def _point_near_line(px: float, py: float, raw_line: RawLine, tolerance: float) -> bool:
    line = raw_line.line
    ax, ay = line.start.x, line.start.y
    bx, by = line.end.x, line.end.y
    dx, dy = bx - ax, by - ay
    length_sq = dx * dx + dy * dy
    if length_sq == 0:
        dist = ((px - ax) ** 2 + (py - ay) ** 2) ** 0.5
        return dist <= tolerance
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / length_sq))
    proj_x, proj_y = ax + t * dx, ay + t * dy
    dist = ((px - proj_x) ** 2 + (py - proj_y) ** 2) ** 0.5
    return dist <= tolerance


__all__ = ["detect_dimension_candidates"]
