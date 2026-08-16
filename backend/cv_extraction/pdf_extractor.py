"""
PDFHybridExtractor — Phase 2 implementation of `GeometryExtractor`.

Pipeline (see ARCHITECTURE.md's "PLAN PDF -> ... -> RAW EXTRACTION" stage):

    1. PDF-native vector + text extraction        (pdf_native.py)
    2. OCR fallback for scanned/insufficient pages (ocr_fallback.py)
    3. OpenCV raster geometry evidence             (opencv_geometry.py)
    4. Coordinate bookkeeping                       (coordinates.py)
    5. Dimension-candidate detection                (dimension_candidates.py)
    6. First-pass Plot/Building/Road candidates     (candidate_geometry.py)

Steps 1-5 build a `RawExtractionBundle` (raw_types.py) — the fully
detailed, page-accurate intermediate representation. Step 6 plus a final
folding step turn that into the Phase 1 `ExtractionResult`, which is the
ONLY thing `extract()` (the contract method) returns.

`extract_with_debug()` additionally returns the `RawExtractionBundle`,
for tests and `debug_overlay.py` — never for anything downstream of
extraction.

No filename/page/value hard-coding anywhere in this module: every
decision is a function of what was actually detected on the page.
"""

from __future__ import annotations

from pathlib import Path

from backend.config import get_settings
from backend.cv_extraction import candidate_geometry, ocr_fallback, opencv_geometry, pdf_native
from backend.cv_extraction.coordinates import build_transform_record
from backend.cv_extraction.interfaces import GeometryExtractor
from backend.cv_extraction.raw_types import (
    CoordinateTransformRecord,
    DimensionCandidate,
    PageMetadata,
    RawExtractionBundle,
    RawLine,
    RawPolygon,
    RawRectangle,
    RawTextItem,
    SourceKind,
)
from backend.cv_extraction.dimension_candidates import detect_dimension_candidates
from backend.schemas.enums import DocumentType, SourceType
from backend.schemas.evidence import TextEvidence
from backend.schemas.extraction import ExtractionResult
from backend.schemas.geometry import Dimension, SpatialRelation, SpatialRelationType
from backend.tools.logging_config import get_logger

logger = get_logger(__name__)

EXTRACTOR_NAME = "backend.cv_extraction.pdf_extractor.PDFHybridExtractor"
EXTRACTOR_VERSION = "0.1.0"

_SOURCE_KIND_TO_SOURCE_TYPE = {
    SourceKind.PDF_TEXT: SourceType.TEXT,
    SourceKind.OCR: SourceType.OCR,
}


class PDFHybridExtractor(GeometryExtractor):
    """
    Hybrid PDF extractor: vector-native where possible, OCR fallback where
    necessary, OpenCV for raster geometry evidence throughout.

    A single instance handles vector PDFs, raster/scanned PDFs, and mixed
    documents (some pages vector, some scanned) transparently — the
    per-page decision is made internally, never by the caller.
    """

    def __init__(self, ocr_dpi: float | None = None, opencv_dpi: float | None = None) -> None:
        self.ocr_dpi = ocr_dpi or ocr_fallback.DEFAULT_OCR_DPI
        self.opencv_dpi = opencv_dpi or ocr_fallback.DEFAULT_OCR_DPI

    def supported_document_type(self) -> DocumentType:
        # Declared primary type for registry purposes; this extractor also
        # transparently handles RASTER_PDF / mixed documents internally.
        return DocumentType.VECTOR_PDF

    # -- Contract method -----------------------------------------------------

    def extract(self, document_path: Path, document_id: str) -> ExtractionResult:
        result, _bundle = self.extract_with_debug(document_path, document_id)
        return result

    # -- Debug/testing entry point (not part of the Phase 1 contract) -------

    def extract_with_debug(
        self, document_path: Path, document_id: str
    ) -> tuple[ExtractionResult, RawExtractionBundle]:
        bundle = self._extract_raw(document_path, document_id)
        result = self._fold(document_id, bundle)
        return result, bundle

    # -- Raw extraction --------------------------------------------------

    def _extract_raw(self, document_path: Path, document_id: str) -> RawExtractionBundle:
        settings = get_settings()
        doc = pdf_native.open_document(document_path)
        warnings: list[str] = []

        page_metadata: list[PageMetadata] = []
        text_items: list[RawTextItem] = []
        ocr_items: list[RawTextItem] = []
        lines: list[RawLine] = []
        rectangles: list[RawRectangle] = []
        polygons: list[RawPolygon] = []
        transforms: list[CoordinateTransformRecord] = []

        try:
            for page_number in range(doc.page_count):
                page = doc.load_page(page_number)
                meta = pdf_native.extract_page_metadata(page, page_number)

                page_text_items = pdf_native.extract_text_items(page, page_number)
                page_lines, page_rects, page_polys = pdf_native.extract_vector_geometry(
                    page, page_number
                )
                has_native_text = pdf_native.has_sufficient_native_text(page_text_items)

                meta = meta.model_copy(
                    update={
                        "has_native_text": has_native_text,
                        "vector_object_count": len(page_lines) + len(page_rects) + len(page_polys),
                    }
                )

                page_ocr_items: list[RawTextItem] = []
                is_scanned = ocr_fallback.needs_ocr(
                    has_native_text, sum(len(t.text.strip()) for t in page_text_items)
                )

                # OpenCV pass always runs (evidence source), OCR only as fallback.
                raster_image = None
                try:
                    raster_image = ocr_fallback.rasterize_page(page, dpi=self.opencv_dpi)
                except Exception as exc:  # pragma: no cover - environment issue
                    warnings.append(f"page {page_number}: rasterization failed: {exc}")

                if is_scanned and raster_image is not None:
                    try:
                        page_ocr_items = ocr_fallback.ocr_page(
                            raster_image, page_number, dpi=self.opencv_dpi
                        )
                    except Exception as exc:  # pragma: no cover
                        warnings.append(f"page {page_number}: OCR failed: {exc}")
                    if not page_ocr_items:
                        warnings.append(
                            f"page {page_number}: no native text and OCR produced no results"
                        )

                cv_lines: list[RawLine] = []
                cv_polys: list[RawPolygon] = []
                cv_rects: list[RawRectangle] = []
                if raster_image is not None:
                    try:
                        evidence = opencv_geometry.geometry_evidence_for_page(
                            raster_image, page_number, dpi=self.opencv_dpi
                        )
                        cv_lines = evidence["lines"]
                        cv_polys = evidence["polygons"]
                        cv_rects = evidence["rectangles"]
                    except Exception as exc:  # pragma: no cover - environment issue
                        warnings.append(f"page {page_number}: OpenCV evidence extraction failed: {exc}")

                meta = meta.model_copy(update={"is_scanned": is_scanned})
                page_metadata.append(meta)

                text_items.extend(page_text_items)
                text_items.extend(page_ocr_items)
                ocr_items.extend(page_ocr_items)
                lines.extend(page_lines)
                lines.extend(cv_lines)
                rectangles.extend(page_rects)
                rectangles.extend(cv_rects)
                polygons.extend(page_polys)
                polygons.extend(cv_polys)

                transforms.append(
                    build_transform_record(
                        page=page_number,
                        dpi=self.opencv_dpi,
                        rotation_degrees=meta.rotation_degrees,
                        page_width_pts=meta.width_pts,
                        page_height_pts=meta.height_pts,
                        provisional_points_per_metre=settings.default_points_per_metre,
                    )
                )

                if not has_native_text and not page_ocr_items:
                    warnings.append(
                        f"page {page_number}: extraction incomplete — no vector text and no usable OCR text"
                    )
        finally:
            doc.close()

        dimension_candidates: list[DimensionCandidate] = detect_dimension_candidates(
            text_items, lines
        )

        geometry_evidence_combined: list = [*lines, *rectangles, *polygons]

        bundle = RawExtractionBundle(
            document_id=document_id,
            pages=page_metadata,
            text_evidence=text_items,
            geometry_evidence=geometry_evidence_combined,
            lines=lines,
            rectangles=rectangles,
            polygons=polygons,
            dimensions_candidates=dimension_candidates,
            ocr_evidence=ocr_items,
            page_metadata=page_metadata,
            coordinate_transform=transforms,
            warnings=warnings,
        )
        return bundle

    # -- Folding raw -> Phase 1 contract ---------------------------------

    def _fold(self, document_id: str, bundle: RawExtractionBundle) -> ExtractionResult:
        document_type = self._infer_document_type(bundle)

        text_evidence = [
            TextEvidence(
                source_type=_SOURCE_KIND_TO_SOURCE_TYPE.get(item.source, SourceType.TEXT),
                raw_text=item.text,
                page=item.page,
                bounding_box=item.bounding_box,
                ocr_confidence=item.ocr_confidence,
            )
            for item in bundle.text_evidence
        ]

        dimensions = [
            Dimension(
                label=cand.raw_text,
                magnitude=cand.numeric_value,
                unit=cand.unit_hint or "unknown",
                geometry=(
                    bundle.lines[cand.nearby_geometry_ids[0]].line
                    if cand.nearby_geometry_ids
                    else None
                ),
            )
            for cand in bundle.dimensions_candidates
        ]

        page_areas = {p.page_number: p.width_pts * p.height_pts for p in bundle.page_metadata}
        transforms_by_page = {t.page: t for t in bundle.coordinate_transform}

        plot_candidates, building_candidates = candidate_geometry.build_plot_and_building_candidates(
            document_id, bundle.polygons, page_areas, transforms_by_page
        )
        road_candidates = candidate_geometry.build_road_candidates(
            document_id, bundle.polygons, bundle.rectangles, bundle.text_evidence, transforms_by_page
        )

        spatial_relations = self._infer_spatial_relations(plot_candidates, building_candidates)

        return ExtractionResult(
            document_id=document_id,
            document_type=document_type,
            page_count=len(bundle.page_metadata) or 1,
            plot_candidates=plot_candidates,
            building_candidates=building_candidates,
            road_candidates=road_candidates,
            dimensions=dimensions,
            text_evidence=text_evidence,
            spatial_relations=spatial_relations,
            warnings=bundle.warnings,
            extractor_name=EXTRACTOR_NAME,
            extractor_version=EXTRACTOR_VERSION,
        )

    @staticmethod
    def _infer_document_type(bundle: RawExtractionBundle) -> DocumentType:
        if not bundle.page_metadata:
            return DocumentType.RASTER_PDF
        any_native = any(p.has_native_text for p in bundle.page_metadata)
        return DocumentType.VECTOR_PDF if any_native else DocumentType.RASTER_PDF

    @staticmethod
    def _infer_spatial_relations(plot_candidates, building_candidates) -> list[SpatialRelation]:
        relations: list[SpatialRelation] = []
        for plot in plot_candidates:
            if plot.geometry is None or plot.geometry.bounding_box is None:
                continue
            plot_page = plot.geometry.source_page
            for building in building_candidates:
                if building.geometry is None or building.geometry.bounding_box is None:
                    continue
                if building.geometry.source_page != plot_page:
                    continue
                if plot.geometry.bounding_box.intersects(building.geometry.bounding_box):
                    relations.append(
                        SpatialRelation(
                            subject_id=plot.id,
                            object_id=building.id,
                            relation=SpatialRelationType.CONTAINS,
                            notes="plot candidate bounding box contains/overlaps building candidate",
                        )
                    )
        return relations


__all__ = ["PDFHybridExtractor", "EXTRACTOR_NAME", "EXTRACTOR_VERSION"]
