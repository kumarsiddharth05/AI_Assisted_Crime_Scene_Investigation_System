"""Typed immutable report data models for Module 6 (Forensic PDF Report Generation)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ReportCaseInfo:
    case_id: str
    title: str
    status: str
    description: str | None
    created_by: str
    created_at: str
    updated_at: str
    location: str | None = None
    case_type: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReportMetadata:
    template_version: str
    generated_at: str
    generated_by: str
    page_size: str
    notice_banner: str
    include_historical_analyses: bool
    include_unreviewed_detections_appendix: bool
    detail_card_threshold: int = 8
    max_figure_width_px: int = 1200
    report_id: str | None = None
    revision_number: int | None = None
    report_revision_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReportNoteItem:
    ref: str
    note_id: str
    title: str | None
    note_type: str
    author: str
    revision_number: int
    revision_count: int
    content: str
    created_at: str
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReportContextRecordItem:
    ref: str
    record_id: str
    category: str
    content: str
    attribution: str | None
    source_type: str
    source_ref: str
    revision_number: int
    uncertainty_note: str | None
    linked_refs: tuple[str, ...]
    created_by: str
    created_at: str
    source_excerpt: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["linked_refs"] = list(self.linked_refs)
        return data


@dataclass(frozen=True)
class ReportExcludedCounts:
    pending_extraction_candidates: int
    rejected_extraction_candidates: int
    stale_extraction_candidates: int
    superseded_or_withdrawn_context_records: int
    unreviewed_detections: int
    dismissed_detections: int
    stale_or_unconfirmed_spatial_positions: int
    stale_spatial_measurements: int
    historical_analysis_runs_excluded: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReportPhotoItem:
    ref: str
    photo_id: str
    filename: str
    room: str | None
    width: int
    height: int
    exif_orientation: int
    sha256: str
    integrity_ok: bool
    original_relpath: str
    preview_relpath: str | None
    captured_at: str | None
    display_width: int = 0
    display_height: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReportDetectionSummary:
    photo_id: str
    total_candidates: int
    confirmed_count: int
    unreviewed_count: int
    dismissed_count: int
    latest_run_id: str | None
    latest_backend: str | None
    latest_preview_relpath: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReportUnreviewedDetectionItem:
    det_ref: str
    photo_id: str
    label: str
    confidence: float
    disposition: str
    dismissal_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReportEvidenceItem:
    ref: str
    evidence_id: str
    label: str
    description: str | None
    origin: str
    confirmation_status: str
    source_detection_ref: str | None
    photo_refs: tuple[str, ...]
    confirmed_by: str
    confirmed_at: str
    bbox_xyxy: tuple[float, float, float, float] | None = None
    detection_confidence: float | None = None
    model_label: str | None = None
    map_ref: str | None = None
    spatial_position_ref: str | None = None
    spatial_coordinates: tuple[float, float] | None = None
    spatial_unit: str | None = None
    spatial_plane_name: str | None = None
    spatial_calibration_state: str | None = None
    spatial_selected_for_export: bool = False

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["photo_refs"] = list(self.photo_refs)
        if self.bbox_xyxy is not None:
            data["bbox_xyxy"] = list(self.bbox_xyxy)
        if self.spatial_coordinates is not None:
            data["spatial_coordinates"] = list(self.spatial_coordinates)
        return data


@dataclass(frozen=True)
class ReportTimelineEventItem:
    ref: str
    event_id: str
    description: str
    original_expression: str | None
    normalized_time: str | None
    time_precision: str
    sort_key: str | None
    is_approximate: bool
    is_interval: bool
    is_unresolved: bool
    source_ref: str
    attribution: str | None
    evidence_refs: tuple[str, ...]
    status: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["evidence_refs"] = list(self.evidence_refs)
        return data


@dataclass(frozen=True)
class ReportTimelineSection:
    ordered_events: tuple[ReportTimelineEventItem, ...]
    unresolved_events: tuple[ReportTimelineEventItem, ...]
    overlapping_pairs: tuple[tuple[str, str], ...]
    stale_count: int
    superseded_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "ordered_events": [e.to_dict() for e in self.ordered_events],
            "unresolved_events": [e.to_dict() for e in self.unresolved_events],
            "overlapping_pairs": [list(p) for p in self.overlapping_pairs],
            "stale_count": self.stale_count,
            "superseded_count": self.superseded_count,
        }


@dataclass(frozen=True)
class ReportSpatialPlaneItem:
    plane_id: str
    current_revision_id: str | None
    name: str
    surface_type: str
    room: str | None
    calibration_state: str
    width_m: float | None
    length_m: float | None
    aspect_ratio: float | None
    unit: str
    status: str
    origin_description: str | None = None
    axes_description: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReportCheckpointItem:
    checkpoint_id: str
    label: str
    residual_error: float
    unit: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReportSpatialCalibrationItem:
    calibration_id: str
    calibration_revision_id: str
    plane_id: str
    plane_revision_id: str
    photo_id: str
    method: str
    calibration_state: str
    quality_state: str
    checkpoint_count: int
    checkpoint_rmse: float | None
    normalized_condition_number: float | None
    denominator_ratio: float | None
    rectified_asset_relpath: str | None
    rectified_asset_sha256: str | None
    is_current: bool
    stale_reasons: tuple[str, ...]
    checkpoints: tuple[ReportCheckpointItem, ...] = ()
    checkpoint_mean_err: float | None = None
    checkpoint_max_err: float | None = None
    rectified_asset_ok: bool | None = None
    checkpoint_evaluation_established: bool = False
    fitting_rmse: float | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["stale_reasons"] = list(self.stale_reasons)
        data["checkpoints"] = [c.to_dict() for c in self.checkpoints]
        return data


@dataclass(frozen=True)
class ReportSpatialPositionItem:
    position_id: str
    position_revision_id: str
    evidence_id: str
    photo_id: str
    plane_revision_id: str
    calibration_revision_id: str
    plane_x: float
    plane_y: float
    unit: str
    positioning_method: str
    selected_for_export: bool
    confirmed_by: str | None
    confirmed_at: str | None
    raw_evidence_id: str | None = None
    raw_photo_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReportSpatialMeasurementItem:
    measurement_id: str
    measurement_type: str
    plane_revision_id: str
    source_position_revisions: tuple[str, ...]
    nominal_value: float
    unit: str
    axis_direction_label: str | None
    mc_lower_p2_5: float | None
    mc_upper_p97_5: float | None
    mc_reliability_state: str | None
    mc_error_model: dict[str, Any]
    limitations: tuple[str, ...]
    mc_valid_samples: int | None = None
    mc_total_samples: int | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["source_position_revisions"] = list(self.source_position_revisions)
        data["limitations"] = list(self.limitations)
        return data


@dataclass(frozen=True)
class ReportAnalysisFindingItem:
    finding_id: str
    category: str
    title: str
    description: str
    confidence: str
    severity: str
    refs: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["refs"] = list(self.refs)
        return data


@dataclass(frozen=True)
class ReportAnalysisRunItem:
    analysis_id: str
    provider: str | None
    model: str | None
    requested_category: str
    status: str
    result_state: str
    is_current_state: bool
    context_sha256: str
    created_at: str
    tier_a_flags: tuple[dict[str, Any], ...]
    findings: tuple[ReportAnalysisFindingItem, ...]
    is_historical: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "analysis_id": self.analysis_id,
            "provider": self.provider,
            "model": self.model,
            "requested_category": self.requested_category,
            "status": self.status,
            "result_state": self.result_state,
            "is_current_state": self.is_current_state,
            "is_historical": self.is_historical,
            "context_sha256": self.context_sha256,
            "created_at": self.created_at,
            "tier_a_flags": list(self.tier_a_flags),
            "findings": [f.to_dict() for f in self.findings],
        }


@dataclass(frozen=True)
class ReportAssetFailureItem:
    asset_type: str
    asset_id: str
    relpath: str
    error: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReportUnresolvedItem:
    source: str
    ref: str
    description: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReportDisclosures:
    ai_assistance_notice: str
    authority_separation_notice: str
    spatial_calibration_disclosures: tuple[str, ...]
    spatial_uncertainty_disclosures: tuple[str, ...]
    physical_validation_status: str
    missing_or_incomplete_sections: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ai_assistance_notice": self.ai_assistance_notice,
            "authority_separation_notice": self.authority_separation_notice,
            "spatial_calibration_disclosures": list(self.spatial_calibration_disclosures),
            "spatial_uncertainty_disclosures": list(self.spatial_uncertainty_disclosures),
            "physical_validation_status": self.physical_validation_status,
            "missing_or_incomplete_sections": list(self.missing_or_incomplete_sections),
        }


@dataclass(frozen=True)
class InvestigationReportData:
    """Complete immutable, schema-isolated data bundle for PDF rendering."""

    case_info: ReportCaseInfo
    metadata: ReportMetadata
    notes: tuple[ReportNoteItem, ...]
    confirmed_context: tuple[ReportContextRecordItem, ...]
    excluded_counts: ReportExcludedCounts
    photographs: tuple[ReportPhotoItem, ...]
    detection_summaries: tuple[ReportDetectionSummary, ...]
    confirmed_evidence: tuple[ReportEvidenceItem, ...]
    timeline: ReportTimelineSection
    spatial_planes: tuple[ReportSpatialPlaneItem, ...]
    spatial_calibrations: tuple[ReportSpatialCalibrationItem, ...]
    spatial_positions: tuple[ReportSpatialPositionItem, ...]
    spatial_measurements: tuple[ReportSpatialMeasurementItem, ...]
    analysis_runs: tuple[ReportAnalysisRunItem, ...]
    disclosures: ReportDisclosures
    source_fingerprint_sha256: str
    unreviewed_detections: tuple[ReportUnreviewedDetectionItem, ...] = ()
    asset_failures: tuple[ReportAssetFailureItem, ...] = ()
    unresolved_items: tuple[ReportUnresolvedItem, ...] = ()
    source_ref_manifest: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_info": self.case_info.to_dict(),
            "metadata": self.metadata.to_dict(),
            "notes": [n.to_dict() for n in self.notes],
            "confirmed_context": [c.to_dict() for c in self.confirmed_context],
            "excluded_counts": self.excluded_counts.to_dict(),
            "photographs": [p.to_dict() for p in self.photographs],
            "detection_summaries": [d.to_dict() for d in self.detection_summaries],
            "confirmed_evidence": [e.to_dict() for e in self.confirmed_evidence],
            "unreviewed_detections": [u.to_dict() for u in self.unreviewed_detections],
            "timeline": self.timeline.to_dict(),
            "spatial_planes": [pl.to_dict() for pl in self.spatial_planes],
            "spatial_calibrations": [cal.to_dict() for cal in self.spatial_calibrations],
            "spatial_positions": [pos.to_dict() for pos in self.spatial_positions],
            "spatial_measurements": [m.to_dict() for m in self.spatial_measurements],
            "analysis_runs": [a.to_dict() for a in self.analysis_runs],
            "disclosures": self.disclosures.to_dict(),
            "asset_failures": [f.to_dict() for f in self.asset_failures],
            "unresolved_items": [u.to_dict() for u in self.unresolved_items],
            "source_ref_manifest": list(self.source_ref_manifest),
            "source_fingerprint_sha256": self.source_fingerprint_sha256,
        }


@dataclass(frozen=True)
class RenderedPdfResult:
    """In-memory PDF rendering output with SHA-256 and timing telemetry."""

    pdf_bytes: bytes
    sha256: str
    page_count: int
    size_bytes: int
    render_ms: float
    source_fingerprint_sha256: str
    embedded_image_count: int = 0


@dataclass(frozen=True)
class ReportRevisionRecord:
    """Persisted immutable report revision stored in SQLite report_revisions."""

    case_id: str
    report_revision_id: str
    report_id: str
    revision_number: int
    template_version: str
    config: dict[str, Any]
    source_fingerprint_sha256: str
    snapshot: dict[str, Any]
    page_count: int
    pdf_relpath: str
    pdf_sha256: str
    pdf_size_bytes: int
    render_ms: float
    status: str
    error_message: str | None
    created_by: str
    created_at: str
    is_current_state: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReportRecord:
    """Top-level report family record with current revision pointer and revision history."""

    case_id: str
    report_id: str
    title: str
    current_revision_id: str | None
    created_by: str
    created_at: str
    updated_at: str
    revisions: tuple[ReportRevisionRecord, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "report_id": self.report_id,
            "title": self.title,
            "current_revision_id": self.current_revision_id,
            "created_by": self.created_by,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "revisions": [r.to_dict() for r in self.revisions],
        }


@dataclass(frozen=True)
class GeneratedReportResult:
    """Combined result returned by ReportGenerationService.generate_report."""

    report: ReportRecord
    revision: ReportRevisionRecord
    pdf_bytes: bytes
    embedded_image_count: int
