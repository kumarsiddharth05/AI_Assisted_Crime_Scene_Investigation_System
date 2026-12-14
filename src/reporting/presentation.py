"""Centralized human-readable presentation mapping for Module 6 forensic PDF reports.

Translates internal database enums, case-qualified composite identifiers, and
developer terminology into clear, investigator-facing language while preserving
full canonical references for provenance sections.
"""

from __future__ import annotations


def strip_case_prefix(identifier: str, case_id: str) -> str:
    """Strip a matching ``<case_id>::`` prefix while enforcing strict case isolation."""
    if "::" in identifier:
        prefix, short = identifier.split("::", 1)
        if prefix != case_id:
            raise ValueError(
                f"Cross-case identifier mismatch: expected case '{case_id}', got '{identifier}'"
            )
        return short
    return identifier


def normalize_evidence_id(identifier: str, case_id: str) -> str:
    """Normalize an evidence identifier (e.g. ``CASE-1::E1`` or ``evidence.E1``) to ``E1``."""
    short = strip_case_prefix(identifier, case_id)
    if short.startswith("evidence."):
        return short[len("evidence."):]
    return short


def normalize_photo_id(identifier: str, case_id: str) -> str:
    """Normalize a photo identifier (e.g. ``CASE-1::P1`` or ``photos.P1``) to ``P1``."""
    short = strip_case_prefix(identifier, case_id)
    if short.startswith("photos."):
        return short[len("photos."):]
    return short


def short_ref(identifier: str, case_id: str | None = None) -> str:
    """Return a concise investigator-facing reference (e.g. ``E1``, ``P1``, ``T1``, ``N1``)."""
    val = strip_case_prefix(identifier, case_id) if case_id is not None else identifier
    for prefix in ("evidence.", "photos.", "timeline.", "notes.", "context.", "map."):
        if val.startswith(prefix):
            return val[len(prefix):]
    return val


_CASE_STATUS_MAP: dict[str, str] = {
    "open": "Open Investigation",
    "closed": "Closed",
    "archived": "Archived",
}

_NOTE_TYPE_MAP: dict[str, str] = {
    "witness_statement": "Witness Statement",
    "observation": "Investigator Observation",
    "general": "General Note",
    "forensic_note": "Forensic Note",
    "interview": "Interview Record",
}

_CONTEXT_CATEGORY_MAP: dict[str, str] = {
    "witness_statement": "Witness Statements",
    "uncertainty": "Uncertainties & Open Questions",
    "observation": "Scene Observations",
    "hypothesis": "Working Hypotheses",
    "timeline_clue": "Timeline Clues",
    "evidence_link": "Evidence Links",
    "clarification_requirement": "Clarification Requirements",
    "background": "Case Background",
}

_CONTEXT_ORIGIN_MAP: dict[str, str] = {
    "manual": "Investigator-Recorded",
    "llm_accepted": "AI-Extracted (Investigator Accepted)",
    "llm_corrected": "AI-Extracted (Investigator Corrected)",
    "extracted_accepted": "AI-Extracted (Investigator Accepted)",
    "extracted_corrected": "AI-Extracted (Investigator Corrected)",
    "llm_extracted": "AI-Extracted",
}

_EVIDENCE_ORIGIN_MAP: dict[str, str] = {
    "detection_promoted": "Investigator-Confirmed Machine Detection (SAM 3)",
    "manual": "Investigator-Recorded Manual Evidence",
}

_CAL_METHOD_MAP: dict[str, str] = {
    "four_point": "4-Point Planar Homography",
    "multipoint": "Multi-Point Planar Homography",
}

_CAL_STATE_MAP: dict[str, str] = {
    "metric_calibrated": "Metric Calibrated",
    "rectified_unscaled": "Rectified (Unscaled)",
}

_CAL_QUALITY_MAP: dict[str, str] = {
    "checkpoint_verified": "Checkpoint-Verified",
    "unverified": "Unverified (No Independent Checkpoints)",
    "warning": "Calibration Warning",
    "failed": "Calibration Failed",
}

_POS_METHOD_MAP: dict[str, str] = {
    "manual": "Manual Point Placement",
    "mask_centroid": "SAM 3 Mask Centroid",
    "contact_point": "SAM 3 Contact Point",
}

_MC_RELIABILITY_MAP: dict[str, str] = {
    "valid": "Valid Simulation",
    "warning": "Simulation Warning",
    "unavailable": "Unavailable",
}

_MC_DISTRIBUTION_MAP: dict[str, str] = {
    "gaussian": "Gaussian",
    "normal": "Gaussian",
    "uniform": "Uniform",
}

_TIME_PRECISION_MAP: dict[str, str] = {
    "second": "Exact to Second",
    "minute": "Exact to Minute",
    "hour": "Exact to Hour",
    "day": "Exact to Day",
    "interval": "Time Interval",
    "approximate": "Approximate",
    "relative": "Relative",
    "unknown": "Unknown",
}

_RESULT_STATE_MAP: dict[str, str] = {
    "findings_returned": "Advisory Findings Returned",
    "no_findings": "No Contradictions Flagged",
    "partial_failure": "Partial Failure",
    "failed": "Failed",
}

_EXIF_ORIENTATION_MAP: dict[int, str] = {
    1: "Normal (EXIF 1)",
    2: "Flipped Horizontal (EXIF 2)",
    3: "Rotated 180° (EXIF 3)",
    4: "Flipped Vertical (EXIF 4)",
    5: "Transposed (EXIF 5)",
    6: "Rotated 90° CW (EXIF 6)",
    7: "Transverse (EXIF 7)",
    8: "Rotated 90° CCW (EXIF 8)",
}


def format_case_status(status: str) -> str:
    return _CASE_STATUS_MAP.get(status, status.replace("_", " ").title())


def format_note_type(note_type: str) -> str:
    return _NOTE_TYPE_MAP.get(note_type, note_type.replace("_", " ").title())


def format_context_category(category: str) -> str:
    return _CONTEXT_CATEGORY_MAP.get(category, category.replace("_", " ").title())


def format_context_origin(origin: str) -> str:
    return _CONTEXT_ORIGIN_MAP.get(origin, origin.replace("_", " ").title())


def format_evidence_origin(origin: str) -> str:
    return _EVIDENCE_ORIGIN_MAP.get(origin, origin.replace("_", " ").title())


def format_calibration_method(method: str) -> str:
    return _CAL_METHOD_MAP.get(method, method.replace("_", " ").title())


def format_calibration_state(state: str) -> str:
    return _CAL_STATE_MAP.get(state, state.replace("_", " ").title())


def format_calibration_quality(quality_state: str) -> str:
    return _CAL_QUALITY_MAP.get(quality_state, quality_state.replace("_", " ").title())


def format_positioning_method(method: str) -> str:
    return _POS_METHOD_MAP.get(method, method.replace("_", " ").title())


def format_mc_reliability(state: str | None) -> str:
    if not state:
        return "Not Run"
    return _MC_RELIABILITY_MAP.get(state, state.replace("_", " ").title())


def format_mc_distribution(dist: str | None) -> str:
    if not dist:
        return "Unspecified"
    return _MC_DISTRIBUTION_MAP.get(dist.lower(), dist.title())


def format_time_precision(precision: str) -> str:
    return _TIME_PRECISION_MAP.get(precision, precision.replace("_", " ").title())


def format_analysis_result_state(result_state: str) -> str:
    return _RESULT_STATE_MAP.get(result_state, result_state.replace("_", " ").title())


def format_analysis_provider(provider: str, model: str) -> tuple[str, bool]:
    """Return ``(human_label, is_synthetic_test_output)``."""
    is_mock = provider.lower() in ("mock_offline", "stub", "mock") or "mock" in model.lower()
    if is_mock:
        return f"Synthetic Test Client ({model})", True
    return f"{provider} ({model})", False


def format_exif_orientation(orientation: int) -> str:
    return _EXIF_ORIENTATION_MAP.get(int(orientation), f"Orientation {orientation}")


def format_metric_value(value: float, unit: str = "meters", decimals: int = 3) -> str:
    suffix = "m" if unit == "meters" else unit
    return f"{value:.{decimals}f} {suffix}"


def format_residual_metric(value: float | None, unit: str = "meters") -> str:
    if value is None:
        return "Not recorded"
    suffix = "m" if unit == "meters" else unit
    if abs(value) < 1e-4:
        return f"{value:.2e} {suffix} (< 0.001 {suffix})"
    return f"{value:.4f} {suffix}"
