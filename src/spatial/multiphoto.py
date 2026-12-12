"""Pure multi-photograph comparability, cross-photo discrepancy, and analytical selection logic (Phase S6).

Zero database, LLM, or SAM 3 dependencies. Never averages multiple observations
or auto-adjudicates consistency/contradiction verdicts.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Sequence

from src.spatial.exceptions import CalibrationValidationError
from src.spatial.measurements import UNMODELLED_ERROR_LIMITATIONS, MetricPositionInput
from src.spatial.uncertainty import (
    CalibratedPointSpec,
    DistanceUncertaintyResult,
    UncertaintyConfig,
    simulate_distance_uncertainty,
)

CROSS_PHOTO_POSSIBLE_EXPLANATIONS: tuple[str, ...] = (
    "camera_lens_distortion",
    "calibration_error",
    "inconsistent_contact_point_selection",
    "actual_scene_change_between_photographs",
    "incorrect_evidence_association",
)

CROSS_PHOTO_NON_ADJUDICATION_NOTICE: str = (
    "Measured cross-photo spatial discrepancy only; does not independently establish "
    "evidence movement, tampering, contradiction, or which observation is correct."
)

EXPORT_RESOLUTION_STATUSES: tuple[str, ...] = (
    "unmapped",
    "single_eligible",
    "selected",
    "ambiguous_multiple_observations",
    "selection_stale",
)


@dataclass(frozen=True)
class ComparabilityResult:
    """Result of the S6.2 7-row comparability check between two planar positions."""

    comparable: bool
    reasons: tuple[str, ...]
    same_photo: bool
    same_calibration: bool
    same_plane: bool
    same_plane_revision: bool

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["reasons"] = list(self.reasons)
        return data


@dataclass(frozen=True)
class CrossPhotoDiscrepancy:
    """Uncertainty-aware planar discrepancy between two observations of the same evidence."""

    evidence_id: str
    plane_id: str
    plane_revision_id: str
    observation_a: dict[str, Any]
    observation_b: dict[str, Any]
    discrepancy_m: float
    dx_m: float
    dy_m: float
    unit: str
    uncertainty: DistanceUncertaintyResult | None
    possible_explanations: tuple[str, ...]
    non_adjudication_notice: str
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "plane_id": self.plane_id,
            "plane_revision_id": self.plane_revision_id,
            "observation_a": dict(self.observation_a),
            "observation_b": dict(self.observation_b),
            "discrepancy_m": self.discrepancy_m,
            "dx_m": self.dx_m,
            "dy_m": self.dy_m,
            "unit": self.unit,
            "uncertainty": self.uncertainty.to_dict() if self.uncertainty is not None else None,
            "possible_explanations": list(self.possible_explanations),
            "non_adjudication_notice": self.non_adjudication_notice,
            "limitations": list(self.limitations),
        }


@dataclass(frozen=True)
class AnalyticalSelectionResolution:
    """Explicit analytical export resolution for an evidence item on a plane (S6.5)."""

    evidence_id: str
    plane_id: str
    status: str
    selected_position_revision_id: str | None
    eligible_position_revision_ids: tuple[str, ...]
    disclosure: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["eligible_position_revision_ids"] = list(self.eligible_position_revision_ids)
        return data


def _is_valid_current_on_plane(pos: MetricPositionInput) -> bool:
    return (
        pos.is_confirmed
        and pos.is_current
        and not pos.is_off_plane
        and pos.in_supported_region
    )


def evaluate_position_comparability(
    pos_a: MetricPositionInput,
    pos_b: MetricPositionInput,
) -> ComparabilityResult:
    """Enforce the S6.2 comparability matrix across two planar position snapshots."""
    reasons: list[str] = []

    if (
        pos_a.calibration_state != "metric_calibrated"
        or pos_b.calibration_state != "metric_calibrated"
        or pos_a.plane_point.unit != "meters"
        or pos_b.plane_point.unit != "meters"
    ):
        reasons.append("non_metric_calibration")

    if not (_is_valid_current_on_plane(pos_a) and _is_valid_current_on_plane(pos_b)):
        reasons.append("stale_or_unconfirmed_position")

    same_plane = pos_a.plane_id == pos_b.plane_id
    if not same_plane:
        reasons.append("different_planes")

    same_plane_revision = same_plane and (pos_a.plane_revision_id == pos_b.plane_revision_id)
    if same_plane and not same_plane_revision:
        reasons.append("incompatible_plane_revisions")

    return ComparabilityResult(
        comparable=(len(reasons) == 0),
        reasons=tuple(reasons),
        same_photo=(pos_a.photo_id == pos_b.photo_id),
        same_calibration=(pos_a.calibration_id == pos_b.calibration_id),
        same_plane=same_plane,
        same_plane_revision=same_plane_revision,
    )


def _obs_summary(pos: MetricPositionInput) -> dict[str, Any]:
    return {
        "position_id": pos.position_id,
        "position_revision_id": pos.position_revision_id,
        "photo_id": pos.photo_id,
        "calibration_id": pos.calibration_id,
        "calibration_revision_id": pos.calibration_revision_id,
        "plane_xy_m": [pos.plane_point.x, pos.plane_point.y],
    }


def compute_cross_photo_discrepancy(
    pos_a: MetricPositionInput,
    pos_b: MetricPositionInput,
    *,
    spec_a: CalibratedPointSpec | None = None,
    spec_b: CalibratedPointSpec | None = None,
    uncertainty_config: UncertaintyConfig | None = None,
) -> CrossPhotoDiscrepancy:
    """Compute cross-photo discrepancy for the same evidence item on a shared calibrated plane."""
    if pos_a.evidence_id != pos_b.evidence_id:
        raise CalibrationValidationError(
            f"Cross-photo discrepancy requires the same evidence_id, got {pos_a.evidence_id!r} vs {pos_b.evidence_id!r}."
        )
    if pos_a.photo_id == pos_b.photo_id:
        raise CalibrationValidationError(
            f"Cross-photo discrepancy requires two distinct photos, got {pos_a.photo_id!r} for both."
        )

    comp = evaluate_position_comparability(pos_a, pos_b)
    if not comp.comparable:
        raise CalibrationValidationError(
            f"Observations {pos_a.position_revision_id} and {pos_b.position_revision_id} are not comparable: "
            f"{list(comp.reasons)}"
        )

    dx = float(pos_b.plane_point.x - pos_a.plane_point.x)
    dy = float(pos_b.plane_point.y - pos_a.plane_point.y)
    discrepancy_m = float(math.hypot(dx, dy))

    uncertainty: DistanceUncertaintyResult | None = None
    if spec_a is not None and spec_b is not None:
        uncertainty = simulate_distance_uncertainty(spec_a, spec_b, uncertainty_config)

    return CrossPhotoDiscrepancy(
        evidence_id=pos_a.evidence_id,
        plane_id=pos_a.plane_id,
        plane_revision_id=pos_a.plane_revision_id,
        observation_a=_obs_summary(pos_a),
        observation_b=_obs_summary(pos_b),
        discrepancy_m=discrepancy_m,
        dx_m=dx,
        dy_m=dy,
        unit="meters",
        uncertainty=uncertainty,
        possible_explanations=CROSS_PHOTO_POSSIBLE_EXPLANATIONS,
        non_adjudication_notice=CROSS_PHOTO_NON_ADJUDICATION_NOTICE,
        limitations=UNMODELLED_ERROR_LIMITATIONS,
    )


def resolve_analytical_selection(
    evidence_id: str,
    plane_id: str,
    *,
    eligible_revision_ids: Sequence[str],
    explicit_selection_revision_id: str | None,
    explicit_selection_is_current: bool,
    explicit_selection_plane_id: str | None,
) -> AnalyticalSelectionResolution:
    """Resolve analytical export status without auto-selecting or averaging observations (S6.5)."""
    eligible = tuple(dict.fromkeys(str(r) for r in eligible_revision_ids))

    if explicit_selection_revision_id is not None:
        if (
            explicit_selection_plane_id == plane_id
            and explicit_selection_is_current
            and explicit_selection_revision_id in eligible
        ):
            return AnalyticalSelectionResolution(
                evidence_id=evidence_id,
                plane_id=plane_id,
                status="selected",
                selected_position_revision_id=explicit_selection_revision_id,
                eligible_position_revision_ids=eligible,
                disclosure=(
                    f"Explicitly selected analytical observation {explicit_selection_revision_id} "
                    f"on plane {plane_id}."
                ),
            )
        return AnalyticalSelectionResolution(
            evidence_id=evidence_id,
            plane_id=plane_id,
            status="selection_stale",
            selected_position_revision_id=None,
            eligible_position_revision_ids=eligible,
            disclosure=(
                f"Explicit analytical selection {explicit_selection_revision_id} is stale, "
                f"unconfirmed, or belongs to a different plane; investigator re-selection is required."
            ),
        )

    if len(eligible) == 0:
        return AnalyticalSelectionResolution(
            evidence_id=evidence_id,
            plane_id=plane_id,
            status="unmapped",
            selected_position_revision_id=None,
            eligible_position_revision_ids=(),
            disclosure=f"No current confirmed on-plane observations exist for {evidence_id} on {plane_id}.",
        )

    if len(eligible) == 1:
        return AnalyticalSelectionResolution(
            evidence_id=evidence_id,
            plane_id=plane_id,
            status="single_eligible",
            selected_position_revision_id=None,
            eligible_position_revision_ids=eligible,
            disclosure=(
                f"Single current eligible observation {eligible[0]} on {plane_id} "
                f"(no explicit selection record required)."
            ),
        )

    return AnalyticalSelectionResolution(
        evidence_id=evidence_id,
        plane_id=plane_id,
        status="ambiguous_multiple_observations",
        selected_position_revision_id=None,
        eligible_position_revision_ids=eligible,
        disclosure=(
            f"Multiple ({len(eligible)}) current eligible observations exist on {plane_id}: "
            f"{list(eligible)}. Investigator must explicitly select one canonical observation; "
            "observations are never averaged or auto-selected."
        ),
    )
