"""Pure deterministic planar measurement engine for Module 3 Phase S5.

Zero database, LLM, SAM 3, or SciPy dependencies. All distances and displacements
are computed in calibrated planar coordinates ("meters") with explicit unmodelled
error limitations and plane-axis-relative directions (never geographic N/S/E/W).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from src.spatial.coordinates import PlanePoint
from src.spatial.exceptions import CalibrationValidationError

UNMODELLED_ERROR_LIMITATIONS: tuple[str, ...] = (
    "Incorrect physical reference dimensions entered by the investigator.",
    "Unmodelled radial or tangential lens distortion across the field of view.",
    "Uneven, sloped, or non-planar physical surfaces.",
    "Off-plane evidence or objects elevated above or recessed below the reference plane.",
    "Incorrect physical corner correspondence or misidentified reference landmarks.",
    "Occluded or estimated object-to-plane contact points.",
    "Investigator point-selection bias during calibration or evidence marking.",
    "Systematic shared calibration errors affecting all points projected through the same homography.",
)

MEASUREMENT_TYPES: tuple[str, ...] = (
    "absolute_coordinates",
    "horizontal_displacement",
    "vertical_displacement",
    "planar_distance",
    "relative_direction",
    "reference_point_distance",
    "cross_photo_discrepancy",
)


@dataclass(frozen=True)
class MetricPositionInput:
    """Validated input snapshot of a persisted or draft planar position."""

    position_id: str
    position_revision_id: str
    evidence_id: str
    photo_id: str
    plane_id: str
    plane_revision_id: str
    calibration_id: str
    calibration_revision_id: str
    plane_point: PlanePoint
    calibration_state: str
    is_confirmed: bool
    is_current: bool
    is_off_plane: bool
    in_supported_region: bool

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        return data


@dataclass(frozen=True)
class PairwiseMeasurement:
    """Deterministic planar measurement between two confirmed metric positions."""

    distance_m: float
    dx_m: float
    dy_m: float
    angle_deg: float
    axis_direction_label: str
    unit: str
    plane_id: str
    plane_revision_id: str
    source_position_revisions: tuple[str, str]
    measurement_type: str
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["source_position_revisions"] = list(self.source_position_revisions)
        data["limitations"] = list(self.limitations)
        return data


@dataclass(frozen=True)
class LandmarkMeasurement:
    """Deterministic planar measurement from a confirmed metric position to a landmark."""

    distance_m: float
    dx_m: float
    dy_m: float
    angle_deg: float
    axis_direction_label: str
    landmark_label: str
    landmark_xy_m: tuple[float, float]
    unit: str
    plane_id: str
    plane_revision_id: str
    source_position_revision: str
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["landmark_xy_m"] = list(self.landmark_xy_m)
        data["limitations"] = list(self.limitations)
        return data


def validate_metric_position(pos: MetricPositionInput) -> None:
    """Verify a position is metric-calibrated, confirmed, current, on-plane, and in-region."""
    if pos.calibration_state != "metric_calibrated":
        raise CalibrationValidationError(
            f"Metric measurement requires calibration_state='metric_calibrated', got {pos.calibration_state!r} "
            f"for {pos.position_revision_id}."
        )
    if pos.plane_point.unit != "meters":
        raise CalibrationValidationError(
            f"Metric measurement requires unit='meters', got {pos.plane_point.unit!r} "
            f"for {pos.position_revision_id}."
        )
    if not pos.is_confirmed:
        raise CalibrationValidationError(
            f"Position {pos.position_revision_id} is not confirmed."
        )
    if not pos.is_current:
        raise CalibrationValidationError(
            f"Position {pos.position_revision_id} is stale or superseded."
        )
    if pos.is_off_plane:
        raise CalibrationValidationError(
            f"Position {pos.position_revision_id} is marked off-plane and cannot be measured on the plane."
        )
    if not pos.in_supported_region:
        raise CalibrationValidationError(
            f"Position {pos.position_revision_id} lies outside the supported calibration region."
        )


def validate_compatible_pair(pos_a: MetricPositionInput, pos_b: MetricPositionInput) -> None:
    """Validate both positions and enforce same-plane, same-revision comparability."""
    validate_metric_position(pos_a)
    validate_metric_position(pos_b)
    if pos_a.plane_id != pos_b.plane_id or pos_a.plane_revision_id != pos_b.plane_revision_id:
        raise CalibrationValidationError(
            f"Cannot measure across different plane revisions: "
            f"{pos_a.plane_revision_id} vs {pos_b.plane_revision_id}."
        )


def describe_plane_axis_direction(dx: float, dy: float, *, zero_tol: float = 1e-9) -> str:
    """Return a plane-axis-relative direction label (never geographic N/S/E/W)."""
    if not (math.isfinite(dx) and math.isfinite(dy)):
        raise CalibrationValidationError("Displacement components must be finite.")
    x_dir = ""
    y_dir = ""
    if dx > zero_tol:
        x_dir = "+X"
        x_word = "right"
    elif dx < -zero_tol:
        x_dir = "-X"
        x_word = "left"
    else:
        x_word = ""

    if dy > zero_tol:
        y_dir = "+Y"
        y_word = "down"
    elif dy < -zero_tol:
        y_dir = "-Y"
        y_word = "up"
    else:
        y_word = ""

    if x_dir and y_dir:
        return f"{x_dir}/{y_dir} ({x_word}-{y_word})"
    if x_dir:
        return f"{x_dir} ({x_word})"
    if y_dir:
        return f"{y_dir} ({y_word})"
    return "coincident"


def compute_pairwise_measurement(
    pos_a: MetricPositionInput,
    pos_b: MetricPositionInput,
    *,
    measurement_type: str = "planar_distance",
) -> PairwiseMeasurement:
    """Compute exact Euclidean distance, displacement, and plane-axis direction from pos_a to pos_b."""
    if measurement_type not in MEASUREMENT_TYPES:
        raise CalibrationValidationError(
            f"measurement_type must be one of {MEASUREMENT_TYPES}, got {measurement_type!r}"
        )
    validate_compatible_pair(pos_a, pos_b)

    dx = float(pos_b.plane_point.x - pos_a.plane_point.x)
    dy = float(pos_b.plane_point.y - pos_a.plane_point.y)
    dist = float(math.hypot(dx, dy))
    angle_deg = float(math.degrees(math.atan2(dy, dx))) if dist > 0.0 else 0.0
    direction_label = describe_plane_axis_direction(dx, dy)

    return PairwiseMeasurement(
        distance_m=dist,
        dx_m=dx,
        dy_m=dy,
        angle_deg=angle_deg,
        axis_direction_label=direction_label,
        unit="meters",
        plane_id=pos_a.plane_id,
        plane_revision_id=pos_a.plane_revision_id,
        source_position_revisions=(pos_a.position_revision_id, pos_b.position_revision_id),
        measurement_type=measurement_type,
        limitations=UNMODELLED_ERROR_LIMITATIONS,
    )


def compute_landmark_distance(
    pos: MetricPositionInput,
    landmark_xy_m: tuple[float, float],
    landmark_label: str,
) -> LandmarkMeasurement:
    """Compute exact Euclidean distance, displacement, and plane-axis direction to a landmark."""
    validate_metric_position(pos)
    if not isinstance(landmark_label, str) or not landmark_label.strip():
        raise CalibrationValidationError("landmark_label must be a non-empty string.")
    if len(landmark_xy_m) != 2:
        raise CalibrationValidationError("landmark_xy_m must be a 2-tuple (x_m, y_m).")
    lx = float(landmark_xy_m[0])
    ly = float(landmark_xy_m[1])
    if not (math.isfinite(lx) and math.isfinite(ly)):
        raise CalibrationValidationError("landmark_xy_m coordinates must be finite.")

    dx = float(lx - pos.plane_point.x)
    dy = float(ly - pos.plane_point.y)
    dist = float(math.hypot(dx, dy))
    angle_deg = float(math.degrees(math.atan2(dy, dx))) if dist > 0.0 else 0.0
    direction_label = describe_plane_axis_direction(dx, dy)

    return LandmarkMeasurement(
        distance_m=dist,
        dx_m=dx,
        dy_m=dy,
        angle_deg=angle_deg,
        axis_direction_label=direction_label,
        landmark_label=landmark_label.strip(),
        landmark_xy_m=(lx, ly),
        unit="meters",
        plane_id=pos.plane_id,
        plane_revision_id=pos.plane_revision_id,
        source_position_revision=pos.position_revision_id,
        limitations=UNMODELLED_ERROR_LIMITATIONS,
    )
