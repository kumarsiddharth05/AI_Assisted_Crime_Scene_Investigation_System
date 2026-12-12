"""Constants, policy thresholds, and safety limits for Module 3 spatial mapping."""

from __future__ import annotations

CALIBRATION_STATES: tuple[str, ...] = (
    "uncalibrated",
    "rectified_unscaled",
    "metric_calibrated",
)

CALIBRATION_METHODS: tuple[str, ...] = (
    "four_point",
    "multipoint",
)

QUALITY_STATES: tuple[str, ...] = (
    "invalid",
    "unverified",
    "warning",
    "checkpoint_verified",
)

PLANE_UNITS: tuple[str, ...] = (
    "meters",
    "relative",
)

CORNER_LABELS: tuple[str, ...] = ("TL", "TR", "BR", "BL")

# Safe rendering & memory limits
DEFAULT_RENDER_PX_PER_UNIT: float = 200.0
MAX_RECTIFIED_SIDE_PX: int = 4096
MAX_RECTIFIED_PIXELS: int = 16_000_000

# Geometric validation & stability thresholds
MIN_POINT_SEPARATION_PX: float = 2.0
MIN_PLANE_SEPARATION: float = 1e-4
MIN_QUAD_AREA_PX2: float = 100.0
MIN_COLLINEAR_AREA_RATIO: float = 1e-4

MAX_NORMALIZED_CONDITION: float = 1e6
WARN_NORMALIZED_CONDITION: float = 1e4
MIN_DENOMINATOR_RATIO: float = 1e-3
WARN_DENOMINATOR_RATIO: float = 0.05
DEFAULT_PERTURBATION_PX: float = 1.0

# Independent checkpoint warning thresholds (relative to plane diagonal or absolute meters)
WARN_CHECKPOINT_RMSE_M: float = 0.10
WARN_CHECKPOINT_MAX_M: float = 0.25
WARN_PERTURBATION_SHIFT_M: float = 0.15
