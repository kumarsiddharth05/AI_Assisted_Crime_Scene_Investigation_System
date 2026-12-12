"""Pure NumPy correlated Monte Carlo uncertainty propagation for Module 3 Phase S5.

Zero database, LLM, SAM 3, or SciPy dependencies. Implements correlated shared-
calibration sampling, strict no-top-up degenerate-sample accounting, explicit
dimension-assumption disclosures, and S5.8 covariance-ellipse regularity checks.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from src.spatial.config import (
    MAX_NORMALIZED_CONDITION,
    MIN_COLLINEAR_AREA_RATIO,
    MIN_DENOMINATOR_RATIO,
    MIN_PLANE_SEPARATION,
    MIN_POINT_SEPARATION_PX,
)
from src.spatial.coordinates import CanonicalImagePoint, Correspondence
from src.spatial.exceptions import CalibrationValidationError
from src.spatial.geometry import _hartley_normalization, _solve_homography_f64, image_to_plane
from src.spatial.measurements import UNMODELLED_ERROR_LIMITATIONS

_CHI2_95_2DOF: float = 5.991464547107979


@dataclass(frozen=True)
class UncertaintyConfig:
    """Versioned configuration for Monte Carlo planar uncertainty propagation."""

    n_samples: int = 1000
    seed: int = 42
    distribution: str = "uniform"
    click_error_px: float = 2.0
    dimension_uncertainty_m: tuple[float, float] | None = None
    warn_rejection_rate: float = 0.05
    unavailable_rejection_rate: float = 0.25
    min_valid_samples: int = 20
    config_version: str = "1.0.0"

    def __post_init__(self) -> None:
        if isinstance(self.n_samples, bool) or not isinstance(self.n_samples, int) or self.n_samples < 50:
            raise CalibrationValidationError(f"n_samples must be an integer >= 50, got {self.n_samples!r}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise CalibrationValidationError(f"seed must be an integer, got {self.seed!r}")
        if self.distribution not in ("uniform", "normal"):
            raise CalibrationValidationError(
                f"distribution must be 'uniform' or 'normal', got {self.distribution!r}"
            )
        click_err = float(self.click_error_px)
        if not math.isfinite(click_err) or click_err <= 0.0:
            raise CalibrationValidationError(f"click_error_px must be finite and > 0, got {self.click_error_px!r}")
        object.__setattr__(self, "click_error_px", click_err)

        if self.dimension_uncertainty_m is not None:
            if len(self.dimension_uncertainty_m) != 2:
                raise CalibrationValidationError("dimension_uncertainty_m must be a 2-tuple (dw, dl).")
            dw = float(self.dimension_uncertainty_m[0])
            dl = float(self.dimension_uncertainty_m[1])
            if not (math.isfinite(dw) and math.isfinite(dl) and dw > 0.0 and dl > 0.0):
                raise CalibrationValidationError(
                    f"dimension_uncertainty_m values must be finite and > 0, got {self.dimension_uncertainty_m!r}"
                )
            object.__setattr__(self, "dimension_uncertainty_m", (dw, dl))

        warn_r = float(self.warn_rejection_rate)
        unavail_r = float(self.unavailable_rejection_rate)
        if not (0.0 <= warn_r < unavail_r <= 1.0):
            raise CalibrationValidationError(
                "Rejection thresholds must satisfy 0.0 <= warn_rejection_rate < unavailable_rejection_rate <= 1.0."
            )
        object.__setattr__(self, "warn_rejection_rate", warn_r)
        object.__setattr__(self, "unavailable_rejection_rate", unavail_r)

        if isinstance(self.min_valid_samples, bool) or not isinstance(self.min_valid_samples, int) or self.min_valid_samples < 1:
            raise CalibrationValidationError(
                f"min_valid_samples must be an integer >= 1, got {self.min_valid_samples!r}"
            )

    def error_model_dict(self) -> dict[str, Any]:
        return {
            "distribution": self.distribution,
            "click_error_px": self.click_error_px,
            "dimension_uncertainty_m": list(self.dimension_uncertainty_m) if self.dimension_uncertainty_m is not None else None,
            "dimensions_assumed_exact": self.dimension_uncertainty_m is None,
            "warn_rejection_rate": self.warn_rejection_rate,
            "unavailable_rejection_rate": self.unavailable_rejection_rate,
            "min_valid_samples": self.min_valid_samples,
        }

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if self.dimension_uncertainty_m is not None:
            data["dimension_uncertainty_m"] = list(self.dimension_uncertainty_m)
        return data


@dataclass(frozen=True)
class CalibratedPointSpec:
    """Minimal self-contained calibration + query point specification for Monte Carlo."""

    calibration_id: str
    photo_id: str
    image_width: int
    image_height: int
    method: str
    plane_width_m: float
    plane_length_m: float
    control_correspondences: tuple[Correspondence, ...]
    image_point: CanonicalImagePoint


@dataclass(frozen=True)
class DistanceUncertaintyResult:
    """Propagated uncertainty interval for a planar distance measurement."""

    nominal_value: float
    simulated_median: float | None
    lower_p2_5: float | None
    upper_p97_5: float | None
    total_samples: int
    valid_samples: int
    rejected_samples: int
    rejection_rate: float
    rejection_reasons: dict[str, int]
    seed: int
    error_model: dict[str, Any]
    config_version: str
    reliability_state: str
    unit: str
    correlated_shared_calibration: bool
    interval_disclosure: str
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["limitations"] = list(self.limitations)
        return data


@dataclass(frozen=True)
class PositionUncertaintyResult:
    """Propagated 2D planar uncertainty for a single calibrated evidence point."""

    nominal_xy: tuple[float, float]
    median_xy: tuple[float, float] | None
    x_p2_5: float | None
    x_p97_5: float | None
    y_p2_5: float | None
    y_p97_5: float | None
    covariance_2x2: list[list[float]] | None
    visualization_mode: str
    ellipse_params: dict[str, Any] | None
    total_samples: int
    valid_samples: int
    rejected_samples: int
    rejection_rate: float
    rejection_reasons: dict[str, int]
    seed: int
    error_model: dict[str, Any]
    config_version: str
    reliability_state: str
    unit: str
    interval_disclosure: str
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["nominal_xy"] = list(self.nominal_xy)
        if self.median_xy is not None:
            data["median_xy"] = list(self.median_xy)
        data["limitations"] = list(self.limitations)
        return data


# ---------------------------------------------------------------------------
# Fast float64 geometry & sampling helpers (pure NumPy)
# ---------------------------------------------------------------------------


def _sample_noise(rng: np.random.Generator, shape: tuple[int, ...], scale: float, distribution: str) -> np.ndarray:
    if distribution == "uniform":
        return rng.uniform(-scale, scale, size=shape)
    return rng.normal(0.0, scale, size=shape)


def _point_in_convex_or_simple_poly(u: float, v: float, poly: np.ndarray) -> bool:
    """Ray-casting point-in-polygon check for 2D vertices (N, 2)."""
    n = poly.shape[0]
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = float(poly[i, 0]), float(poly[i, 1])
        xj, yj = float(poly[j, 0]), float(poly[j, 1])
        if ((yi > v) != (yj > v)) and (u < (xj - xi) * (v - yi) / ((yj - yi) if abs(yj - yi) > 1e-15 else 1e-15) + xi):
            inside = not inside
        j = i
    return inside


def _validate_quad_fast(pts: np.ndarray, min_sep: float) -> bool:
    """Fast convexity + non-collinearity + separation check for 4-point quads."""
    n = pts.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            dx = float(pts[j, 0] - pts[i, 0])
            dy = float(pts[j, 1] - pts[i, 1])
            if dx * dx + dy * dy < min_sep * min_sep:
                return False

    if n == 4:
        signs = []
        for i in range(4):
            a = pts[i]
            b = pts[(i + 1) % 4]
            c = pts[(i + 2) % 4]
            cross = float((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))
            if abs(cross) <= 1e-9:
                return False
            signs.append(cross > 0.0)
        if not (all(signs) or not any(signs)):
            return False

        # Triangle collinearity ratio check
        for i in range(4):
            p0 = pts[i]
            p1 = pts[(i + 1) % 4]
            p2 = pts[(i + 2) % 4]
            area2 = abs(float((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])))
            d01 = math.hypot(float(p1[0] - p0[0]), float(p1[1] - p0[1]))
            d12 = math.hypot(float(p2[0] - p1[0]), float(p2[1] - p1[1]))
            d20 = math.hypot(float(p0[0] - p2[0]), float(p0[1] - p2[1]))
            max_e = max(d01, d12, d20, 1e-12)
            if (area2 / (max_e * max_e)) < MIN_COLLINEAR_AREA_RATIO:
                return False
    return True


def _solve_dlt_fast(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray | None:
    """Fast exact float64 Hartley-normalized DLT homography solver."""
    try:
        T_src = _hartley_normalization(src_pts)
        T_dst = _hartley_normalization(dst_pts)
    except Exception:
        return None

    n = src_pts.shape[0]
    src_h = np.column_stack([src_pts, np.ones(n, dtype=np.float64)]) @ T_src.T
    dst_h = np.column_stack([dst_pts, np.ones(n, dtype=np.float64)]) @ T_dst.T

    A = np.zeros((2 * n, 9), dtype=np.float64)
    A[0::2, 3:6] = -src_h
    A[0::2, 6:9] = dst_h[:, 1:2] * src_h
    A[1::2, 0:3] = src_h
    A[1::2, 6:9] = -dst_h[:, 0:1] * src_h

    try:
        _u, s, vt = np.linalg.svd(A)
    except np.linalg.LinAlgError:
        return None

    if len(s) < 2 or s[-2] <= 1e-12:
        return None
    cond = float(s[0] / s[-2])
    if not math.isfinite(cond) or cond > MAX_NORMALIZED_CONDITION:
        return None

    H_norm = vt[-1].reshape(3, 3)
    try:
        H = np.linalg.inv(T_dst) @ H_norm @ T_src
    except np.linalg.LinAlgError:
        return None

    if not np.all(np.isfinite(H)):
        return None
    det = float(np.linalg.det(H))
    if not math.isfinite(det) or abs(det) <= 1e-12:
        return None
    if abs(float(H[2, 2])) > 1e-12:
        H = H / float(H[2, 2])
    return H


def _sample_and_solve_homography(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    query_points: list[tuple[float, float]],
    *,
    method: str,
) -> tuple[list[tuple[float, float]] | None, str | None]:
    """Validate perturbed correspondences, solve DLT, check horizon/region, and project points."""
    if not (np.all(np.isfinite(src_pts)) and np.all(np.isfinite(dst_pts))):
        return None, "non_finite"
    if not _validate_quad_fast(src_pts, MIN_POINT_SEPARATION_PX):
        return None, "invalid_geometry"
    if not _validate_quad_fast(dst_pts, MIN_PLANE_SEPARATION):
        return None, "invalid_geometry"

    H = _solve_dlt_fast(src_pts, dst_pts)
    if H is None:
        return None, "singular_or_horizon"

    # Check denominators on control points + query points for horizon crossings
    ctrl_w = H[2, 0] * src_pts[:, 0] + H[2, 1] * src_pts[:, 1] + H[2, 2]
    if not np.all(np.isfinite(ctrl_w)):
        return None, "non_finite"
    signs_ctrl = ctrl_w > 0.0
    if not (np.all(signs_ctrl) or not np.any(signs_ctrl)):
        return None, "singular_or_horizon"
    abs_ctrl = np.abs(ctrl_w)
    max_w = float(np.max(abs_ctrl))
    min_w = float(np.min(abs_ctrl))
    if max_w <= 1e-12 or (min_w / max_w) < MIN_DENOMINATOR_RATIO:
        return None, "singular_or_horizon"

    ctrl_sign = bool(signs_ctrl[0])
    projected: list[tuple[float, float]] = []
    for u, v in query_points:
        if not (math.isfinite(u) and math.isfinite(v)):
            return None, "non_finite"
        if method == "four_point" and not _point_in_convex_or_simple_poly(u, v, src_pts):
            return None, "outside_supported_region"
        w = float(H[2, 0] * u + H[2, 1] * v + H[2, 2])
        if not math.isfinite(w) or abs(w) <= 1e-12 or (w > 0.0) != ctrl_sign:
            return None, "singular_or_horizon"
        if (abs(w) / max_w) < MIN_DENOMINATOR_RATIO:
            return None, "singular_or_horizon"
        x = float((H[0, 0] * u + H[0, 1] * v + H[0, 2]) / w)
        y = float((H[1, 0] * u + H[1, 1] * v + H[1, 2]) / w)
        if not (math.isfinite(x) and math.isfinite(y)):
            return None, "non_finite"
        projected.append((x, y))

    return projected, None


def _spec_arrays(spec: CalibratedPointSpec) -> tuple[np.ndarray, np.ndarray]:
    if len(spec.control_correspondences) < 4:
        raise CalibrationValidationError(
            f"CalibratedPointSpec for {spec.calibration_id} requires >= 4 correspondences."
        )
    if spec.plane_width_m <= 0.0 or spec.plane_length_m <= 0.0:
        raise CalibrationValidationError("plane_width_m and plane_length_m must be > 0.")
    src = np.array([[c.image_point.u, c.image_point.v] for c in spec.control_correspondences], dtype=np.float64)
    dst = np.array([[c.plane_point.x, c.plane_point.y] for c in spec.control_correspondences], dtype=np.float64)
    return src, dst


def _nominal_point(spec: CalibratedPointSpec) -> tuple[float, float]:
    src, dst = _spec_arrays(spec)
    H, _ = _solve_homography_f64(src, dst)
    pt = image_to_plane(H, spec.image_point, unit="meters")
    return pt.x, pt.y


def _interval_disclosure(config: UncertaintyConfig, *, correlated: bool | None = None) -> str:
    dim_note = (
        "Reference plane dimensions are assumed exact (no dimension uncertainty modelled)."
        if config.dimension_uncertainty_m is None
        else f"Reference plane dimensions varied with +/-{config.dimension_uncertainty_m} m ({config.distribution})."
    )
    corr_note = ""
    if correlated is True:
        corr_note = " Shared calibration control points were sampled once per draw (correlated homography)."
    elif correlated is False:
        corr_note = " Distinct calibrations were sampled independently (while sharing any sampled plane dimensions)."
    return (
        f"2.5th-97.5th percentile Monte Carlo interval under {config.distribution} "
        f"click error ({config.click_error_px} px, n={config.n_samples}, seed={config.seed}). "
        f"{dim_note}{corr_note}"
    )


def _reliability_state(
    rejection_rate: float, valid_samples: int, config: UncertaintyConfig
) -> str:
    if rejection_rate >= config.unavailable_rejection_rate or valid_samples < config.min_valid_samples:
        return "unavailable"
    if rejection_rate >= config.warn_rejection_rate:
        return "warning"
    return "valid"


# ---------------------------------------------------------------------------
# Public Monte Carlo APIs
# ---------------------------------------------------------------------------


def simulate_distance_uncertainty(
    spec_a: CalibratedPointSpec,
    spec_b: CalibratedPointSpec,
    config: UncertaintyConfig | None = None,
) -> DistanceUncertaintyResult:
    """Propagate click & dimension uncertainty to pairwise planar distance (S5.5-S5.7)."""
    cfg = config or UncertaintyConfig()
    src_a, dst_a = _spec_arrays(spec_a)
    src_b, dst_b = _spec_arrays(spec_b)

    xa0, ya0 = _nominal_point(spec_a)
    xb0, yb0 = _nominal_point(spec_b)
    nominal_dist = float(math.hypot(xb0 - xa0, yb0 - ya0))

    correlated = spec_a.calibration_id == spec_b.calibration_id
    rng = np.random.default_rng(cfg.seed)
    rejection_reasons: dict[str, int] = {}
    valid_dists: list[float] = []

    def _reject(reason: str) -> None:
        rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1

    for _ in range(cfg.n_samples):
        if cfg.dimension_uncertainty_m is not None:
            dw, dl = cfg.dimension_uncertainty_m
            scale_w = (spec_a.plane_width_m + float(_sample_noise(rng, (1,), dw, cfg.distribution)[0])) / spec_a.plane_width_m
            scale_l = (spec_a.plane_length_m + float(_sample_noise(rng, (1,), dl, cfg.distribution)[0])) / spec_a.plane_length_m
            if scale_w <= 0.0 or scale_l <= 0.0:
                _reject("invalid_dimensions")
                continue
            dst_a_k = np.column_stack([dst_a[:, 0] * scale_w, dst_a[:, 1] * scale_l])
            dst_b_k = np.column_stack([dst_b[:, 0] * scale_w, dst_b[:, 1] * scale_l])
        else:
            dst_a_k = dst_a
            dst_b_k = dst_b

        if correlated:
            src_k = src_a + _sample_noise(rng, src_a.shape, cfg.click_error_px, cfg.distribution)
            du_a, dv_a = _sample_noise(rng, (2,), cfg.click_error_px, cfg.distribution)
            du_b, dv_b = _sample_noise(rng, (2,), cfg.click_error_px, cfg.distribution)
            pts, reason = _sample_and_solve_homography(
                src_k,
                dst_a_k,
                [
                    (spec_a.image_point.u + float(du_a), spec_a.image_point.v + float(dv_a)),
                    (spec_b.image_point.u + float(du_b), spec_b.image_point.v + float(dv_b)),
                ],
                method=spec_a.method,
            )
            if pts is None:
                _reject(reason or "singular_or_horizon")
                continue
            (xa_k, ya_k), (xb_k, yb_k) = pts
        else:
            src_ak = src_a + _sample_noise(rng, src_a.shape, cfg.click_error_px, cfg.distribution)
            du_a, dv_a = _sample_noise(rng, (2,), cfg.click_error_px, cfg.distribution)
            pts_a, reason_a = _sample_and_solve_homography(
                src_ak,
                dst_a_k,
                [(spec_a.image_point.u + float(du_a), spec_a.image_point.v + float(dv_a))],
                method=spec_a.method,
            )
            src_bk = src_b + _sample_noise(rng, src_b.shape, cfg.click_error_px, cfg.distribution)
            du_b, dv_b = _sample_noise(rng, (2,), cfg.click_error_px, cfg.distribution)
            pts_b, reason_b = _sample_and_solve_homography(
                src_bk,
                dst_b_k,
                [(spec_b.image_point.u + float(du_b), spec_b.image_point.v + float(dv_b))],
                method=spec_b.method,
            )
            if pts_a is None:
                _reject(reason_a or "singular_or_horizon")
                continue
            if pts_b is None:
                _reject(reason_b or "singular_or_horizon")
                continue
            xa_k, ya_k = pts_a[0]
            xb_k, yb_k = pts_b[0]

        dist_k = float(math.hypot(xb_k - xa_k, yb_k - ya_k))
        if not math.isfinite(dist_k):
            _reject("non_finite")
            continue
        valid_dists.append(dist_k)

    valid_count = len(valid_dists)
    rejected_count = cfg.n_samples - valid_count
    rejection_rate = float(rejected_count / cfg.n_samples)
    state = _reliability_state(rejection_rate, valid_count, cfg)

    if state == "unavailable":
        sim_median = None
        p2_5 = None
        p97_5 = None
    else:
        arr = np.asarray(valid_dists, dtype=np.float64)
        sim_median = float(np.percentile(arr, 50.0))
        p2_5 = float(np.percentile(arr, 2.5))
        p97_5 = float(np.percentile(arr, 97.5))

    return DistanceUncertaintyResult(
        nominal_value=nominal_dist,
        simulated_median=sim_median,
        lower_p2_5=p2_5,
        upper_p97_5=p97_5,
        total_samples=cfg.n_samples,
        valid_samples=valid_count,
        rejected_samples=rejected_count,
        rejection_rate=rejection_rate,
        rejection_reasons=rejection_reasons,
        seed=cfg.seed,
        error_model=cfg.error_model_dict(),
        config_version=cfg.config_version,
        reliability_state=state,
        unit="meters",
        correlated_shared_calibration=correlated,
        interval_disclosure=_interval_disclosure(cfg, correlated=correlated),
        limitations=UNMODELLED_ERROR_LIMITATIONS,
    )


def simulate_landmark_distance_uncertainty(
    spec: CalibratedPointSpec,
    landmark_xy_m: tuple[float, float],
    config: UncertaintyConfig | None = None,
) -> DistanceUncertaintyResult:
    """Propagate click & dimension uncertainty to a fixed-landmark distance."""
    cfg = config or UncertaintyConfig()
    src, dst = _spec_arrays(spec)
    x0, y0 = _nominal_point(spec)
    lx, ly = float(landmark_xy_m[0]), float(landmark_xy_m[1])
    nominal_dist = float(math.hypot(lx - x0, ly - y0))

    rng = np.random.default_rng(cfg.seed)
    rejection_reasons: dict[str, int] = {}
    valid_dists: list[float] = []

    def _reject(reason: str) -> None:
        rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1

    for _ in range(cfg.n_samples):
        if cfg.dimension_uncertainty_m is not None:
            dw, dl = cfg.dimension_uncertainty_m
            scale_w = (spec.plane_width_m + float(_sample_noise(rng, (1,), dw, cfg.distribution)[0])) / spec.plane_width_m
            scale_l = (spec.plane_length_m + float(_sample_noise(rng, (1,), dl, cfg.distribution)[0])) / spec.plane_length_m
            if scale_w <= 0.0 or scale_l <= 0.0:
                _reject("invalid_dimensions")
                continue
            dst_k = np.column_stack([dst[:, 0] * scale_w, dst[:, 1] * scale_l])
        else:
            dst_k = dst

        src_k = src + _sample_noise(rng, src.shape, cfg.click_error_px, cfg.distribution)
        du, dv = _sample_noise(rng, (2,), cfg.click_error_px, cfg.distribution)
        pts, reason = _sample_and_solve_homography(
            src_k,
            dst_k,
            [(spec.image_point.u + float(du), spec.image_point.v + float(dv))],
            method=spec.method,
        )
        if pts is None:
            _reject(reason or "singular_or_horizon")
            continue
        xk, yk = pts[0]
        dist_k = float(math.hypot(lx - xk, ly - yk))
        if not math.isfinite(dist_k):
            _reject("non_finite")
            continue
        valid_dists.append(dist_k)

    valid_count = len(valid_dists)
    rejected_count = cfg.n_samples - valid_count
    rejection_rate = float(rejected_count / cfg.n_samples)
    state = _reliability_state(rejection_rate, valid_count, cfg)

    if state == "unavailable":
        sim_median = p2_5 = p97_5 = None
    else:
        arr = np.asarray(valid_dists, dtype=np.float64)
        sim_median = float(np.percentile(arr, 50.0))
        p2_5 = float(np.percentile(arr, 2.5))
        p97_5 = float(np.percentile(arr, 97.5))

    return DistanceUncertaintyResult(
        nominal_value=nominal_dist,
        simulated_median=sim_median,
        lower_p2_5=p2_5,
        upper_p97_5=p97_5,
        total_samples=cfg.n_samples,
        valid_samples=valid_count,
        rejected_samples=rejected_count,
        rejection_rate=rejection_rate,
        rejection_reasons=rejection_reasons,
        seed=cfg.seed,
        error_model=cfg.error_model_dict(),
        config_version=cfg.config_version,
        reliability_state=state,
        unit="meters",
        correlated_shared_calibration=False,
        interval_disclosure=_interval_disclosure(cfg, correlated=None),
        limitations=UNMODELLED_ERROR_LIMITATIONS,
    )


def simulate_position_uncertainty(
    spec: CalibratedPointSpec,
    config: UncertaintyConfig | None = None,
) -> PositionUncertaintyResult:
    """Propagate click & dimension uncertainty to 2D planar coordinates with S5.8 regularity check."""
    cfg = config or UncertaintyConfig()
    src, dst = _spec_arrays(spec)
    nominal_xy = _nominal_point(spec)

    rng = np.random.default_rng(cfg.seed)
    rejection_reasons: dict[str, int] = {}
    valid_pts: list[tuple[float, float]] = []

    def _reject(reason: str) -> None:
        rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1

    for _ in range(cfg.n_samples):
        if cfg.dimension_uncertainty_m is not None:
            dw, dl = cfg.dimension_uncertainty_m
            scale_w = (spec.plane_width_m + float(_sample_noise(rng, (1,), dw, cfg.distribution)[0])) / spec.plane_width_m
            scale_l = (spec.plane_length_m + float(_sample_noise(rng, (1,), dl, cfg.distribution)[0])) / spec.plane_length_m
            if scale_w <= 0.0 or scale_l <= 0.0:
                _reject("invalid_dimensions")
                continue
            dst_k = np.column_stack([dst[:, 0] * scale_w, dst[:, 1] * scale_l])
        else:
            dst_k = dst

        src_k = src + _sample_noise(rng, src.shape, cfg.click_error_px, cfg.distribution)
        du, dv = _sample_noise(rng, (2,), cfg.click_error_px, cfg.distribution)
        pts, reason = _sample_and_solve_homography(
            src_k,
            dst_k,
            [(spec.image_point.u + float(du), spec.image_point.v + float(dv))],
            method=spec.method,
        )
        if pts is None:
            _reject(reason or "singular_or_horizon")
            continue
        valid_pts.append(pts[0])

    valid_count = len(valid_pts)
    rejected_count = cfg.n_samples - valid_count
    rejection_rate = float(rejected_count / cfg.n_samples)
    state = _reliability_state(rejection_rate, valid_count, cfg)

    if state == "unavailable":
        return PositionUncertaintyResult(
            nominal_xy=nominal_xy,
            median_xy=None,
            x_p2_5=None,
            x_p97_5=None,
            y_p2_5=None,
            y_p97_5=None,
            covariance_2x2=None,
            visualization_mode="unavailable",
            ellipse_params=None,
            total_samples=cfg.n_samples,
            valid_samples=valid_count,
            rejected_samples=rejected_count,
            rejection_rate=rejection_rate,
            rejection_reasons=rejection_reasons,
            seed=cfg.seed,
            error_model=cfg.error_model_dict(),
            config_version=cfg.config_version,
            reliability_state=state,
            unit="meters",
            interval_disclosure=_interval_disclosure(cfg),
            limitations=UNMODELLED_ERROR_LIMITATIONS,
        )

    arr = np.asarray(valid_pts, dtype=np.float64)
    xs = arr[:, 0]
    ys = arr[:, 1]
    median_xy = (float(np.percentile(xs, 50.0)), float(np.percentile(ys, 50.0)))
    x_p2_5, x_p97_5 = float(np.percentile(xs, 2.5)), float(np.percentile(xs, 97.5))
    y_p2_5, y_p97_5 = float(np.percentile(ys, 2.5)), float(np.percentile(ys, 97.5))

    cov = np.cov(arr.T)
    cov_list = [[float(cov[0, 0]), float(cov[0, 1])], [float(cov[1, 0]), float(cov[1, 1])]]

    # S5.8 regularity check for approximate 95% covariance ellipse vs. sampled_region fallback
    mean_xy = np.mean(arr, axis=0)
    visualization_mode = "sampled_region"
    ellipse_params: dict[str, Any] | None = None
    try:
        eigvals, eigvecs = np.linalg.eigh(cov)
        if np.all(eigvals > 1e-15):
            inv_cov = np.linalg.inv(cov)
            diff = arr - mean_xy
            d2 = np.sum((diff @ inv_cov) * diff, axis=1)
            frac_95 = float(np.mean(d2 <= _CHI2_95_2DOF))
            std_x = float(np.std(xs))
            std_y = float(np.std(ys))
            skew_x = float(np.mean(((xs - mean_xy[0]) / max(std_x, 1e-12)) ** 3))
            skew_y = float(np.mean(((ys - mean_xy[1]) / max(std_y, 1e-12)) ** 3))
            if 0.85 <= frac_95 <= 1.0 and abs(skew_x) <= 0.75 and abs(skew_y) <= 0.75:
                order = np.argsort(eigvals)[::-1]
                eigvals_sorted = eigvals[order]
                eigvecs_sorted = eigvecs[:, order]
                semi_major = float(math.sqrt(eigvals_sorted[0] * _CHI2_95_2DOF))
                semi_minor = float(math.sqrt(eigvals_sorted[1] * _CHI2_95_2DOF))
                angle_deg = float(math.degrees(math.atan2(eigvecs_sorted[1, 0], eigvecs_sorted[0, 0])))
                visualization_mode = "covariance_ellipse"
                ellipse_params = {
                    "center_xy": [float(mean_xy[0]), float(mean_xy[1])],
                    "semi_major_m": semi_major,
                    "semi_minor_m": semi_minor,
                    "angle_deg": angle_deg,
                    "chi2_scale": _CHI2_95_2DOF,
                    "coverage_fraction": frac_95,
                    "is_approximate_covariance_ellipse": True,
                }
    except np.linalg.LinAlgError:
        visualization_mode = "sampled_region"
        ellipse_params = None

    return PositionUncertaintyResult(
        nominal_xy=nominal_xy,
        median_xy=median_xy,
        x_p2_5=x_p2_5,
        x_p97_5=x_p97_5,
        y_p2_5=y_p2_5,
        y_p97_5=y_p97_5,
        covariance_2x2=cov_list,
        visualization_mode=visualization_mode,
        ellipse_params=ellipse_params,
        total_samples=cfg.n_samples,
        valid_samples=valid_count,
        rejected_samples=rejected_count,
        rejection_rate=rejection_rate,
        rejection_reasons=rejection_reasons,
        seed=cfg.seed,
        error_model=cfg.error_model_dict(),
        config_version=cfg.config_version,
        reliability_state=state,
        unit="meters",
        interval_disclosure=_interval_disclosure(cfg),
        limitations=UNMODELLED_ERROR_LIMITATIONS,
    )
