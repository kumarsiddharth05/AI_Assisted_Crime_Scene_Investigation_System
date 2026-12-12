"""Deterministic double-precision homography estimation, stability diagnostics, and checkpoints."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence, overload

import cv2
import numpy as np

from src.spatial.config import (
    CALIBRATION_METHODS,
    CALIBRATION_STATES,
    DEFAULT_PERTURBATION_PX,
    MAX_NORMALIZED_CONDITION,
    MIN_COLLINEAR_AREA_RATIO,
    MIN_DENOMINATOR_RATIO,
    MIN_PLANE_SEPARATION,
    MIN_POINT_SEPARATION_PX,
    MIN_QUAD_AREA_PX2,
    WARN_CHECKPOINT_MAX_M,
    WARN_CHECKPOINT_RMSE_M,
    WARN_DENOMINATOR_RATIO,
    WARN_NORMALIZED_CONDITION,
    WARN_PERTURBATION_SHIFT_M,
)
from src.spatial.coordinates import CanonicalImagePoint, Correspondence, PlanePoint
from src.spatial.exceptions import CalibrationValidationError, HomographyStabilityError


@dataclass(frozen=True)
class ValidationReport:
    """Result of validating correspondences and calibration inputs."""

    valid: bool
    method: str
    calibration_state: str
    point_count: int
    signed_orientation: int
    image_polygon_px: tuple[CanonicalImagePoint, ...]
    quad_area_px2: float


@dataclass(frozen=True)
class FittingResidualReport:
    """In-sample fitting correspondence residuals (never independent accuracy)."""

    per_point_errors: tuple[float, ...]
    mean_error: float
    max_error: float
    rmse: float
    loo_rmse: float | None = None
    is_independent_accuracy: bool = False


@dataclass(frozen=True)
class CheckpointEvaluation:
    """Independent checkpoint error metrics (only valid source of independent accuracy)."""

    checkpoint_count: int
    per_point_errors: tuple[float, ...]
    mean_error: float | None
    max_error: float | None
    rmse: float | None
    independent_accuracy_established: bool


@dataclass(frozen=True)
class HomographySolution:
    """Complete double-precision homography, diagnostics, and quality classification."""

    H: np.ndarray
    H_inv: np.ndarray
    method: str
    calibration_state: str
    unit: str
    signed_orientation: int
    supported_polygon_px: tuple[CanonicalImagePoint, ...]
    normalized_condition_number: float
    inverse_consistency_error: float
    round_trip_corner_error_px: float
    min_denominator_w: float
    max_denominator_w: float
    denominator_ratio: float
    perturbation_max_shift: float
    fitting_residuals: FittingResidualReport
    checkpoint_evaluation: CheckpointEvaluation
    quality_state: str
    warnings: tuple[str, ...]


def _polygon_signed_area(pts: Sequence[tuple[float, float]]) -> float:
    n = len(pts)
    area2 = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        area2 += x1 * y2 - x2 * y1
    return 0.5 * area2


def _triangle_collinearity_ratio(
    a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]
) -> float:
    ab = (b[0] - a[0], b[1] - a[1])
    ac = (c[0] - a[0], c[1] - a[1])
    bc = (c[0] - b[0], c[1] - b[1])
    max_len_sq = max(
        ab[0] * ab[0] + ab[1] * ab[1],
        ac[0] * ac[0] + ac[1] * ac[1],
        bc[0] * bc[0] + bc[1] * bc[1],
    )
    if max_len_sq <= 1e-18:
        return 0.0
    cross = abs(ab[0] * ac[1] - ab[1] * ac[0])
    return cross / max_len_sq


def _check_no_collinear_triples(pts: Sequence[tuple[float, float]], space_name: str) -> None:
    n = len(pts)
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                ratio = _triangle_collinearity_ratio(pts[i], pts[j], pts[k])
                if ratio < MIN_COLLINEAR_AREA_RATIO:
                    raise CalibrationValidationError(
                        f"Collinear or near-collinear triple in {space_name} space at indices ({i}, {j}, {k}); "
                        f"area_ratio={ratio:.2e} < {MIN_COLLINEAR_AREA_RATIO:.2e}."
                    )


def _check_quad_convex_non_self_intersecting(
    pts: Sequence[tuple[float, float]], space_name: str
) -> int:
    signs: list[int] = []
    for i in range(4):
        p0 = pts[i]
        p1 = pts[(i + 1) % 4]
        p2 = pts[(i + 2) % 4]
        cross = (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0])
        if abs(cross) <= 1e-12:
            raise CalibrationValidationError(
                f"Degenerate/collinear corner in {space_name} 4-point quadrilateral at index {(i + 1) % 4}."
            )
        signs.append(1 if cross > 0 else -1)
    if len(set(signs)) != 1:
        raise CalibrationValidationError(
            f"4-point quadrilateral in {space_name} space is concave or self-intersecting (bowtie)."
        )
    return signs[0]


def _hartley_normalization(pts: np.ndarray) -> np.ndarray:
    mean = np.mean(pts, axis=0)
    shifted = pts - mean
    dists = np.sqrt(np.sum(shifted**2, axis=1))
    mean_dist = float(np.mean(dists))
    scale = math.sqrt(2.0) / mean_dist if mean_dist > 1e-12 else 1.0
    return np.array(
        [
            [scale, 0.0, -scale * float(mean[0])],
            [0.0, scale, -scale * float(mean[1])],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def validate_correspondences(
    correspondences: Sequence[Correspondence],
    image_width: int,
    image_height: int,
    *,
    method: str = "four_point",
    calibration_state: str = "metric_calibrated",
    plane_width: float | None = None,
    plane_length: float | None = None,
    aspect_ratio: float | None = None,
) -> ValidationReport:
    """Validate correspondences, image bounds, convexity, collinearity, and scale parameters."""
    if method not in CALIBRATION_METHODS:
        raise CalibrationValidationError(f"Unsupported calibration method: {method!r}")
    if calibration_state not in CALIBRATION_STATES or calibration_state == "uncalibrated":
        raise CalibrationValidationError(
            f"calibration_state for estimation must be 'rectified_unscaled' or 'metric_calibrated', got {calibration_state!r}"
        )
    if image_width <= 0 or image_height <= 0:
        raise CalibrationValidationError(f"Image dimensions must be positive, got {image_width}x{image_height}")

    n = len(correspondences)
    if n < 4:
        raise CalibrationValidationError(f"At least 4 correspondences are required, got {n}")
    if method == "four_point" and n != 4:
        raise CalibrationValidationError(f"four_point method requires exactly 4 correspondences, got {n}")
    if method == "multipoint" and n < 5:
        raise CalibrationValidationError(f"multipoint method requires at least 5 correspondences, got {n}")

    if calibration_state == "metric_calibrated":
        if (
            plane_width is None
            or plane_length is None
            or not math.isfinite(plane_width)
            or not math.isfinite(plane_length)
            or plane_width <= 0.0
            or plane_length <= 0.0
        ):
            raise CalibrationValidationError(
                "metric_calibrated requires finite positive plane_width and plane_length."
            )
    elif calibration_state == "rectified_unscaled":
        if aspect_ratio is None or not math.isfinite(aspect_ratio) or aspect_ratio <= 0.0:
            raise CalibrationValidationError(
                "rectified_unscaled requires explicit finite positive aspect_ratio."
            )

    expected_unit = "meters" if calibration_state == "metric_calibrated" else "relative"
    img_pts: list[tuple[float, float]] = []
    pln_pts: list[tuple[float, float]] = []

    for idx, corr in enumerate(correspondences):
        u, v = corr.image_point.u, corr.image_point.v
        if u < 0.0 or u > float(image_width) or v < 0.0 or v > float(image_height):
            raise CalibrationValidationError(
                f"Correspondence {idx} image_point ({u}, {v}) is outside [0, {image_width}] x [0, {image_height}]."
            )
        if corr.plane_point.unit != expected_unit:
            raise CalibrationValidationError(
                f"Correspondence {idx} unit {corr.plane_point.unit!r} does not match {calibration_state!r} ({expected_unit!r})."
            )
        img_pts.append((u, v))
        pln_pts.append((corr.plane_point.x, corr.plane_point.y))

    for i in range(n):
        for j in range(i + 1, n):
            if math.hypot(img_pts[i][0] - img_pts[j][0], img_pts[i][1] - img_pts[j][1]) < MIN_POINT_SEPARATION_PX:
                raise CalibrationValidationError(f"Duplicate or too-close image points at indices {i} and {j}.")
            if math.hypot(pln_pts[i][0] - pln_pts[j][0], pln_pts[i][1] - pln_pts[j][1]) < MIN_PLANE_SEPARATION:
                raise CalibrationValidationError(f"Duplicate or too-close plane points at indices {i} and {j}.")

    if method == "four_point":
        _check_no_collinear_triples(img_pts, "image")
        _check_no_collinear_triples(pln_pts, "plane")
        signed_orientation = _check_quad_convex_non_self_intersecting(img_pts, "image")
        _check_quad_convex_non_self_intersecting(pln_pts, "plane")
        area_px2 = abs(_polygon_signed_area(img_pts))
        if area_px2 < MIN_QUAD_AREA_PX2:
            raise CalibrationValidationError(
                f"Image quadrilateral area ({area_px2:.2f} px^2) is below minimum {MIN_QUAD_AREA_PX2}."
            )
        poly_pts = tuple(c.image_point for c in correspondences)
    else:
        arr = np.asarray(img_pts, dtype=np.float32)
        hull = cv2.convexHull(arr, returnPoints=True).reshape(-1, 2)
        if len(hull) < 3:
            raise CalibrationValidationError("Multipoint image correspondences have degenerate convex hull.")
        hull_list = [(float(p[0]), float(p[1])) for p in hull]
        area_px2 = abs(_polygon_signed_area(hull_list))
        if area_px2 < MIN_QUAD_AREA_PX2:
            raise CalibrationValidationError(
                f"Multipoint convex hull area ({area_px2:.2f} px^2) is below minimum {MIN_QUAD_AREA_PX2}."
            )
        # Ensure at least one non-collinear subset of 4 points exists
        pln_arr = np.asarray(pln_pts, dtype=np.float32)
        pln_hull = cv2.convexHull(pln_arr, returnPoints=True).reshape(-1, 2)
        if len(pln_hull) < 3 or abs(_polygon_signed_area([(float(p[0]), float(p[1])) for p in pln_hull])) < 1e-8:
            raise CalibrationValidationError("Multipoint plane correspondences are collinear/degenerate.")
        signed_orientation = 1 if _polygon_signed_area(hull_list) > 0 else -1
        poly_pts = tuple(CanonicalImagePoint(u=p[0], v=p[1]) for p in hull_list)

    return ValidationReport(
        valid=True,
        method=method,
        calibration_state=calibration_state,
        point_count=n,
        signed_orientation=signed_orientation,
        image_polygon_px=poly_pts,
        quad_area_px2=area_px2,
    )


def _solve_homography_f64(src_pts: np.ndarray, dst_pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    H_cv, _mask = cv2.findHomography(src_pts, dst_pts, method=0)
    if H_cv is None or H_cv.shape != (3, 3) or not np.all(np.isfinite(H_cv)):
        raise HomographyStabilityError("cv2.findHomography failed to produce a finite 3x3 matrix.")

    # Exact float64 Hartley-normalized DLT SVD to avoid float32 precision loss (~1e-7)
    T_src = _hartley_normalization(src_pts)
    T_dst = _hartley_normalization(dst_pts)
    n = src_pts.shape[0]
    src_h = np.column_stack([src_pts, np.ones(n, dtype=np.float64)]) @ T_src.T
    dst_h = np.column_stack([dst_pts, np.ones(n, dtype=np.float64)]) @ T_dst.T

    A = np.zeros((2 * n, 9), dtype=np.float64)
    for i in range(n):
        u, v, _ = src_h[i]
        x, y, _ = dst_h[i]
        A[2 * i] = [0.0, 0.0, 0.0, -u, -v, -1.0, y * u, y * v, y]
        A[2 * i + 1] = [u, v, 1.0, 0.0, 0.0, 0.0, -x * u, -x * v, -x]

    _u_svd, _s_svd, vt_svd = np.linalg.svd(A)
    H_norm = vt_svd[-1].reshape(3, 3)
    H = np.linalg.inv(T_dst) @ H_norm @ T_src

    H = np.asarray(H, dtype=np.float64)
    det = float(np.linalg.det(H))
    if not math.isfinite(det) or abs(det) <= 1e-12:
        raise HomographyStabilityError(f"Homography is singular or near-singular (det={det:.3e}).")
    if abs(float(H[2, 2])) > 1e-12:
        H = H / float(H[2, 2])
    try:
        H_inv = np.linalg.inv(H)
    except np.linalg.LinAlgError as exc:
        raise HomographyStabilityError(f"Failed to invert homography: {exc}") from exc
    if not np.all(np.isfinite(H_inv)):
        raise HomographyStabilityError("Inverted homography contains non-finite entries.")
    return H, H_inv


@overload
def image_to_plane(
    H: np.ndarray,
    points: CanonicalImagePoint,
    *,
    unit: str = "meters",
) -> PlanePoint: ...


@overload
def image_to_plane(
    H: np.ndarray,
    points: Sequence[CanonicalImagePoint],
    *,
    unit: str = "meters",
) -> list[PlanePoint]: ...


def image_to_plane(
    H: np.ndarray,
    points: CanonicalImagePoint | Sequence[CanonicalImagePoint],
    *,
    unit: str = "meters",
) -> PlanePoint | list[PlanePoint]:
    """Project one or many canonical image points into 2D planar coordinates using float64 H."""
    H_f64 = np.asarray(H, dtype=np.float64)
    if H_f64.shape != (3, 3):
        raise HomographyStabilityError(f"Expected 3x3 homography, got {H_f64.shape}")

    single = isinstance(points, CanonicalImagePoint)
    pts_seq = [points] if single else list(points)
    if not pts_seq:
        return []

    hom = np.array([[p.u, p.v, 1.0] for p in pts_seq], dtype=np.float64).T  # (3, N)
    proj = H_f64 @ hom
    w = proj[2, :]
    if np.any(~np.isfinite(w)) or np.any(np.abs(w) <= 1e-9):
        raise HomographyStabilityError("Point projects onto or across the projective horizon (w ~ 0).")
    x = proj[0, :] / w
    y = proj[1, :] / w
    out = [PlanePoint(float(x[i]), float(y[i]), unit=unit) for i in range(len(pts_seq))]
    return out[0] if single else out


@overload
def plane_to_image(
    H_inv: np.ndarray,
    points: PlanePoint,
) -> CanonicalImagePoint: ...


@overload
def plane_to_image(
    H_inv: np.ndarray,
    points: Sequence[PlanePoint],
) -> list[CanonicalImagePoint]: ...


def plane_to_image(
    H_inv: np.ndarray,
    points: PlanePoint | Sequence[PlanePoint],
) -> CanonicalImagePoint | list[CanonicalImagePoint]:
    """Project one or many planar points back into canonical image coordinates using float64 H_inv."""
    H_f64 = np.asarray(H_inv, dtype=np.float64)
    if H_f64.shape != (3, 3):
        raise HomographyStabilityError(f"Expected 3x3 inverse homography, got {H_f64.shape}")

    single = isinstance(points, PlanePoint)
    pts_seq = [points] if single else list(points)
    if not pts_seq:
        return []

    hom = np.array([[p.x, p.y, 1.0] for p in pts_seq], dtype=np.float64).T
    proj = H_f64 @ hom
    w = proj[2, :]
    if np.any(~np.isfinite(w)) or np.any(np.abs(w) <= 1e-9):
        raise HomographyStabilityError("Planar point projects onto or across the inverse horizon (w ~ 0).")
    u = proj[0, :] / w
    v = proj[1, :] / w
    out = [CanonicalImagePoint(float(u[i]), float(v[i])) for i in range(len(pts_seq))]
    return out[0] if single else out


def is_point_in_supported_region(
    image_pt: CanonicalImagePoint,
    supported_polygon_px: Sequence[CanonicalImagePoint],
) -> bool:
    """Return True if image_pt lies inside or on the boundary of the supported polygon."""
    if len(supported_polygon_px) < 3:
        return False
    contour = np.array([[p.u, p.v] for p in supported_polygon_px], dtype=np.float32)
    res = cv2.pointPolygonTest(contour, (float(image_pt.u), float(image_pt.v)), False)
    return res >= 0.0


def evaluate_checkpoints(
    H: np.ndarray,
    checkpoints: Sequence[Correspondence],
    *,
    unit: str = "meters",
) -> CheckpointEvaluation:
    """Evaluate independent checkpoints separately from fitting correspondences."""
    if not checkpoints:
        return CheckpointEvaluation(
            checkpoint_count=0,
            per_point_errors=(),
            mean_error=None,
            max_error=None,
            rmse=None,
            independent_accuracy_established=False,
        )

    projected = image_to_plane(H, [c.image_point for c in checkpoints], unit=unit)
    errors = tuple(
        math.hypot(projected[i].x - checkpoints[i].plane_point.x, projected[i].y - checkpoints[i].plane_point.y)
        for i in range(len(checkpoints))
    )
    mean_err = float(sum(errors) / len(errors))
    max_err = float(max(errors))
    rmse = float(math.sqrt(sum(e * e for e in errors) / len(errors)))
    return CheckpointEvaluation(
        checkpoint_count=len(checkpoints),
        per_point_errors=errors,
        mean_error=mean_err,
        max_error=max_err,
        rmse=rmse,
        independent_accuracy_established=True,
    )


def estimate_homography(
    correspondences: Sequence[Correspondence],
    image_width: int,
    image_height: int,
    *,
    method: str = "four_point",
    calibration_state: str = "metric_calibrated",
    plane_width: float | None = None,
    plane_length: float | None = None,
    aspect_ratio: float | None = None,
    checkpoints: Sequence[Correspondence] = (),
) -> HomographySolution:
    """Estimate float64 homography, validate projective stability, and classify quality."""
    val = validate_correspondences(
        correspondences,
        image_width,
        image_height,
        method=method,
        calibration_state=calibration_state,
        plane_width=plane_width,
        plane_length=plane_length,
        aspect_ratio=aspect_ratio,
    )
    unit = "meters" if calibration_state == "metric_calibrated" else "relative"

    src_arr = np.array([[c.image_point.u, c.image_point.v] for c in correspondences], dtype=np.float64)
    dst_arr = np.array([[c.plane_point.x, c.plane_point.y] for c in correspondences], dtype=np.float64)

    H, H_inv = _solve_homography_f64(src_arr, dst_arr)

    # Scale-normalized Hartley condition number
    T_src = _hartley_normalization(src_arr)
    T_dst = _hartley_normalization(dst_arr)
    H_norm = T_dst @ H @ np.linalg.inv(T_src)
    norm_cond = float(np.linalg.cond(H_norm))
    if not math.isfinite(norm_cond) or norm_cond > MAX_NORMALIZED_CONDITION:
        raise HomographyStabilityError(
            f"Scale-normalized homography condition number {norm_cond:.2e} exceeds limit {MAX_NORMALIZED_CONDITION:.2e}."
        )

    # Inverse consistency & round-trip corner error
    inv_err = float(np.max(np.abs(H @ H_inv - np.eye(3, dtype=np.float64))))
    rt_errors: list[float] = []
    for pt in val.image_polygon_px:
        pln = image_to_plane(H, pt, unit=unit)
        back = plane_to_image(H_inv, pln)
        rt_errors.append(math.hypot(back.u - pt.u, back.v - pt.v))
    rt_err_px = float(max(rt_errors)) if rt_errors else 0.0

    # Projective denominator / horizon check across supported region vertices
    w_vals = [float(H[2, 0] * pt.u + H[2, 1] * pt.v + H[2, 2]) for pt in val.image_polygon_px]
    if any(not math.isfinite(w) or abs(w) <= 1e-9 for w in w_vals):
        raise HomographyStabilityError("Projective horizon touches supported image region (w ~ 0).")
    signs = {1 if w > 0 else -1 for w in w_vals}
    if len(signs) > 1:
        raise HomographyStabilityError("Projective horizon crosses through the supported image region (w sign change).")

    abs_w = [abs(w) for w in w_vals]
    min_w = float(min(abs_w))
    max_w = float(max(abs_w))
    denom_ratio = min_w / max_w if max_w > 1e-12 else 0.0
    if denom_ratio < MIN_DENOMINATOR_RATIO:
        raise HomographyStabilityError(
            f"Projective denominator ratio {denom_ratio:.2e} below safety floor {MIN_DENOMINATOR_RATIO:.2e}."
        )

    # Fitting residuals (explicitly not independent accuracy)
    fitted = image_to_plane(H, [c.image_point for c in correspondences], unit=unit)
    fit_errs = tuple(
        math.hypot(fitted[i].x - correspondences[i].plane_point.x, fitted[i].y - correspondences[i].plane_point.y)
        for i in range(len(correspondences))
    )
    fit_mean = float(sum(fit_errs) / len(fit_errs))
    fit_max = float(max(fit_errs))
    fit_rmse = float(math.sqrt(sum(e * e for e in fit_errs) / len(fit_errs)))

    # Leave-one-out residuals for multipoint (>= 5)
    loo_rmse: float | None = None
    if len(correspondences) >= 5:
        loo_sq: list[float] = []
        for skip in range(len(correspondences)):
            sub_src = np.delete(src_arr, skip, axis=0)
            sub_dst = np.delete(dst_arr, skip, axis=0)
            try:
                H_sub, _ = _solve_homography_f64(sub_src, sub_dst)
                pred_skip = image_to_plane(H_sub, correspondences[skip].image_point, unit=unit)
                err_skip = math.hypot(
                    pred_skip.x - correspondences[skip].plane_point.x,
                    pred_skip.y - correspondences[skip].plane_point.y,
                )
                loo_sq.append(err_skip * err_skip)
            except HomographyStabilityError:
                pass
        if loo_sq:
            loo_rmse = float(math.sqrt(sum(loo_sq) / len(loo_sq)))

    fitting_report = FittingResidualReport(
        per_point_errors=fit_errs,
        mean_error=fit_mean,
        max_error=fit_max,
        rmse=fit_rmse,
        loo_rmse=loo_rmse,
        is_independent_accuracy=False,
    )

    # +/- 1 px perturbation sensitivity at supported region corners
    max_shift = 0.0
    for pt in val.image_polygon_px:
        base_pln = image_to_plane(H, pt, unit=unit)
        for du, dv in (
            (DEFAULT_PERTURBATION_PX, 0.0),
            (-DEFAULT_PERTURBATION_PX, 0.0),
            (0.0, DEFAULT_PERTURBATION_PX),
            (0.0, -DEFAULT_PERTURBATION_PX),
        ):
            pert_u = min(float(image_width), max(0.0, pt.u + du))
            pert_v = min(float(image_height), max(0.0, pt.v + dv))
            pert_pln = image_to_plane(H, CanonicalImagePoint(pert_u, pert_v), unit=unit)
            max_shift = max(max_shift, math.hypot(pert_pln.x - base_pln.x, pert_pln.y - base_pln.y))

    ckpt_eval = evaluate_checkpoints(H, checkpoints, unit=unit)

    warnings: list[str] = []
    if norm_cond > WARN_NORMALIZED_CONDITION:
        warnings.append(f"High normalized homography condition number ({norm_cond:.1f}).")
    if denom_ratio < WARN_DENOMINATOR_RATIO:
        warnings.append(f"Strong perspective foreshortening near horizon (denominator_ratio={denom_ratio:.4f}).")
    if unit == "meters" and max_shift > WARN_PERTURBATION_SHIFT_M:
        warnings.append(f"High +/-1 px sensitivity ({max_shift:.3f} m).")
    if unit == "meters" and ckpt_eval.independent_accuracy_established:
        assert ckpt_eval.rmse is not None and ckpt_eval.max_error is not None
        if ckpt_eval.rmse > WARN_CHECKPOINT_RMSE_M or ckpt_eval.max_error > WARN_CHECKPOINT_MAX_M:
            warnings.append(
                f"Checkpoint error exceeds warning threshold (rmse={ckpt_eval.rmse:.3f} m, max={ckpt_eval.max_error:.3f} m)."
            )

    if warnings:
        quality_state = "warning"
    elif ckpt_eval.independent_accuracy_established:
        quality_state = "checkpoint_verified"
    else:
        quality_state = "unverified"

    return HomographySolution(
        H=H,
        H_inv=H_inv,
        method=method,
        calibration_state=calibration_state,
        unit=unit,
        signed_orientation=val.signed_orientation,
        supported_polygon_px=val.image_polygon_px,
        normalized_condition_number=norm_cond,
        inverse_consistency_error=inv_err,
        round_trip_corner_error_px=rt_err_px,
        min_denominator_w=min_w,
        max_denominator_w=max_w,
        denominator_ratio=denom_ratio,
        perturbation_max_shift=max_shift,
        fitting_residuals=fitting_report,
        checkpoint_evaluation=ckpt_eval,
        quality_state=quality_state,
        warnings=tuple(warnings),
    )
