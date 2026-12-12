"""Offline unit tests for Module 3 Phase S1 geometry, validation, stability, and EXIF loading."""

from __future__ import annotations

import ast
import io
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.spatial.coordinates import (
    CanonicalImagePoint,
    Correspondence,
    PlanePoint,
    build_rectangular_plane_corners,
    canonical_to_pixel_index,
    load_canonical_image,
    pixel_index_to_canonical_center,
)
from src.spatial.exceptions import (
    CalibrationValidationError,
    CoordinateError,
    HomographyStabilityError,
)
from src.spatial.geometry import (
    estimate_homography,
    image_to_plane,
    is_point_in_supported_region,
    plane_to_image,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _project_true(H_true: np.ndarray, u: float, v: float) -> PlanePoint:
    vec = H_true @ np.array([u, v, 1.0], dtype=np.float64)
    return PlanePoint(float(vec[0] / vec[2]), float(vec[1] / vec[2]), unit="meters")


def _make_corrs_from_H(
    H_true: np.ndarray,
    uv_pts: list[tuple[float, float]],
    *,
    unit: str = "meters",
) -> list[Correspondence]:
    out: list[Correspondence] = []
    for idx, (u, v) in enumerate(uv_pts):
        pt = _project_true(H_true, u, v)
        out.append(
            Correspondence(
                image_point=CanonicalImagePoint(u, v),
                plane_point=PlanePoint(pt.x, pt.y, unit=unit),
                label=f"P{idx}",
            )
        )
    return out


def test_s1_pixel_edge_center_conversions_and_bounds() -> None:
    pt = pixel_index_to_canonical_center(10, 20)
    assert pt == CanonicalImagePoint(10.5, 20.5)
    assert canonical_to_pixel_index(pt, 100, 100) == (10, 20)
    assert canonical_to_pixel_index(CanonicalImagePoint(99.9, 99.9), 100, 100) == (99, 99)

    with pytest.raises(CoordinateError):
        pixel_index_to_canonical_center(-1, 0)
    with pytest.raises(CoordinateError):
        canonical_to_pixel_index(CanonicalImagePoint(100.0, 50.0), 100, 100)
    with pytest.raises(CoordinateError):
        CanonicalImagePoint(float("nan"), 1.0)
    with pytest.raises(CoordinateError):
        PlanePoint(1.0, 2.0, unit="feet")


def test_s1_exact_homography_families_cross_ratio_and_scale_invariance() -> None:
    # Identity, translation, rotation, affine, and general projective homographies
    theta = math.radians(27.0)
    families = [
        np.eye(3, dtype=np.float64),
        np.array([[1.0, 0.0, -50.0], [0.0, 1.0, 25.0], [0.0, 0.0, 1.0]], dtype=np.float64),
        np.array(
            [
                [math.cos(theta) * 0.01, -math.sin(theta) * 0.01, 1.2],
                [math.sin(theta) * 0.01, math.cos(theta) * 0.01, 0.5],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        ),
        np.array([[0.008, 0.002, -0.4], [-0.001, 0.009, 0.3], [0.0, 0.0, 1.0]], dtype=np.float64),
        np.array([[0.008, 0.0015, 0.1], [-0.001, 0.009, 0.2], [0.00025, 0.0004, 1.0]], dtype=np.float64),
    ]
    uv_quad = [(120.25, 100.5), (840.75, 140.25), (900.5, 680.75), (80.0, 620.0)]

    for H_true in families:
        corrs = _make_corrs_from_H(H_true, uv_quad)
        sol = estimate_homography(
            corrs, 1000, 800, method="four_point", calibration_state="metric_calibrated", plane_width=4.0, plane_length=3.0
        )
        assert sol.H.dtype == np.float64
        assert sol.H_inv.dtype == np.float64
        assert sol.inverse_consistency_error < 1e-10
        assert sol.round_trip_corner_error_px < 1e-9
        assert sol.fitting_residuals.is_independent_accuracy is False
        assert sol.checkpoint_evaluation.independent_accuracy_established is False
        assert sol.quality_state in ("unverified", "warning")

        # Known-point recovery (< 1e-9) including sub-pixel fractional point
        test_uv = (412.375, 333.625)
        expected = _project_true(H_true, *test_uv)
        got = image_to_plane(sol.H, CanonicalImagePoint(*test_uv))
        assert math.hypot(got.x - expected.x, got.y - expected.y) < 1e-9

        # Forward/inverse round-trip
        back = plane_to_image(sol.H_inv, got)
        assert math.hypot(back.u - test_uv[0], back.v - test_uv[1]) < 1e-8

        # Homogeneous scale invariance (k * H)
        scaled_pt = image_to_plane(sol.H * -7.5, CanonicalImagePoint(*test_uv))
        assert math.hypot(scaled_pt.x - got.x, scaled_pt.y - got.y) < 1e-11

    # Collinearity & 4-point projective cross-ratio invariance on the general projective H
    H_proj = families[-1]
    sol_proj = estimate_homography(
        _make_corrs_from_H(H_proj, uv_quad),
        1000,
        800,
        plane_width=4.0,
        plane_length=3.0,
    )
    # Four collinear image points along a line
    line_pts = [CanonicalImagePoint(150.0 + t * 140.0, 200.0 + t * 90.0) for t in (0.0, 0.25, 0.65, 1.0)]
    pln_pts = image_to_plane(sol_proj.H, line_pts)

    # Collinearity preserved in plane space
    v01 = (pln_pts[1].x - pln_pts[0].x, pln_pts[1].y - pln_pts[0].y)
    v03 = (pln_pts[3].x - pln_pts[0].x, pln_pts[3].y - pln_pts[0].y)
    assert abs(v01[0] * v03[1] - v01[1] * v03[0]) < 1e-9

    # Cross-ratio (AC * BD) / (BC * AD) preserved
    def _dist_img(a: CanonicalImagePoint, b: CanonicalImagePoint) -> float:
        return math.hypot(a.u - b.u, a.v - b.v)

    def _dist_pln(a: PlanePoint, b: PlanePoint) -> float:
        return math.hypot(a.x - b.x, a.y - b.y)

    cr_img = (_dist_img(line_pts[0], line_pts[2]) * _dist_img(line_pts[1], line_pts[3])) / (
        _dist_img(line_pts[1], line_pts[2]) * _dist_img(line_pts[0], line_pts[3])
    )
    cr_pln = (_dist_pln(pln_pts[0], pln_pts[2]) * _dist_pln(pln_pts[1], pln_pts[3])) / (
        _dist_pln(pln_pts[1], pln_pts[2]) * _dist_pln(pln_pts[0], pln_pts[3])
    )
    assert abs(cr_img - cr_pln) < 1e-9

    # Planar distance recovery & region inclusion
    p_a = PlanePoint(1.0, 1.0)
    p_b = PlanePoint(2.5, 3.0)
    img_ab = plane_to_image(sol_proj.H_inv, [p_a, p_b])
    rec_ab = image_to_plane(sol_proj.H, img_ab)
    assert abs(math.hypot(rec_ab[1].x - rec_ab[0].x, rec_ab[1].y - rec_ab[0].y) - 2.5) < 1e-9
    assert is_point_in_supported_region(CanonicalImagePoint(450.0, 350.0), sol_proj.supported_polygon_px) is True
    assert is_point_in_supported_region(CanonicalImagePoint(10.0, 10.0), sol_proj.supported_polygon_px) is False


def test_s1_invalid_correspondences_horizon_and_ill_conditioning_rejected() -> None:
    corners = build_rectangular_plane_corners(4.0, 3.0)
    valid_uv = [(100.0, 100.0), (900.0, 100.0), (900.0, 700.0), (100.0, 700.0)]
    valid_corrs = [Correspondence(CanonicalImagePoint(*u), p) for u, p in zip(valid_uv, corners)]

    # < 4 points
    with pytest.raises(CalibrationValidationError):
        estimate_homography(valid_corrs[:3], 1000, 800, plane_width=4.0, plane_length=3.0)

    # Out-of-bounds image coordinate
    oob = [Correspondence(CanonicalImagePoint(1001.0, 100.0), corners[0]), *valid_corrs[1:]]
    with pytest.raises(CalibrationValidationError):
        estimate_homography(oob, 1000, 800, plane_width=4.0, plane_length=3.0)

    # Duplicate image point
    dup = [valid_corrs[0], Correspondence(CanonicalImagePoint(100.5, 100.5), corners[1]), *valid_corrs[2:]]
    with pytest.raises(CalibrationValidationError):
        estimate_homography(dup, 1000, 800, plane_width=4.0, plane_length=3.0)

    # Collinear triple in image space
    collinear = [
        Correspondence(CanonicalImagePoint(100.0, 100.0), corners[0]),
        Correspondence(CanonicalImagePoint(500.0, 100.0), corners[1]),
        Correspondence(CanonicalImagePoint(900.0, 100.0), corners[2]),
        Correspondence(CanonicalImagePoint(100.0, 700.0), corners[3]),
    ]
    with pytest.raises(CalibrationValidationError):
        estimate_homography(collinear, 1000, 800, plane_width=4.0, plane_length=3.0)

    # Bowtie / self-intersecting quad
    bowtie = [
        Correspondence(CanonicalImagePoint(100.0, 100.0), corners[0]),
        Correspondence(CanonicalImagePoint(900.0, 700.0), corners[1]),
        Correspondence(CanonicalImagePoint(900.0, 100.0), corners[2]),
        Correspondence(CanonicalImagePoint(100.0, 700.0), corners[3]),
    ]
    with pytest.raises(CalibrationValidationError):
        estimate_homography(bowtie, 1000, 800, plane_width=4.0, plane_length=3.0)

    # Concave quad
    concave = [
        Correspondence(CanonicalImagePoint(100.0, 100.0), corners[0]),
        Correspondence(CanonicalImagePoint(900.0, 100.0), corners[1]),
        Correspondence(CanonicalImagePoint(350.0, 300.0), corners[2]),
        Correspondence(CanonicalImagePoint(100.0, 700.0), corners[3]),
    ]
    with pytest.raises(CalibrationValidationError):
        estimate_homography(concave, 1000, 800, plane_width=4.0, plane_length=3.0)

    # Invalid physical dimensions & rectified_unscaled without aspect_ratio
    with pytest.raises(CalibrationValidationError):
        estimate_homography(valid_corrs, 1000, 800, plane_width=-1.0, plane_length=3.0)
    unscaled_corners = build_rectangular_plane_corners(1.0, 1.0, unit="relative")
    unscaled_corrs = [Correspondence(CanonicalImagePoint(*u), p) for u, p in zip(valid_uv, unscaled_corners)]
    with pytest.raises(CalibrationValidationError):
        estimate_homography(unscaled_corrs, 1000, 800, calibration_state="rectified_unscaled", aspect_ratio=None)

    # Projective horizon crossing (w sign change) & extreme denominator ratio rejected with HomographyStabilityError
    H_horizon = np.array([[0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [0.005, 0.0, -2.5]], dtype=np.float64)
    with pytest.raises(HomographyStabilityError):
        image_to_plane(H_horizon, CanonicalImagePoint(500.0, 400.0))

    # Extreme foreshortening / denominator_ratio < MIN_DENOMINATOR_RATIO (convex in both spaces, w positive)
    ext_uv = [(1998.95, 100.0), (2001.05, 100.0), (3500.0, 2900.0), (500.0, 2900.0)]
    ext_corrs = [Correspondence(CanonicalImagePoint(*u), p) for u, p in zip(ext_uv, corners)]
    with pytest.raises(HomographyStabilityError):
        estimate_homography(ext_corrs, 4000, 3000, plane_width=4.0, plane_length=3.0)


def test_s1_multipoint_loo_and_independent_checkpoint_classification() -> None:
    H_true = np.array([[0.006, 0.001, -0.2], [-0.0005, 0.007, 0.1], [0.0001, 0.00015, 1.0]], dtype=np.float64)
    uv_6 = [(120.0, 110.0), (860.0, 130.0), (890.0, 670.0), (110.0, 640.0), (480.0, 260.0), (520.0, 500.0)]
    corrs_6 = _make_corrs_from_H(H_true, uv_6)

    # Clean 6-point calibration with 2 exact checkpoints -> checkpoint_verified
    ckpts_good = _make_corrs_from_H(H_true, [(300.0, 300.0), (700.0, 450.0)])
    sol_ok = estimate_homography(
        corrs_6,
        1000,
        800,
        method="multipoint",
        calibration_state="metric_calibrated",
        plane_width=4.0,
        plane_length=3.0,
        checkpoints=ckpts_good,
    )
    assert sol_ok.fitting_residuals.is_independent_accuracy is False
    assert sol_ok.fitting_residuals.loo_rmse is not None and sol_ok.fitting_residuals.loo_rmse < 1e-8
    assert sol_ok.checkpoint_evaluation.independent_accuracy_established is True
    assert sol_ok.checkpoint_evaluation.rmse is not None and sol_ok.checkpoint_evaluation.rmse < 1e-8
    assert sol_ok.quality_state == "checkpoint_verified"

    # Large checkpoint error -> warning (never certified!)
    bad_ckpt = [
        Correspondence(
            CanonicalImagePoint(300.0, 300.0),
            PlanePoint(ckpts_good[0].plane_point.x + 0.5, ckpts_good[0].plane_point.y, unit="meters"),
        )
    ]
    sol_warn = estimate_homography(
        corrs_6,
        1000,
        800,
        method="multipoint",
        calibration_state="metric_calibrated",
        plane_width=4.0,
        plane_length=3.0,
        checkpoints=bad_ckpt,
    )
    assert sol_warn.quality_state == "warning"
    assert sol_warn.checkpoint_evaluation.max_error == pytest.approx(0.5, abs=1e-6)


def test_s1_load_canonical_image_all_8_exif_orientations() -> None:
    arr = np.full((80, 120, 3), 128, dtype=np.uint8)
    arr[0:20, 0:20] = [255, 0, 0]      # TL Red
    arr[0:20, 100:120] = [0, 255, 0]   # TR Green
    arr[60:80, 100:120] = [0, 0, 255]  # BR Blue
    arr[60:80, 0:20] = [255, 255, 0]   # BL Yellow
    base = Image.fromarray(arr, mode="RGB")

    expected_dims = {1: (120, 80), 2: (120, 80), 3: (120, 80), 4: (120, 80), 5: (80, 120), 6: (80, 120), 7: (80, 120), 8: (80, 120)}
    for tag in range(1, 9):
        exif = base.getexif()
        exif[0x0112] = tag
        buf = io.BytesIO()
        base.save(buf, format="JPEG", quality=98, exif=exif.tobytes())
        canon = load_canonical_image(buf.getvalue())
        assert canon.exif_orientation == tag
        assert (canon.raw_width, canon.raw_height) == (120, 80)
        assert (canon.width, canon.height) == expected_dims[tag]
        assert canon.rgb.shape == (expected_dims[tag][1], expected_dims[tag][0], 3)


def test_s1_spatial_core_module_isolation() -> None:
    forbidden = ("sqlite3", "src.persistence", "src.yolo", "src.case_context", "src.llm", "src.analysis")
    for name in ("coordinates.py", "geometry.py", "rectification.py"):
        tree = ast.parse((REPO_ROOT / "src" / "spatial" / name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not any(alias.name.startswith(f) for f in forbidden), f"{name} imported {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not any(node.module.startswith(f) for f in forbidden), f"{name} imported {node.module}"
