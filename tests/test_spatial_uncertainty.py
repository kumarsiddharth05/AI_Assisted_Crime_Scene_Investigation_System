"""Offline tests for Module 3 Phase S5 (Correlated Monte Carlo Uncertainty Engine)."""

from __future__ import annotations

import pytest

from src.spatial.coordinates import (
    CanonicalImagePoint,
    Correspondence,
    PlanePoint,
    build_rectangular_plane_corners,
)
from src.spatial.uncertainty import (
    CalibratedPointSpec,
    UncertaintyConfig,
    simulate_distance_uncertainty,
    simulate_position_uncertainty,
)
from src.spatial.web_server import build_synthetic_demo_scene


def _specs_from_scene(exif_orientation: int = 1) -> tuple[CalibratedPointSpec, CalibratedPointSpec]:
    scene = build_synthetic_demo_scene(exif_orientation=exif_orientation)
    plane_corners = build_rectangular_plane_corners(
        scene.plane_width_m, scene.plane_length_m, unit="meters"
    )
    corrs = tuple(
        Correspondence(CanonicalImagePoint(u, v), plane_corners[i], label=f"C{i}")
        for i, (u, v) in enumerate(scene.corners_uv)
    )
    u1, v1 = scene.detections["d1"].anchor_uv
    u2, v2 = scene.detections["d2"].anchor_uv
    spec_a = CalibratedPointSpec(
        calibration_id="CAL1",
        photo_id="P1",
        image_width=scene.canonical_image.width,
        image_height=scene.canonical_image.height,
        method="four_point",
        plane_width_m=scene.plane_width_m,
        plane_length_m=scene.plane_length_m,
        control_correspondences=corrs,
        image_point=CanonicalImagePoint(u1, v1),
    )
    spec_b = CalibratedPointSpec(
        calibration_id="CAL1",
        photo_id="P1",
        image_width=scene.canonical_image.width,
        image_height=scene.canonical_image.height,
        method="four_point",
        plane_width_m=scene.plane_width_m,
        plane_length_m=scene.plane_length_m,
        control_correspondences=corrs,
        image_point=CanonicalImagePoint(u2, v2),
    )
    return spec_a, spec_b


def test_s5_uncertainty_fixed_seed_determinism_and_dimension_disclosure() -> None:
    spec_a, spec_b = _specs_from_scene()
    cfg_exact = UncertaintyConfig(n_samples=200, seed=123, click_error_px=2.0)

    r1 = simulate_distance_uncertainty(spec_a, spec_b, cfg_exact)
    r2 = simulate_distance_uncertainty(spec_a, spec_b, cfg_exact)
    assert r1.to_dict() == r2.to_dict()
    assert r1.reliability_state == "valid"
    assert r1.error_model["dimensions_assumed_exact"] is True
    assert r1.lower_p2_5 is not None and r1.upper_p97_5 is not None
    assert r1.lower_p2_5 <= r1.simulated_median <= r1.upper_p97_5

    cfg_dim = UncertaintyConfig(
        n_samples=200,
        seed=123,
        click_error_px=2.0,
        dimension_uncertainty_m=(0.15, 0.15),
    )
    r_dim = simulate_distance_uncertainty(spec_a, spec_b, cfg_dim)
    assert r_dim.error_model["dimensions_assumed_exact"] is False
    width_exact = r1.upper_p97_5 - r1.lower_p2_5
    width_dim = r_dim.upper_p97_5 - r_dim.lower_p2_5
    assert width_dim > width_exact


def test_s5_correlated_shared_calibration_tighter_than_independent() -> None:
    spec_a, _ = _specs_from_scene()
    # Two nearby points on the same calibration
    spec_near_a = CalibratedPointSpec(
        calibration_id="CAL1",
        photo_id=spec_a.photo_id,
        image_width=spec_a.image_width,
        image_height=spec_a.image_height,
        method=spec_a.method,
        plane_width_m=spec_a.plane_width_m,
        plane_length_m=spec_a.plane_length_m,
        control_correspondences=spec_a.control_correspondences,
        image_point=CanonicalImagePoint(spec_a.image_point.u, spec_a.image_point.v),
    )
    spec_near_b_same_cal = CalibratedPointSpec(
        calibration_id="CAL1",
        photo_id=spec_a.photo_id,
        image_width=spec_a.image_width,
        image_height=spec_a.image_height,
        method=spec_a.method,
        plane_width_m=spec_a.plane_width_m,
        plane_length_m=spec_a.plane_length_m,
        control_correspondences=spec_a.control_correspondences,
        image_point=CanonicalImagePoint(spec_a.image_point.u + 15.0, spec_a.image_point.v + 10.0),
    )
    spec_near_b_diff_cal = CalibratedPointSpec(
        calibration_id="CAL2",
        photo_id=spec_a.photo_id,
        image_width=spec_a.image_width,
        image_height=spec_a.image_height,
        method=spec_a.method,
        plane_width_m=spec_a.plane_width_m,
        plane_length_m=spec_a.plane_length_m,
        control_correspondences=spec_a.control_correspondences,
        image_point=CanonicalImagePoint(spec_a.image_point.u + 15.0, spec_a.image_point.v + 10.0),
    )

    cfg = UncertaintyConfig(n_samples=300, seed=77, click_error_px=4.0)
    res_corr = simulate_distance_uncertainty(spec_near_a, spec_near_b_same_cal, cfg)
    res_indep = simulate_distance_uncertainty(spec_near_a, spec_near_b_diff_cal, cfg)

    assert res_corr.correlated_shared_calibration is True
    assert res_indep.correlated_shared_calibration is False
    width_corr = res_corr.upper_p97_5 - res_corr.lower_p2_5
    width_indep = res_indep.upper_p97_5 - res_indep.lower_p2_5
    assert width_corr < width_indep


def test_s5_degenerate_sample_rejection_and_no_top_up_invariant() -> None:
    # Very small / tight quad with large click_error_px causes frequent quad/horizon rejections
    corrs = (
        Correspondence(CanonicalImagePoint(100.0, 100.0), PlanePoint(0.0, 0.0)),
        Correspondence(CanonicalImagePoint(116.0, 100.0), PlanePoint(4.0, 0.0)),
        Correspondence(CanonicalImagePoint(116.0, 116.0), PlanePoint(4.0, 3.0)),
        Correspondence(CanonicalImagePoint(100.0, 116.0), PlanePoint(0.0, 3.0)),
    )
    spec = CalibratedPointSpec(
        calibration_id="CAL_TINY",
        photo_id="P1",
        image_width=640,
        image_height=480,
        method="four_point",
        plane_width_m=4.0,
        plane_length_m=3.0,
        control_correspondences=corrs,
        image_point=CanonicalImagePoint(108.0, 108.0),
    )
    cfg = UncertaintyConfig(
        n_samples=120,
        seed=9,
        click_error_px=12.0,
        warn_rejection_rate=0.05,
        unavailable_rejection_rate=0.25,
    )
    res = simulate_position_uncertainty(spec, cfg)
    assert res.total_samples == 120
    assert res.valid_samples + res.rejected_samples == 120
    assert res.rejected_samples > 0
    assert sum(res.rejection_reasons.values()) == res.rejected_samples
    if res.rejection_rate >= 0.25:
        assert res.reliability_state == "unavailable"
        assert res.x_p2_5 is None and res.x_p97_5 is None
        assert res.visualization_mode == "unavailable"
    else:
        assert res.reliability_state in ("warning", "valid")


def test_s5_position_uncertainty_ellipse_vs_sampled_region_fallback() -> None:
    # Well-conditioned case -> covariance_ellipse with is_approximate_covariance_ellipse=True
    spec_a, _ = _specs_from_scene()
    res_good = simulate_position_uncertainty(
        spec_a, UncertaintyConfig(n_samples=300, seed=42, click_error_px=1.5)
    )
    assert res_good.reliability_state == "valid"
    assert res_good.visualization_mode == "covariance_ellipse"
    assert res_good.ellipse_params is not None
    assert res_good.ellipse_params["is_approximate_covariance_ellipse"] is True

    # Strongly perspective-skewed calibration near horizon -> nonlinear / skewed -> sampled_region fallback
    skew_corrs = (
        Correspondence(CanonicalImagePoint(300.0, 100.0), PlanePoint(0.0, 0.0)),
        Correspondence(CanonicalImagePoint(340.0, 100.0), PlanePoint(4.0, 0.0)),
        Correspondence(CanonicalImagePoint(600.0, 460.0), PlanePoint(4.0, 3.0)),
        Correspondence(CanonicalImagePoint(40.0, 460.0), PlanePoint(0.0, 3.0)),
        Correspondence(CanonicalImagePoint(320.0, 170.0), PlanePoint(2.0, 1.5)),
    )
    spec_skew = CalibratedPointSpec(
        calibration_id="CAL_SKEW",
        photo_id="P1",
        image_width=640,
        image_height=480,
        method="multipoint",
        plane_width_m=4.0,
        plane_length_m=3.0,
        control_correspondences=skew_corrs,
        image_point=CanonicalImagePoint(320.0, 108.0),
    )
    res_skew = simulate_position_uncertainty(
        spec_skew,
        UncertaintyConfig(
            n_samples=400,
            seed=17,
            distribution="normal",
            click_error_px=8.0,
            unavailable_rejection_rate=0.80,
        ),
    )
    assert res_skew.reliability_state in ("valid", "warning")
    assert res_skew.visualization_mode == "sampled_region"
    assert res_skew.ellipse_params is None
