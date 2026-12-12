"""Offline tests for Module 3 Phase S9 (Independent Synthetic Evaluation)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from src.spatial.evaluation import (
    DEFAULT_SPATIAL_ACCEPTANCE_FIXTURES_PATH,
    build_camera_looking_at_plane,
    run_acceptance_evaluation,
    run_boundary_evaluation,
    run_synthetic_math_evaluation,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_s9_pinhole_camera_and_synthetic_math_invariants() -> None:
    cam_ideal = build_camera_looking_at_plane(4.0, 3.0, 30.0, 20.0, 6.5, 1280, 720, k1=0.0)
    cam_dist = build_camera_looking_at_plane(4.0, 3.0, 30.0, 20.0, 6.5, 1280, 720, k1=-0.15)
    uv_ideal = cam_ideal.project_plane_point(0.2, 0.2)
    uv_dist = cam_dist.project_plane_point(0.2, 0.2)
    assert (uv_ideal.u, uv_ideal.v) != (uv_dist.u, uv_dist.v)

    math_res = run_synthetic_math_evaluation()
    assert math_res["passed"] is True
    assert math_res["checks"]["projective_recovery_err_m"] < 1e-6
    assert math_res["checks"]["cross_ratio_abs_diff"] < 1e-6


def test_s9_acceptance_evaluation_passes_and_separates_distortion() -> None:
    report = run_acceptance_evaluation()
    assert report.passed is True, f"Acceptance failures: {report.failures}"
    assert report.all_8_exif_passed is True
    assert report.hard_invariants["invalid_geometry_detection_rate"] == 1.0
    assert report.hard_invariants["unscaled_metric_leaks"] == 0
    assert report.hard_invariants["cross_plane_violations"] == 0
    assert report.hard_invariants["unconfirmed_exports"] == 0
    assert report.hard_invariants["stale_exports"] == 0
    assert report.hard_invariants["original_photo_modifications"] == 0
    assert "uncertainty_coverage_matched" in report.metrics
    assert "uncertainty_coverage_distorted" in report.metrics
    assert len(report.benchmarks_ms) == 7


def test_s9_negative_failure_path_exits_nonzero(tmp_path: Path) -> None:
    data = json.loads(DEFAULT_SPATIAL_ACCEPTANCE_FIXTURES_PATH.read_text(encoding="utf-8"))
    data["acceptance_criteria"]["empirical_targets"]["ideal_position_rmse_m_max"] = -1.0
    bad_path = tmp_path / "bad_acceptance.json"
    bad_path.write_text(json.dumps(data), encoding="utf-8")

    bad_report = run_acceptance_evaluation(fixture_path=bad_path)
    assert bad_report.passed is False
    assert len(bad_report.failures) >= 1

    proc = subprocess.run(
        [sys.executable, "-B", "scripts/evaluate_spatial_mapping.py", "--mode", "acceptance", "--fixtures", str(bad_path), "--no-write"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 1


def test_s9_cli_modes_no_write() -> None:
    for args in (
        ["--help"],
        ["--mode", "synthetic", "--no-write"],
        ["--mode", "sweep", "--no-write"],
        ["--mode", "acceptance", "--no-write"],
    ):
        proc = subprocess.run(
            [sys.executable, "-B", "scripts/evaluate_spatial_mapping.py", *args],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert proc.returncode == 0, f"CLI {args} failed: {proc.stderr}\n{proc.stdout}"


def test_s9_boundary_evaluation_and_cli_no_write() -> None:
    res = run_boundary_evaluation(seed=2002)
    assert res["mode"] == "boundary"
    assert res["passed"] is True
    assert res["summary"]["calibration_rejections"] >= 1
    assert res["summary"]["calibration_warnings"] >= 1
    assert set(res["summary"]["mc_states_observed"]) >= {"valid", "warning", "unavailable"}
    unavail = [s for s in res["scenarios"] if s.get("reliability_state") == "unavailable"]
    assert unavail and all(s["lower_p2_5"] is None and s["upper_p97_5"] is None for s in unavail)

    proc = subprocess.run(
        [sys.executable, "-B", "scripts/evaluate_spatial_mapping.py", "--mode", "boundary", "--no-write"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, f"CLI boundary failed: {proc.stderr}\n{proc.stdout}"
