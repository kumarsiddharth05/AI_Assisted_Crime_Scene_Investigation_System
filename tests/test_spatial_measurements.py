"""Offline tests for Module 3 Phase S5 (Deterministic Planar Measurements & Persistence)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from src.case_context import CaseContextService, VisualPersistenceBridge
from src.persistence import InvestigationWorkspace
from src.spatial.coordinates import (
    CanonicalImagePoint,
    Correspondence,
    PlanePoint,
    build_rectangular_plane_corners,
)
from src.spatial.exceptions import CalibrationValidationError
from src.spatial.measurements import (
    UNMODELLED_ERROR_LIMITATIONS,
    MetricPositionInput,
    compute_landmark_distance,
    compute_pairwise_measurement,
    describe_plane_axis_direction,
)
from src.spatial.service import SpatialMappingService
from src.spatial.web_server import build_synthetic_demo_scene
from src.yolo import StubDetectorBackend


def _make_metric_pos(
    *,
    pos_id: str = "POS1",
    pos_rev: str = "POS1.R1",
    ev_id: str = "evidence.E1",
    photo_id: str = "P1",
    plane_id: str = "PL1",
    plane_rev: str = "PL1.R1",
    cal_id: str = "CAL1",
    cal_rev: str = "CAL1.R1",
    x: float = 1.0,
    y: float = 2.0,
    unit: str = "meters",
    cal_state: str = "metric_calibrated",
    is_confirmed: bool = True,
    is_current: bool = True,
    is_off_plane: bool = False,
    in_supported_region: bool = True,
) -> MetricPositionInput:
    return MetricPositionInput(
        position_id=pos_id,
        position_revision_id=pos_rev,
        evidence_id=ev_id,
        photo_id=photo_id,
        plane_id=plane_id,
        plane_revision_id=plane_rev,
        calibration_id=cal_id,
        calibration_revision_id=cal_rev,
        plane_point=PlanePoint(x, y, unit=unit),
        calibration_state=cal_state,
        is_confirmed=is_confirmed,
        is_current=is_current,
        is_off_plane=is_off_plane,
        in_supported_region=in_supported_region,
    )


def _corrs_from_scene(scene) -> list[Correspondence]:
    plane_corners = build_rectangular_plane_corners(
        scene.plane_width_m, scene.plane_length_m, unit="meters"
    )
    return [
        Correspondence(CanonicalImagePoint(u, v), plane_corners[i], label=f"C{i}")
        for i, (u, v) in enumerate(scene.corners_uv)
    ]


def test_s5_pairwise_landmark_cross_photo_and_axis_directions() -> None:
    p_a = _make_metric_pos(pos_id="POS1", pos_rev="POS1.R1", x=1.0, y=1.0)
    p_b = _make_metric_pos(pos_id="POS2", pos_rev="POS2.R1", photo_id="P2", cal_id="CAL2", cal_rev="CAL2.R1", x=4.0, y=5.0)

    pw = compute_pairwise_measurement(p_a, p_b, measurement_type="cross_photo_discrepancy")
    assert pw.distance_m == pytest.approx(5.0)
    assert pw.dx_m == pytest.approx(3.0)
    assert pw.dy_m == pytest.approx(4.0)
    assert pw.angle_deg == pytest.approx(53.13010235415598)
    assert pw.axis_direction_label == "+X/+Y (right-down)"
    assert pw.measurement_type == "cross_photo_discrepancy"
    assert pw.unit == "meters"
    assert len(pw.limitations) == len(UNMODELLED_ERROR_LIMITATIONS) == 8

    for word in ("north", "south", "east", "west"):
        assert word not in pw.axis_direction_label.lower()

    assert describe_plane_axis_direction(0.0, 0.0) == "coincident"
    assert describe_plane_axis_direction(-2.0, 0.0) == "-X (left)"
    assert describe_plane_axis_direction(0.0, -1.5) == "-Y (up)"

    lm = compute_landmark_distance(p_a, (1.0, 4.0), "Doorframe")
    assert lm.distance_m == pytest.approx(3.0)
    assert lm.dx_m == pytest.approx(0.0)
    assert lm.dy_m == pytest.approx(3.0)
    assert lm.axis_direction_label == "+Y (down)"
    assert lm.landmark_label == "Doorframe"


def test_s5_rejects_unscaled_uncalibrated_stale_off_plane_and_cross_plane() -> None:
    valid = _make_metric_pos()
    invalid_cases = [
        _make_metric_pos(cal_state="rectified_unscaled", unit="relative"),
        _make_metric_pos(cal_state="uncalibrated", unit="relative"),
        _make_metric_pos(is_confirmed=False),
        _make_metric_pos(is_current=False),
        _make_metric_pos(is_off_plane=True),
        _make_metric_pos(in_supported_region=False),
        _make_metric_pos(plane_id="PL2", plane_rev="PL2.R1"),
        _make_metric_pos(plane_rev="PL1.R2"),
    ]
    for bad in invalid_cases:
        with pytest.raises(CalibrationValidationError):
            compute_pairwise_measurement(valid, bad)


def test_s5_service_measurement_persistence_and_read_time_staleness(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    scene = build_synthetic_demo_scene(exif_orientation=1)
    img_path = tmp_path / "p1.png"
    img_path.write_bytes(scene.png_bytes)

    with InvestigationWorkspace(ws_root) as ws:
        ctx_svc = CaseContextService(ws)
        ctx_svc.create_case("C-S5-MEAS", "S5 Measurement Persistence")
        bridge = VisualPersistenceBridge(ws, ctx_svc)
        yolo_svc = bridge.create_detection_service(StubDetectorBackend())
        photo = yolo_svc.register_photo("C-S5-MEAS", img_path, room="study")
        ev1, _ = yolo_svc.create_manual_evidence("C-S5-MEAS", label="Knife", photo_refs=[photo.ref])
        ev2, _ = yolo_svc.create_manual_evidence("C-S5-MEAS", label="Casing", photo_refs=[photo.ref])

        sp = SpatialMappingService(ws)
        plane, _ = sp.create_plane(
            "C-S5-MEAS",
            name="Study Floor",
            room="study",
            width_m=scene.plane_width_m,
            length_m=scene.plane_length_m,
            confirm=True,
        )
        corrs = _corrs_from_scene(scene)
        cal, cal_r1 = sp.create_calibration_draft(
            "C-S5-MEAS", photo_id=photo.photo_id, plane_id=plane.plane_id, correspondences=corrs
        )
        cal_conf, _ = sp.confirm_calibration_revision(
            "C-S5-MEAS", cal_r1.calibration_revision_id, pixels_per_unit=100.0
        )

        u1, v1 = scene.detections["d1"].anchor_uv
        u2, v2 = scene.detections["d2"].anchor_uv
        _, p1_draft = sp.create_position_draft(
            "C-S5-MEAS",
            evidence_id=ev1.ref,
            calibration_revision_id=cal_conf.calibration_revision_id,
            image_u=u1,
            image_v=v1,
        )
        p1_conf = sp.confirm_position_revision("C-S5-MEAS", p1_draft.position_revision_id)

        _, p2_draft = sp.create_position_draft(
            "C-S5-MEAS",
            evidence_id=ev2.ref,
            calibration_revision_id=cal_conf.calibration_revision_id,
            image_u=u2,
            image_v=v2,
        )
        p2_conf = sp.confirm_position_revision("C-S5-MEAS", p2_draft.position_revision_id)

        pw_res = sp.measure_positions(
            "C-S5-MEAS",
            p1_conf.position_revision_id,
            p2_conf.position_revision_id,
            include_uncertainty=True,
        )
        assert pw_res["persisted_record"] is not None
        meas_id = pw_res["persisted_record"].measurement_id
        assert pw_res["uncertainty"].correlated_shared_calibration is True
        assert sp.evaluate_measurement_status("C-S5-MEAS", meas_id).is_current is True

        lm_res = sp.measure_position_to_landmark(
            "C-S5-MEAS",
            p1_conf.position_revision_id,
            (0.0, 0.0),
            "Origin Corner",
            include_uncertainty=True,
        )
        assert lm_res["persisted_record"].measurement_type == "reference_point_distance"
        assert sp.evaluate_measurement_status(
            "C-S5-MEAS", lm_res["persisted_record"].measurement_id
        ).is_current is True

        # Superseding calibration makes dependent measurements stale at read time
        _, cal_r2 = sp.create_calibration_draft(
            "C-S5-MEAS",
            photo_id=photo.photo_id,
            plane_id=plane.plane_id,
            correspondences=corrs,
            calibration_id=cal.calibration_id,
        )
        sp.confirm_calibration_revision("C-S5-MEAS", cal_r2.calibration_revision_id, pixels_per_unit=100.0)
        assert sp.evaluate_measurement_status("C-S5-MEAS", meas_id).is_current is False


def test_s5_module_isolation_zero_forbidden_imports() -> None:
    forbidden_roots = {"sqlite3", "scipy", "src.persistence", "src.yolo", "src.llm", "src.analysis"}
    for rel in ("src/spatial/measurements.py", "src/spatial/uncertainty.py"):
        tree = ast.parse(Path(rel).read_text(encoding="utf-8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
        for mod in imported:
            for forb in forbidden_roots:
                assert not (mod == forb or mod.startswith(forb + ".")), f"{rel} imports forbidden module {mod}"
