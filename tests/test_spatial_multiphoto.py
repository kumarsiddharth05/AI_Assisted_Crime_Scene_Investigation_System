"""Offline tests for Module 3 Phase S6 (Multiple Photographs & Shared Coordinate Systems)."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.case_context import CaseContextService, VisualPersistenceBridge
from src.persistence import InvestigationWorkspace
from src.spatial.coordinates import (
    CanonicalImagePoint,
    Correspondence,
    PlanePoint,
    build_rectangular_plane_corners,
)
from src.spatial.exceptions import CalibrationValidationError, SpatialPersistenceError
from src.spatial.geometry import estimate_homography, plane_to_image
from src.spatial.multiphoto import (
    CROSS_PHOTO_NON_ADJUDICATION_NOTICE,
    CROSS_PHOTO_POSSIBLE_EXPLANATIONS,
)
from src.spatial.service import SpatialMappingService
from src.spatial.uncertainty import UncertaintyConfig
from src.yolo import StubDetectorBackend


def _make_camera_png(width: int, height: int, seed_val: int) -> bytes:
    rng = np.random.default_rng(seed_val)
    arr = rng.integers(30, 220, size=(height, width, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _build_view_correspondences(
    corners_uv: tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]],
    plane_width_m: float,
    plane_length_m: float,
) -> tuple[Correspondence, ...]:
    plane_corners = build_rectangular_plane_corners(plane_width_m, plane_length_m, unit="meters")
    return tuple(
        Correspondence(CanonicalImagePoint(u, v), plane_corners[i], label=f"C{i}")
        for i, (u, v) in enumerate(corners_uv)
    )


def test_s6_multiphoto_shared_plane_discrepancy_comparability_and_selection(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    p1_path = tmp_path / "cam1_640x480.png"
    p2_path = tmp_path / "cam2_800x600.png"
    p3_path = tmp_path / "cam3_640x480.png"
    p1_path.write_bytes(_make_camera_png(640, 480, 101))
    p2_path.write_bytes(_make_camera_png(800, 600, 202))
    p3_path.write_bytes(_make_camera_png(640, 480, 303))

    # Distinct camera viewpoints of the same 4.0 x 3.0 m physical floor plane
    cam1_corners = ((120.0, 110.0), (500.0, 95.0), (585.0, 415.0), (65.0, 400.0))
    cam2_corners = ((200.0, 130.0), (660.0, 160.0), (720.0, 520.0), (95.0, 480.0))

    corrs1 = _build_view_correspondences(cam1_corners, 4.0, 3.0)
    corrs2 = _build_view_correspondences(cam2_corners, 4.0, 3.0)

    sol1 = estimate_homography(corrs1, 640, 480, method="four_point", plane_width=4.0, plane_length=3.0)
    sol2 = estimate_homography(corrs2, 800, 600, method="four_point", plane_width=4.0, plane_length=3.0)

    # Project true physical points into each camera's canonical pixel space
    e1_p1_uv = plane_to_image(sol1.H_inv, PlanePoint(1.20, 1.00, "meters"))
    e1_p2_uv = plane_to_image(sol2.H_inv, PlanePoint(1.28, 1.00, "meters"))  # +0.08 m discrepancy
    e2_p2_uv = plane_to_image(sol2.H_inv, PlanePoint(2.80, 2.20, "meters"))

    with InvestigationWorkspace(ws_root) as ws:
        ctx_svc = CaseContextService(ws)
        ctx_svc.create_case("C-S6-MAIN", "Multi-Photo Shared Plane Case")
        ctx_svc.create_case("C-S6-OTHER", "Isolated Other Case")
        bridge = VisualPersistenceBridge(ws, ctx_svc)
        yolo_svc = bridge.create_detection_service(StubDetectorBackend())

        p1 = yolo_svc.register_photo("C-S6-MAIN", p1_path, room="study")
        p2 = yolo_svc.register_photo("C-S6-MAIN", p2_path, room="study")
        p3 = yolo_svc.register_photo("C-S6-MAIN", p3_path, room="study")

        ev1, _ = yolo_svc.create_manual_evidence("C-S6-MAIN", label="Knife", photo_refs=[p1.ref, p2.ref])
        ev2, _ = yolo_svc.create_manual_evidence("C-S6-MAIN", label="Casing", photo_refs=[p2.ref])
        ev3, _ = yolo_svc.create_manual_evidence("C-S6-MAIN", label="Unmapped Item", photo_refs=[p3.ref])

        sp = SpatialMappingService(ws)
        pl1, _ = sp.create_plane(
            "C-S6-MAIN",
            name="Study Floor",
            room="study",
            width_m=4.0,
            length_m=3.0,
            origin_description="NW room corner",
            axes_description="+X East wall, +Y South wall",
            confirm=True,
        )
        # Second surface in the SAME room (tabletop)
        pl2, _ = sp.create_plane(
            "C-S6-MAIN",
            name="Study Desk Top",
            surface_type="table",
            room="study",
            width_m=1.5,
            length_m=0.8,
            confirm=True,
        )
        # Unscaled plane
        pl3, _ = sp.create_plane(
            "C-S6-MAIN",
            name="Study Side Wall (Unscaled)",
            surface_type="wall",
            room="study",
            calibration_state="rectified_unscaled",
            aspect_ratio=4.0 / 3.0,
            confirm=True,
        )

        # Calibrate P1 and P2 onto shared PL1.R1
        cal1, cal1_r1 = sp.create_calibration_draft("C-S6-MAIN", photo_id=p1.photo_id, plane_id=pl1.plane_id, correspondences=corrs1)
        cal1_conf, _ = sp.confirm_calibration_revision("C-S6-MAIN", cal1_r1.calibration_revision_id, pixels_per_unit=100.0)

        cal2, cal2_r1 = sp.create_calibration_draft("C-S6-MAIN", photo_id=p2.photo_id, plane_id=pl1.plane_id, correspondences=corrs2)
        cal2_conf, _ = sp.confirm_calibration_revision("C-S6-MAIN", cal2_r1.calibration_revision_id, pixels_per_unit=100.0)

        # Calibrate P3 onto PL2 (same room, different surface) & PL3 (unscaled)
        desk_corrs = _build_view_correspondences(cam1_corners, 1.5, 0.8)
        _, cal_desk_r1 = sp.create_calibration_draft("C-S6-MAIN", photo_id=p3.photo_id, plane_id=pl2.plane_id, correspondences=desk_corrs)
        cal_desk_conf, _ = sp.confirm_calibration_revision("C-S6-MAIN", cal_desk_r1.calibration_revision_id, pixels_per_unit=100.0)

        unscaled_corners = build_rectangular_plane_corners(4.0 / 3.0, 1.0, unit="relative")
        unscaled_corrs = tuple(
            Correspondence(CanonicalImagePoint(u, v), unscaled_corners[i], label=f"C{i}")
            for i, (u, v) in enumerate(cam1_corners)
        )
        _, cal_unscaled_r1 = sp.create_calibration_draft("C-S6-MAIN", photo_id=p3.photo_id, plane_id=pl3.plane_id, correspondences=unscaled_corrs)
        cal_unscaled_conf, _ = sp.confirm_calibration_revision("C-S6-MAIN", cal_unscaled_r1.calibration_revision_id, pixels_per_unit=100.0)

        # Confirm E1@P1 (POS1.R1), E1@P2 (POS2.R1), E2@P2 (POS3.R1)
        _, pos1_draft = sp.create_position_draft("C-S6-MAIN", evidence_id=ev1.ref, calibration_revision_id=cal1_conf.calibration_revision_id, image_u=e1_p1_uv.u, image_v=e1_p1_uv.v)
        pos1_conf = sp.confirm_position_revision("C-S6-MAIN", pos1_draft.position_revision_id)

        _, pos2_draft = sp.create_position_draft("C-S6-MAIN", evidence_id=ev1.ref, calibration_revision_id=cal2_conf.calibration_revision_id, image_u=e1_p2_uv.u, image_v=e1_p2_uv.v)
        pos2_conf = sp.confirm_position_revision("C-S6-MAIN", pos2_draft.position_revision_id)

        _, pos3_draft = sp.create_position_draft("C-S6-MAIN", evidence_id=ev2.ref, calibration_revision_id=cal2_conf.calibration_revision_id, image_u=e2_p2_uv.u, image_v=e2_p2_uv.v)
        pos3_conf = sp.confirm_position_revision("C-S6-MAIN", pos3_draft.position_revision_id)

        # 1) Cross-photo measurement E1@P1 vs E2@P2 on shared PL1.R1
        cfg = UncertaintyConfig(n_samples=120, seed=42, click_error_px=2.0, dimension_uncertainty_m=(0.05, 0.05))
        pw = sp.measure_positions(
            "C-S6-MAIN",
            pos1_conf.position_revision_id,
            pos3_conf.position_revision_id,
            uncertainty_config=cfg,
        )
        assert pw["measurement"].distance_m == pytest.approx(2.0, abs=1e-4)
        assert pw["uncertainty"].correlated_shared_calibration is False
        assert pw["uncertainty"].error_model["dimensions_assumed_exact"] is False

        # 2) Cross-photo discrepancy E1@P1 vs E1@P2
        disc_res = sp.compare_evidence_observations(
            "C-S6-MAIN",
            pos1_conf.position_revision_id,
            pos2_conf.position_revision_id,
            uncertainty_config=cfg,
        )
        disc = disc_res["discrepancy"]
        assert disc.discrepancy_m == pytest.approx(0.08, abs=1e-4)
        assert disc.dx_m == pytest.approx(0.08, abs=1e-4)
        assert disc.dy_m == pytest.approx(0.0, abs=1e-4)
        assert disc.possible_explanations == CROSS_PHOTO_POSSIBLE_EXPLANATIONS
        assert disc.non_adjudication_notice == CROSS_PHOTO_NON_ADJUDICATION_NOTICE
        notice_lower = disc.non_adjudication_notice.lower()
        assert "consistent" not in notice_lower and "inconsistent" not in notice_lower
        assert disc_res["persisted_record"].measurement_type == "cross_photo_discrepancy"

        # 3) S6.2 incompatible rejections
        _, pos_desk_draft = sp.create_position_draft("C-S6-MAIN", evidence_id=ev3.ref, calibration_revision_id=cal_desk_conf.calibration_revision_id, image_u=320.0, image_v=240.0)
        pos_desk_conf = sp.confirm_position_revision("C-S6-MAIN", pos_desk_draft.position_revision_id)

        _, pos_unscaled_draft = sp.create_position_draft("C-S6-MAIN", evidence_id=ev3.ref, calibration_revision_id=cal_unscaled_conf.calibration_revision_id, image_u=320.0, image_v=240.0)
        pos_unscaled_conf = sp.confirm_position_revision("C-S6-MAIN", pos_unscaled_draft.position_revision_id)

        _, pos_unconfirmed = sp.create_position_draft("C-S6-MAIN", evidence_id=ev2.ref, calibration_revision_id=cal1_conf.calibration_revision_id, image_u=300.0, image_v=250.0)

        # Same-room different surface
        c_diff_plane = sp.check_position_comparability("C-S6-MAIN", pos1_conf.position_revision_id, pos_desk_conf.position_revision_id)
        assert c_diff_plane.comparable is False and "different_planes" in c_diff_plane.reasons

        # Metric vs unscaled
        c_unscaled = sp.check_position_comparability("C-S6-MAIN", pos1_conf.position_revision_id, pos_unscaled_conf.position_revision_id)
        assert c_unscaled.comparable is False and "non_metric_calibration" in c_unscaled.reasons

        # Unconfirmed / stale
        c_stale = sp.check_position_comparability("C-S6-MAIN", pos1_conf.position_revision_id, pos_unconfirmed.position_revision_id)
        assert c_stale.comparable is False and "stale_or_unconfirmed_position" in c_stale.reasons

        # 4) S6.5 analytical selection lifecycle
        res_unmapped = sp.resolve_evidence_export_status("C-S6-MAIN", ev3.ref, plane_id=pl1.plane_id)
        assert res_unmapped.status == "unmapped"

        res_single = sp.resolve_evidence_export_status("C-S6-MAIN", ev2.ref, plane_id=pl1.plane_id)
        assert res_single.status == "single_eligible"
        assert res_single.selected_position_revision_id is None
        assert res_single.eligible_position_revision_ids == (pos3_conf.position_revision_id,)

        res_ambig = sp.resolve_evidence_export_status("C-S6-MAIN", ev1.ref, plane_id=pl1.plane_id)
        assert res_ambig.status == "ambiguous_multiple_observations"
        assert res_ambig.selected_position_revision_id is None
        assert set(res_ambig.eligible_position_revision_ids) == {pos1_conf.position_revision_id, pos2_conf.position_revision_id}

        # Explicit selection of POS2.R1 preserves POS1.R1 untouched
        sp.select_export_position("C-S6-MAIN", ev1.ref, pos2_conf.position_revision_id)
        res_selected = sp.resolve_evidence_export_status("C-S6-MAIN", ev1.ref, plane_id=pl1.plane_id)
        assert res_selected.status == "selected"
        assert res_selected.selected_position_revision_id == pos2_conf.position_revision_id
        assert sp.evaluate_position_status("C-S6-MAIN", pos1_conf.position_revision_id).is_current is True

        # 5) Plane multiphoto summary + cross-case isolation
        summary = sp.get_plane_multiphoto_summary("C-S6-MAIN", pl1.plane_id)
        assert len(summary["calibrated_photos"]) == 2
        assert len(summary["cross_photo_discrepancies"]) == 1
        assert summary["export_resolutions"]["evidence.E1"].status == "selected"

        with pytest.raises(SpatialPersistenceError):
            sp.get_plane_multiphoto_summary("C-S6-OTHER", pl1.plane_id)

        # 6) Superseding CAL2 makes POS2.R1 stale -> selection_stale (no silent fallback to POS1.R1!)
        _, cal2_r2 = sp.create_calibration_draft(
            "C-S6-MAIN",
            photo_id=p2.photo_id,
            plane_id=pl1.plane_id,
            correspondences=corrs2,
            calibration_id=cal2.calibration_id,
        )
        sp.confirm_calibration_revision("C-S6-MAIN", cal2_r2.calibration_revision_id, pixels_per_unit=100.0)
        res_sel_stale = sp.resolve_evidence_export_status("C-S6-MAIN", ev1.ref, plane_id=pl1.plane_id)
        assert res_sel_stale.status == "selection_stale"
        assert res_sel_stale.selected_position_revision_id is None

        # 7) Incompatible plane revisions (PL1.R1 vs PL1.R2)
        pl1_r2 = sp.create_plane_revision("C-S6-MAIN", pl1.plane_id, calibration_state="metric_calibrated", width_m=4.2, length_m=3.0, confirm=True)
        _, cal_r2_pl2 = sp.create_calibration_draft("C-S6-MAIN", photo_id=p2.photo_id, plane_id=pl1.plane_id, correspondences=corrs2)
        cal_r2_pl2_conf, _ = sp.confirm_calibration_revision("C-S6-MAIN", cal_r2_pl2.calibration_revision_id, pixels_per_unit=100.0)
        _, pos_pl2_draft = sp.create_position_draft("C-S6-MAIN", evidence_id=ev1.ref, calibration_revision_id=cal_r2_pl2_conf.calibration_revision_id, image_u=e1_p2_uv.u, image_v=e1_p2_uv.v)
        pos_pl2_conf = sp.confirm_position_revision("C-S6-MAIN", pos_pl2_draft.position_revision_id)

        c_rev_mismatch = sp.check_position_comparability("C-S6-MAIN", pos1_conf.position_revision_id, pos_pl2_conf.position_revision_id)
        assert c_rev_mismatch.comparable is False
        assert "incompatible_plane_revisions" in c_rev_mismatch.reasons
        with pytest.raises(CalibrationValidationError):
            sp.compare_evidence_observations("C-S6-MAIN", pos1_conf.position_revision_id, pos_pl2_conf.position_revision_id)
