"""Offline tests for Module 3 Phase S8 (Prompt Builder & Frozen Analytical Integration)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from src.analysis.pipeline import evaluate_semantic_gate
from src.analysis.refs import resolve_ref
from src.analysis.tier_a import run_tier_a
from src.case_context import (
    CaseAnalysisService,
    CaseContextPromptBuilder,
    CaseContextService,
    TokenBudgetExceededError,
    VisualPersistenceBridge,
)
from src.llm import LLMClient, LLMConfig
from src.persistence import InvestigationWorkspace
from src.spatial.coordinates import (
    CanonicalImagePoint,
    Correspondence,
    build_rectangular_plane_corners,
)
from src.spatial.service import SpatialMappingService
from src.spatial.web_server import build_synthetic_demo_scene
from src.yolo import StubDetectorBackend, StubSAM3Worker, load_vocabulary


def _corrs_from_scene(scene, width_m: float | None = None, length_m: float | None = None, unit: str = "meters") -> list[Correspondence]:
    w = width_m if width_m is not None else scene.plane_width_m
    l = length_m if length_m is not None else scene.plane_length_m
    plane_corners = build_rectangular_plane_corners(w, l, unit=unit)
    return [
        Correspondence(CanonicalImagePoint(u, v), plane_corners[i], label=f"C{i}")
        for i, (u, v) in enumerate(scene.corners_uv)
    ]


def test_s8_scenario_1_4_7_8_valid_spatial_frozen_pipeline_staleness_tamper_and_budget(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    scene1 = build_synthetic_demo_scene(exif_orientation=1)
    p1_path = tmp_path / "p1.png"
    p1_path.write_bytes(scene1.png_bytes)

    with InvestigationWorkspace(ws_root) as ws:
        ctx_svc = CaseContextService(ws)
        ctx_svc.create_case("CASE-S8-1", "Spatial Analytical Case", case_type="burglary", rooms_covered=["study"])
        ctx_svc.add_note(
            "CASE-S8-1",
            "Witness states the knife was found in the opposite corner (3.8 m, 2.8 m) near the window.",
        )

        bridge = VisualPersistenceBridge(ws, ctx_svc)
        yolo_svc = bridge.create_detection_service(StubDetectorBackend())
        p1 = yolo_svc.register_photo("CASE-S8-1", p1_path, room="study")
        vocab = load_vocabulary()
        sam1 = yolo_svc.run_sam3_worker(
            "CASE-S8-1", p1.photo_id, StubSAM3Worker(vocab), vocabulary=vocab, generate_preview=False
        )
        yolo_svc.confirm_detection("CASE-S8-1", sam1.candidates[0].ref)
        ev1, _ = yolo_svc.promote_detection_to_evidence("CASE-S8-1", sam1.candidates[0].ref, label="Knife")
        yolo_svc.confirm_detection("CASE-S8-1", sam1.candidates[1].ref)
        ev2, _ = yolo_svc.promote_detection_to_evidence("CASE-S8-1", sam1.candidates[1].ref, label="Casing")

        sp = SpatialMappingService(ws)
        pl1, _ = sp.create_plane(
            "CASE-S8-1",
            name="Study Floor",
            room="study",
            width_m=scene1.plane_width_m,
            length_m=scene1.plane_length_m,
            confirm=True,
        )
        corrs = _corrs_from_scene(scene1)
        cal1, cal1_r1 = sp.create_calibration_draft("CASE-S8-1", photo_id=p1.photo_id, plane_id=pl1.plane_id, correspondences=corrs)
        cal1_conf, _ = sp.confirm_calibration_revision("CASE-S8-1", cal1_r1.calibration_revision_id, pixels_per_unit=100.0)

        u1, v1 = scene1.detections["d1"].anchor_uv
        u2, v2 = scene1.detections["d2"].anchor_uv
        _, pos1_d = sp.create_position_draft("CASE-S8-1", evidence_id=ev1.ref, calibration_revision_id=cal1_conf.calibration_revision_id, image_u=u1, image_v=v1)
        pos1_conf = sp.confirm_position_revision("CASE-S8-1", pos1_d.position_revision_id)
        _, pos2_d = sp.create_position_draft("CASE-S8-1", evidence_id=ev2.ref, calibration_revision_id=cal1_conf.calibration_revision_id, image_u=u2, image_v=v2)
        pos2_conf = sp.confirm_position_revision("CASE-S8-1", pos2_d.position_revision_id)

        sp.measure_positions("CASE-S8-1", pos1_conf.position_revision_id, pos2_conf.position_revision_id)

        # Scenario 1: Valid metric export -> Draft-07, refs.py, Tier A A8 cleared, spatial_inconsistency gate + mocked Tier B
        builder = CaseContextPromptBuilder(ws)
        built = builder.build_case_context("CASE-S8-1")
        cc = built.case_context

        assert resolve_ref(cc, "map.E1") is not None
        assert resolve_ref(cc, "map.E2") is not None
        ev_by_ref = {e["ref"]: e for e in cc["evidence"]}
        assert ev_by_ref["evidence.E1"]["map_ref"] == "map.E1"
        assert ev_by_ref["evidence.E2"]["map_ref"] == "map.E2"
        assert cc["map"]["dimensions_m"] == {"w": scene1.plane_width_m, "h": scene1.plane_length_m}
        assert len(cc["map"]["evidence_positions_summary"]) >= 3  # 2 positions + 1 measurement

        # Zero Tier A A8 flags (both E1 & E2 are mapped)
        tier_a_flags = run_tier_a(cc)
        assert not any(f["rule"] == "A8" for f in tier_a_flags)

        # Frozen semantic gate enables spatial_inconsistency
        assert "spatial_inconsistency" in evaluate_semantic_gate(cc)

        def _mock_groq_spatial(req: httpx.Request) -> httpx.Response:
            payload = {
                "suggestions": [
                    {
                        "type": "spatial_inconsistency",
                        "severity": "high",
                        "summary": "Witness location (3.8 m, 2.8 m) conflicts with calibrated floor position of evidence.E1.",
                        "evidence_refs": ["notes.N1", "evidence.E1"],
                        "reasoning": "notes.N1 places evidence.E1 near the opposite corner, whereas map.E1 places it at the calibrated floor coordinates.",
                        "suggested_action": "Verify witness line of sight and floor reference coordinates.",
                    }
                ]
            }
            return httpx.Response(
                200,
                json={
                    "model": "openai/gpt-oss-120b",
                    "choices": [{"message": {"content": json.dumps(payload)}}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 60, "total_tokens": 180},
                },
            )

        cfg = LLMConfig(provider="groq", model="openai/gpt-oss-120b", api_key="gsk_mock_only")
        client = LLMClient(config=cfg, http_client=httpx.Client(transport=httpx.MockTransport(_mock_groq_spatial)))
        try:
            anl_svc = CaseAnalysisService(ws, prompt_builder=builder)
            anl_run = anl_svc.run_analysis(
                "CASE-S8-1",
                tier_b_types=["spatial_inconsistency"],
                client=client,
                config=cfg,
            )
            assert anl_run.is_current_state is True
            assert len(anl_run.findings) == 1
            assert list(anl_run.findings[0].evidence_refs) == ["notes.N1", "evidence.E1"]
            snap_before = anl_run.context_snapshot
        finally:
            client.close()

        # Scenario 8: Tight token budget raises TokenBudgetExceededError without silent truncation
        with pytest.raises(TokenBudgetExceededError):
            builder.build_case_context("CASE-S8-1", token_budget=50, enforce_budget=True)

        # Scenario 4: Superseding calibration makes POS1.R1/POS2.R1 stale, flips ANL001.is_current_state=False, preserves historical snapshot
        _, cal1_r2 = sp.create_calibration_draft("CASE-S8-1", photo_id=p1.photo_id, plane_id=pl1.plane_id, correspondences=corrs, calibration_id=cal1.calibration_id)
        cal1_r2_conf, _ = sp.confirm_calibration_revision("CASE-S8-1", cal1_r2.calibration_revision_id, pixels_per_unit=100.0)

        built_after_recal = builder.build_case_context("CASE-S8-1")
        assert built_after_recal.case_context["map"] == {"evidence_positions_summary": []}
        assert all(e["map_ref"] is None for e in built_after_recal.case_context["evidence"])

        stored_anl = anl_svc.get_analysis_run("CASE-S8-1", anl_run.analysis_id)
        assert stored_anl.is_current_state is False
        assert stored_anl.context_snapshot == snap_before

        # Scenario 7: Tampered source photo asset excludes mapped evidence with integrity warning
        _, pos1_r2_d = sp.create_position_draft("CASE-S8-1", evidence_id=ev1.ref, calibration_revision_id=cal1_r2_conf.calibration_revision_id, image_u=u1, image_v=v1)
        sp.confirm_position_revision("CASE-S8-1", pos1_r2_d.position_revision_id)

        p1_abs = ws.assets.resolve_asset_path("CASE-S8-1", p1.original_path)
        p1_abs.write_bytes(b"TAMPERED_IMAGE")

        built_tampered = builder.build_case_context("CASE-S8-1")
        assert built_tampered.case_context["map"] == {"evidence_positions_summary": []}
        assert any("integrity" in w.lower() for w in built_tampered.warnings)


def test_s8_scenario_2_3_5_6_unscaled_draft_offplane_multiplane_and_multiphoto(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    scene1 = build_synthetic_demo_scene(exif_orientation=1)
    scene2 = build_synthetic_demo_scene(exif_orientation=3)
    p1_path = tmp_path / "p1.png"
    p2_path = tmp_path / "p2.png"
    p1_path.write_bytes(scene1.png_bytes)
    p2_path.write_bytes(scene2.png_bytes)

    with InvestigationWorkspace(ws_root) as ws:
        ctx_svc = CaseContextService(ws)
        ctx_svc.create_case("CASE-S8-2", "Spatial Edge Cases")
        bridge = VisualPersistenceBridge(ws, ctx_svc)
        yolo_svc = bridge.create_detection_service(StubDetectorBackend())
        p1 = yolo_svc.register_photo("CASE-S8-2", p1_path, room="study")
        p2 = yolo_svc.register_photo("CASE-S8-2", p2_path, room="study")

        ev1, _ = yolo_svc.create_manual_evidence("CASE-S8-2", label="Knife", photo_refs=[p1.ref, p2.ref])
        ev2, _ = yolo_svc.create_manual_evidence("CASE-S8-2", label="Watch", photo_refs=[p2.ref])

        sp = SpatialMappingService(ws)
        builder = CaseContextPromptBuilder(ws)

        # Scenario 2: Unscaled plane -> zero dimensions_m, zero map_ref, empty evidence_positions_summary
        pl_unscaled, _ = sp.create_plane(
            "CASE-S8-2",
            name="Unscaled Wall",
            surface_type="wall",
            calibration_state="rectified_unscaled",
            aspect_ratio=4.0 / 3.0,
            confirm=True,
        )
        unscaled_corrs = _corrs_from_scene(scene1, 4.0 / 3.0, 1.0, unit="relative")
        _, cal_u_r1 = sp.create_calibration_draft("CASE-S8-2", photo_id=p1.photo_id, plane_id=pl_unscaled.plane_id, correspondences=unscaled_corrs)
        cal_u_conf, _ = sp.confirm_calibration_revision("CASE-S8-2", cal_u_r1.calibration_revision_id, pixels_per_unit=100.0)
        u1, v1 = scene1.detections["d1"].anchor_uv
        _, pos_u_d = sp.create_position_draft("CASE-S8-2", evidence_id=ev1.ref, calibration_revision_id=cal_u_conf.calibration_revision_id, image_u=u1, image_v=v1)
        sp.confirm_position_revision("CASE-S8-2", pos_u_d.position_revision_id)

        built_unscaled = builder.build_case_context("CASE-S8-2")
        assert built_unscaled.case_context["map"] == {"evidence_positions_summary": []}
        assert "dimensions_m" not in built_unscaled.case_context["map"]
        assert all(e["map_ref"] is None for e in built_unscaled.case_context["evidence"])

        # Add metric PL1 (Floor) and metric PL2 (Tabletop)
        pl1, _ = sp.create_plane("CASE-S8-2", name="Floor", room="study", width_m=4.0, length_m=3.0, confirm=True)
        pl2, _ = sp.create_plane("CASE-S8-2", name="Tabletop", surface_type="table", room="study", width_m=2.0, length_m=1.0, confirm=True)

        corrs1 = _corrs_from_scene(scene1, 4.0, 3.0)
        corrs2 = _corrs_from_scene(scene2, 4.0, 3.0)
        corrs_table = _corrs_from_scene(scene2, 2.0, 1.0)

        _, cal1_r1 = sp.create_calibration_draft("CASE-S8-2", photo_id=p1.photo_id, plane_id=pl1.plane_id, correspondences=corrs1)
        cal1_conf, _ = sp.confirm_calibration_revision("CASE-S8-2", cal1_r1.calibration_revision_id, pixels_per_unit=100.0)

        _, cal2_r1 = sp.create_calibration_draft("CASE-S8-2", photo_id=p2.photo_id, plane_id=pl1.plane_id, correspondences=corrs2)
        cal2_conf, _ = sp.confirm_calibration_revision("CASE-S8-2", cal2_r1.calibration_revision_id, pixels_per_unit=100.0)

        _, cal_tbl_r1 = sp.create_calibration_draft("CASE-S8-2", photo_id=p2.photo_id, plane_id=pl2.plane_id, correspondences=corrs_table)
        cal_tbl_conf, _ = sp.confirm_calibration_revision("CASE-S8-2", cal_tbl_r1.calibration_revision_id, pixels_per_unit=100.0)

        # Scenario 3: Draft & off-plane positions excluded completely
        sp.create_position_draft("CASE-S8-2", evidence_id=ev1.ref, calibration_revision_id=cal1_conf.calibration_revision_id, image_u=u1, image_v=v1)
        sp.mark_evidence_off_plane("CASE-S8-2", ev2.ref, p2.photo_id, cal2_conf.calibration_revision_id, reason="On shelf above floor")
        built_draft_off = builder.build_case_context("CASE-S8-2", spatial_plane_id=pl1.plane_id)
        assert built_draft_off.case_context["map"] == {"evidence_positions_summary": []}

        # Scenario 6: Multiple observations of E1 on PL1 (P1 & P2) with no selection -> omitted with ambiguity disclosure
        _, pos1_d = sp.create_position_draft("CASE-S8-2", evidence_id=ev1.ref, calibration_revision_id=cal1_conf.calibration_revision_id, image_u=u1, image_v=v1)
        pos1_conf = sp.confirm_position_revision("CASE-S8-2", pos1_d.position_revision_id)

        u2, v2 = scene2.detections["d1"].anchor_uv
        _, pos2_d = sp.create_position_draft("CASE-S8-2", evidence_id=ev1.ref, calibration_revision_id=cal2_conf.calibration_revision_id, image_u=u2, image_v=v2)
        pos2_conf = sp.confirm_position_revision("CASE-S8-2", pos2_d.position_revision_id)

        built_ambig = builder.build_case_context("CASE-S8-2", spatial_plane_id=pl1.plane_id)
        assert built_ambig.case_context["map"] == {"evidence_positions_summary": []}
        assert any("select" in w.lower() or "multiple" in w.lower() for w in built_ambig.warnings)

        # Scenario 5: Two metric planes (PL1 + PL2) with confirmed positions -> empty without spatial_plane_id; isolated with spatial_plane_id
        _, pos_tbl_d = sp.create_position_draft("CASE-S8-2", evidence_id=ev2.ref, calibration_revision_id=cal_tbl_conf.calibration_revision_id, image_u=u2, image_v=v2)
        sp.confirm_position_revision("CASE-S8-2", pos_tbl_d.position_revision_id)

        built_multiplane = builder.build_case_context("CASE-S8-2")
        assert built_multiplane.case_context["map"] == {"evidence_positions_summary": []}
        assert any("spatial_plane_id" in w for w in built_multiplane.warnings)

        # Select POS2.R1 for E1 on PL1 and export PL1 explicitly -> E1 exports cleanly, PL2 excluded
        sp.select_export_position("CASE-S8-2", ev1.ref, pos2_conf.position_revision_id)
        built_pl1 = builder.build_case_context("CASE-S8-2", spatial_plane_id=pl1.plane_id)
        assert resolve_ref(built_pl1.case_context, "map.E1") is not None
        assert resolve_ref(built_pl1.case_context, "map.E2") is None
        assert built_pl1.case_context["map"]["spatial_provenance"]["plane_id"] == pl1.plane_id
