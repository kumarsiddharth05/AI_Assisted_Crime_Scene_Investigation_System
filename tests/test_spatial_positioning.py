"""Offline tests for Module 3 Phase S4 (SAM 3 integration & evidence positioning)."""

from __future__ import annotations

import numpy as np
import pytest
from pathlib import Path

from src.case_context import CaseContextService, VisualPersistenceBridge
from src.persistence import InvestigationWorkspace
from src.spatial.coordinates import (
    CanonicalImagePoint,
    Correspondence,
    build_rectangular_plane_corners,
)
from src.spatial.exceptions import (
    CalibrationValidationError,
    CoordinateError,
    RevisionConflictError,
    SpatialError,
)
from src.spatial.positioning import (
    build_manual_point,
    suggest_contact_point,
    suggest_mask_centroid,
    validate_mask_dimensions,
)
from src.spatial.service import SpatialMappingService
from src.spatial.web_server import build_synthetic_demo_scene
from src.yolo import (
    StubDetectorBackend,
    StubSAM3Worker,
    load_vocabulary,
)
from src.yolo.postprocess import RawSAM3Prediction, postprocess_predictions
from src.yolo.sam3_backend import (
    SAM3InferenceResponse,
    SAM3ModelProvenance,
    _postprocess_config_from_dict,
    save_mask_artifact,
    write_response_package,
)


def _corrs_from_scene(scene) -> list[Correspondence]:
    plane_corners = build_rectangular_plane_corners(
        scene.plane_width_m, scene.plane_length_m, unit="meters"
    )
    return [
        Correspondence(CanonicalImagePoint(u, v), plane_corners[i], label=f"C{i}")
        for i, (u, v) in enumerate(scene.corners_uv)
    ]


# ---------------------------------------------------------------------------
# Pure positioning unit tests
# ---------------------------------------------------------------------------


def test_s4_pure_positioning_manual_centroid_and_contact_point() -> None:
    # Manual point validation
    manual = build_manual_point(12.5, 24.5, 100, 80)
    assert manual.method == "manual"
    assert manual.image_point.u == pytest.approx(12.5)
    assert manual.image_point.v == pytest.approx(24.5)
    assert manual.disclaimer

    with pytest.raises(CoordinateError):
        build_manual_point(-1.0, 10.0, 100, 80)
    with pytest.raises(CoordinateError):
        build_manual_point(100.5, 10.0, 100, 80)

    # Mask centroid: pixels at x in {10, 11}, y in {20, 21} -> mean+0.5 = (11.0, 21.0)
    mask = np.zeros((80, 100), dtype=bool)
    mask[20:22, 10:12] = True
    centroid = suggest_mask_centroid(mask, 100, 80, source_det_ref="photos.P1.d1")
    assert centroid.method == "mask_centroid"
    assert centroid.source_det_ref == "photos.P1.d1"
    assert centroid.image_point.u == pytest.approx(11.0)
    assert centroid.image_point.v == pytest.approx(21.0)
    assert "centroid" in centroid.disclaimer.lower()

    # Contact point from mask: lowest-band median x + 0.5, max_y + 0.5
    tall_mask = np.zeros((80, 100), dtype=bool)
    tall_mask[10:50, 30:35] = True  # bottom row y=49, x in [30..34] -> median 32.0 + 0.5 = 32.5
    contact = suggest_contact_point(
        mask=tall_mask,
        bbox_xyxy=(30.0, 10.0, 35.0, 50.0),
        canonical_width=100,
        canonical_height=80,
        source_det_ref="photos.P1.d1",
    )
    assert contact.method == "contact_point"
    assert contact.image_point.u == pytest.approx(32.5)
    assert contact.image_point.v == pytest.approx(49.5)
    assert "contact" in contact.disclaimer.lower()

    # Contact point bbox fallback when mask is None
    bbox_contact = suggest_contact_point(
        mask=None,
        bbox_xyxy=(20.0, 10.0, 40.0, 50.0),
        canonical_width=100,
        canonical_height=80,
        source_det_ref="photos.P1.d2",
    )
    assert bbox_contact.method == "contact_point"
    assert bbox_contact.mask_used is False
    assert bbox_contact.image_point.u == pytest.approx(30.0)
    assert bbox_contact.image_point.v == pytest.approx(50.0)
    assert "contact" in bbox_contact.disclaimer.lower()

    # Empty mask & shape mismatch rejected
    with pytest.raises(CoordinateError):
        suggest_mask_centroid(np.zeros((80, 100), dtype=bool), 100, 80)
    with pytest.raises(CoordinateError):
        validate_mask_dimensions(np.ones((40, 50), dtype=bool), 100, 80)


# ---------------------------------------------------------------------------
# Authority firewall, supported-region, and off-plane tests
# ---------------------------------------------------------------------------


def test_s4_authority_firewall_supported_region_and_off_plane(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    scene1 = build_synthetic_demo_scene(exif_orientation=1)
    scene2 = build_synthetic_demo_scene(exif_orientation=3)
    img1_path = tmp_path / "p1.png"
    img2_path = tmp_path / "p2.png"
    img1_path.write_bytes(scene1.png_bytes)
    img2_path.write_bytes(scene2.png_bytes)

    with InvestigationWorkspace(ws_root) as ws:
        ctx_svc = CaseContextService(ws)
        ctx_svc.create_case("C-S4-AUTH", "Authority Firewall Case")
        bridge = VisualPersistenceBridge(ws, ctx_svc)
        yolo_svc = bridge.create_detection_service(StubDetectorBackend())

        p1 = yolo_svc.register_photo("C-S4-AUTH", img1_path, room="study")
        p2 = yolo_svc.register_photo("C-S4-AUTH", img2_path, room="study")  # 0 detections

        vocab = load_vocabulary()
        sam1 = yolo_svc.run_sam3_worker(
            "C-S4-AUTH",
            p1.photo_id,
            StubSAM3Worker(vocab),
            vocabulary=vocab,
            generate_preview=False,
        )
        assert len(sam1.candidates) >= 3
        confirmed_cand = sam1.candidates[0]
        dismissed_cand = sam1.candidates[1]
        unreviewed_cand = sam1.candidates[2]

        yolo_svc.confirm_detection("C-S4-AUTH", confirmed_cand.ref)
        ev1, _ = yolo_svc.promote_detection_to_evidence(
            "C-S4-AUTH", confirmed_cand.ref, label="Knife"
        )
        yolo_svc.dismiss_detection("C-S4-AUTH", dismissed_cand.ref, reason="artifact")

        # Create a second manual evidence item via YoloDetectionService
        ev2, _ = yolo_svc.create_manual_evidence(
            "C-S4-AUTH",
            label="Manual Marker",
            photo_refs=[p2.ref],
        )
        ev2_ref = ev2.ref

        sp = SpatialMappingService(ws)
        visual_ctx = sp.get_photo_visual_context("C-S4-AUTH", p1.photo_id)
        assert visual_ctx.photo_id == p1.photo_id
        assert len(visual_ctx.confirmed_detections) == 1
        assert len(visual_ctx.dismissed_detections) == 1
        assert len(visual_ctx.unreviewed_detections) == len(sam1.candidates) - 2
        assert len(visual_ctx.eligible_evidence) >= 1

        plane, _ = sp.create_plane(
            "C-S4-AUTH",
            name="Study Floor",
            room="study",
            width_m=scene1.plane_width_m,
            length_m=scene1.plane_length_m,
            confirm=True,
        )
        _, cal1_r1 = sp.create_calibration_draft(
            "C-S4-AUTH",
            photo_id=p1.photo_id,
            plane_id=plane.plane_id,
            correspondences=_corrs_from_scene(scene1),
        )
        cal1_conf, _ = sp.confirm_calibration_revision(
            "C-S4-AUTH", cal1_r1.calibration_revision_id, pixels_per_unit=100.0
        )
        _, cal2_r1 = sp.create_calibration_draft(
            "C-S4-AUTH",
            photo_id=p2.photo_id,
            plane_id=plane.plane_id,
            correspondences=_corrs_from_scene(scene2),
        )
        cal2_conf, _ = sp.confirm_calibration_revision(
            "C-S4-AUTH", cal2_r1.calibration_revision_id, pixels_per_unit=100.0
        )

        # 1) Dismissed detection rejected from suggestion & draft
        with pytest.raises(SpatialError):
            sp.suggest_evidence_position(
                "C-S4-AUTH",
                p1.photo_id,
                cal1_conf.calibration_revision_id,
                det_ref=dismissed_cand.ref,
            )
        with pytest.raises(SpatialError):
            sp.create_position_draft(
                "C-S4-AUTH",
                evidence_id=ev1.ref,
                calibration_revision_id=cal1_conf.calibration_revision_id,
                image_u=320.0,
                image_v=240.0,
                det_ref=dismissed_cand.ref,
                positioning_method="mask_centroid",
            )

        # 2) Unreviewed detection is preview-only (eligible_for_confirmation=False) and blocked from draft
        preview_only = sp.suggest_evidence_position(
            "C-S4-AUTH",
            p1.photo_id,
            cal1_conf.calibration_revision_id,
            det_ref=unreviewed_cand.ref,
        )
        assert preview_only.eligible_for_confirmation is False
        with pytest.raises(SpatialError):
            sp.create_position_draft(
                "C-S4-AUTH",
                evidence_id=ev1.ref,
                calibration_revision_id=cal1_conf.calibration_revision_id,
                image_u=preview_only.suggestion.image_point.u,
                image_v=preview_only.suggestion.image_point.v,
                det_ref=unreviewed_cand.ref,
                positioning_method="mask_centroid",
            )

        # 3) Confirmed evidence requires plane_membership_confirmed=True to confirm
        _, pos_unconfirmed_plane = sp.create_position_draft(
            "C-S4-AUTH",
            evidence_id=ev1.ref,
            calibration_revision_id=cal1_conf.calibration_revision_id,
            image_u=scene1.detections["d1"].anchor_uv[0],
            image_v=scene1.detections["d1"].anchor_uv[1],
            det_ref=confirmed_cand.ref,
            positioning_method="mask_centroid",
            plane_membership_confirmed=False,
        )
        with pytest.raises(RevisionConflictError):
            sp.confirm_position_revision(
                "C-S4-AUTH", pos_unconfirmed_plane.position_revision_id
            )

        # 4) Manual evidence on 0-detection photo confirms cleanly
        u2, v2 = scene2.detections["d2"].anchor_uv
        _, pos_manual = sp.create_position_draft(
            "C-S4-AUTH",
            evidence_id=ev2_ref,
            calibration_revision_id=cal2_conf.calibration_revision_id,
            image_u=u2,
            image_v=v2,
            positioning_method="manual",
            plane_membership_confirmed=True,
        )
        pos_manual_conf = sp.confirm_position_revision(
            "C-S4-AUTH", pos_manual.position_revision_id
        )
        assert pos_manual_conf.confirmation_status == "confirmed"
        assert sp.evaluate_position_status(
            "C-S4-AUTH", pos_manual_conf.position_revision_id
        ).is_current is True

        # 5) Outside-quad draft allowed with in_supported_region=False, blocked from confirm
        _, pos_outside = sp.create_position_draft(
            "C-S4-AUTH",
            evidence_id=ev1.ref,
            calibration_revision_id=cal1_conf.calibration_revision_id,
            image_u=2.0,
            image_v=2.0,
            positioning_method="manual",
            plane_membership_confirmed=True,
        )
        assert pos_outside.in_supported_region is False
        with pytest.raises(RevisionConflictError):
            sp.confirm_position_revision("C-S4-AUTH", pos_outside.position_revision_id)

        # 6) Off-plane marking requires non-empty reason, sets off_plane_flag=True, blocked from confirm
        with pytest.raises(CalibrationValidationError):
            sp.mark_evidence_off_plane(
                "C-S4-AUTH",
                ev1.ref,
                p1.photo_id,
                cal1_conf.calibration_revision_id,
                reason="   ",
            )
        off_plane_rev = sp.mark_evidence_off_plane(
            "C-S4-AUTH",
            ev1.ref,
            p1.photo_id,
            cal1_conf.calibration_revision_id,
            reason="Located on wall shelf above floor plane",
        )
        assert off_plane_rev.off_plane_flag is True
        assert off_plane_rev.plane_membership_confirmed is False
        with pytest.raises(RevisionConflictError):
            sp.confirm_position_revision("C-S4-AUTH", off_plane_rev.position_revision_id)
        off_status = sp.evaluate_position_status(
            "C-S4-AUTH", off_plane_rev.position_revision_id
        )
        assert off_status.is_current is False
        assert "marked_off_plane" in off_status.stale_reasons


# ---------------------------------------------------------------------------
# EXIF tag=6 + SAM 3 .npz mask centroid -> calibrated plane recovery
# ---------------------------------------------------------------------------


def test_s4_exif_tag6_sam3_mask_centroid_plane_recovery(tmp_path: Path) -> None:
    import io
    from PIL import Image

    ws_root = tmp_path / "ws"
    scene = build_synthetic_demo_scene(exif_orientation=6)
    # Encode a real JPEG with EXIF Orientation=6 so SQLiteYoloStore records exif_orientation=6
    pil_canonical = Image.fromarray(scene.canonical_image.rgb, mode="RGB")
    pil_raw = pil_canonical.transpose(Image.Transpose.ROTATE_90)
    exif = Image.Exif()
    exif[0x0112] = 6
    buf = io.BytesIO()
    pil_raw.save(buf, format="JPEG", quality=95, exif=exif.tobytes())
    img_path = tmp_path / "exif6.jpg"
    img_path.write_bytes(buf.getvalue())

    with InvestigationWorkspace(ws_root) as ws:
        ctx_svc = CaseContextService(ws)
        ctx_svc.create_case("C-S4-EXIF6", "EXIF 6 SAM3 Recovery")
        bridge = VisualPersistenceBridge(ws, ctx_svc)
        yolo_svc = bridge.create_detection_service(StubDetectorBackend())

        photo = yolo_svc.register_photo("C-S4-EXIF6", img_path, room="study")
        assert photo.exif_orientation == 6

        # Run SAM 3 worker that emits a real .npz mask centered at scene.detections["d1"].anchor_uv
        # in canonical display dimensions (scene.canonical_image.height, scene.canonical_image.width).
        target_u, target_v = scene.detections["d1"].anchor_uv
        cx, cy = int(round(target_u)), int(round(target_v))
        vocab = load_vocabulary()

        class _TargetedSAM3Worker(StubSAM3Worker):
            def execute_request(self, request, image_path: Path, output_dir: Path) -> SAM3InferenceResponse:
                from dataclasses import asdict
                from datetime import datetime, timezone

                w, h = request.image_width, request.image_height
                assert (w, h) == (scene.canonical_image.width, scene.canonical_image.height)
                mask = np.zeros((h, w), dtype=bool)
                mask[cy - 4 : cy + 5, cx - 4 : cx + 5] = True

                raw_id = "raw_001"
                mask_id = "mask_001"
                concept = request.selected_concepts[0]
                prompt = str(concept["prompts"][0])
                artifact = save_mask_artifact(mask, output_dir, raw_id, mask_id)
                bbox = (float(cx - 4), float(cy - 4), float(cx + 5), float(cy + 5))
                raw_pred = RawSAM3Prediction(
                    raw_id=raw_id,
                    photo_id=request.photo_id,
                    source_prompt=prompt,
                    confidence=0.95,
                    bbox_xyxy=bbox,
                    image_width=w,
                    image_height=h,
                    mask=mask,
                    mask_ref=artifact.relative_path,
                )
                pp_cfg = _postprocess_config_from_dict(request.postprocess_config)
                pp_res = postprocess_predictions([raw_pred], self.vocabulary, pp_cfg)
                provenance = SAM3ModelProvenance(
                    model_id=request.model_id,
                    checkpoint_revision="stub-rev-1.0",
                    transformers_version="stub",
                    torch_version="stub",
                    precision="fp32",
                    attention_impl="stub",
                    device="cpu",
                    hardware_name="offline-stub",
                    embedding_reuse_used=False,
                    vocabulary_version=request.vocabulary_version,
                    vocabulary_sha256=request.vocabulary_sha256,
                    postprocess_version=pp_cfg.configuration_version,
                    postprocess_sha256=pp_cfg.config_sha256(),
                )
                resp = SAM3InferenceResponse(
                    request_id=request.request_id,
                    case_id=request.case_id,
                    photo_id=request.photo_id,
                    photo_sha256=request.photo_sha256,
                    status="completed",
                    provenance=provenance,
                    raw_predictions=[
                        {
                            "raw_id": raw_id,
                            "photo_id": request.photo_id,
                            "source_prompt": prompt,
                            "confidence": 0.95,
                            "bbox_xyxy": list(bbox),
                            "mask_ref": artifact.relative_path,
                        }
                    ],
                    processed_retained=[asdict(p) for p in pp_res.retained],
                    processed_suppressed=[asdict(p) for p in pp_res.suppressed],
                    masks=[artifact],
                    inference_duration_ms=5.0,
                    peak_gpu_memory_mb=0.0,
                    errors=[],
                    completed_at=datetime.now(timezone.utc).isoformat(),
                    resumable=False,
                )
                write_response_package(resp, output_dir)
                return resp

        sam_res = yolo_svc.run_sam3_worker(
            "C-S4-EXIF6",
            photo.photo_id,
            _TargetedSAM3Worker(vocab),
            vocabulary=vocab,
            generate_preview=False,
        )
        assert len(sam_res.candidates) == 1
        det_ref = sam_res.candidates[0].ref

        yolo_svc.confirm_detection("C-S4-EXIF6", det_ref)
        ev1, _ = yolo_svc.promote_detection_to_evidence(
            "C-S4-EXIF6", det_ref, label="Knife"
        )

        sp = SpatialMappingService(ws)
        plane, _ = sp.create_plane(
            "C-S4-EXIF6",
            name="Study Floor",
            room="study",
            width_m=scene.plane_width_m,
            length_m=scene.plane_length_m,
            confirm=True,
        )
        _, cal_r1 = sp.create_calibration_draft(
            "C-S4-EXIF6",
            photo_id=photo.photo_id,
            plane_id=plane.plane_id,
            correspondences=_corrs_from_scene(scene),
        )
        cal_conf, _ = sp.confirm_calibration_revision(
            "C-S4-EXIF6", cal_r1.calibration_revision_id, pixels_per_unit=100.0
        )

        suggested = sp.suggest_evidence_position(
            "C-S4-EXIF6",
            photo.photo_id,
            cal_conf.calibration_revision_id,
            evidence_id=ev1.ref,
            det_ref=det_ref,
            method="mask_centroid",
        )
        assert suggested.eligible_for_confirmation is True
        assert suggested.in_supported_region is True
        assert suggested.suggestion.image_point.u == pytest.approx(cx + 0.5)
        assert suggested.suggestion.image_point.v == pytest.approx(cy + 0.5)

        _, pos_draft = sp.create_position_draft(
            "C-S4-EXIF6",
            evidence_id=ev1.ref,
            calibration_revision_id=cal_conf.calibration_revision_id,
            image_u=suggested.suggestion.image_point.u,
            image_v=suggested.suggestion.image_point.v,
            det_ref=det_ref,
            positioning_method="mask_centroid",
            plane_membership_confirmed=True,
        )
        pos_conf = sp.confirm_position_revision(
            "C-S4-EXIF6", pos_draft.position_revision_id
        )
        expected_x, expected_y = scene.detections["d1"].true_plane_xy
        assert pos_conf.plane_x == pytest.approx(expected_x, abs=0.05)
        assert pos_conf.plane_y == pytest.approx(expected_y, abs=0.05)
