"""Reusable 5-module synthetic investigation factory for Module 6 (R1-R10).

Uses exclusively real production services (CaseContextService, ContextExtractionService,
VisualPersistenceBridge/YoloDetectionService, TimelineService, SpatialMappingService,
and CaseAnalysisService) with deterministic offline stubs and zero direct SQL shortcuts.
"""

from __future__ import annotations

import hashlib
import io
import json
import tempfile
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.case_context.analysis_service import CaseAnalysisService
from src.case_context.extraction_service import ContextExtractionService
from src.case_context.extractor import StubExtractionBackend
from src.case_context.service import CaseContextService
from src.case_context.yolo_bridge import VisualPersistenceBridge
from src.llm.client import LLMResponse
from src.persistence import InvestigationWorkspace
from src.spatial.coordinates import (
    CanonicalImagePoint,
    Correspondence,
    PlanePoint,
    build_rectangular_plane_corners,
)
from src.spatial.service import SpatialMappingService
from src.spatial.uncertainty import UncertaintyConfig
from src.spatial.web_server import build_synthetic_demo_scene
from src.timeline.service import TimelineService
from src.yolo import StubDetectorBackend, load_vocabulary
from src.yolo.postprocess import RawSAM3Prediction, postprocess_predictions
from src.yolo.sam3_backend import (
    MaskArtifact,
    SAM3InferenceRequest,
    SAM3InferenceResponse,
    SAM3ModelProvenance,
    _postprocess_config_from_dict,
    save_mask_artifact,
    write_response_package,
)


class _SceneAlignedStubSAM3Worker:
    """Deterministic offline SAM 3 worker aligned with synthetic scene object coordinates."""

    def __init__(
        self,
        vocabulary: Any,
        scene_boxes_by_photo: dict[str, list[tuple[tuple[float, float, float, float], np.ndarray, float]]],
    ) -> None:
        self.vocabulary = vocabulary
        self.scene_boxes_by_photo = scene_boxes_by_photo

    def execute_request(
        self,
        request: SAM3InferenceRequest,
        image_path: Path,
        output_dir: Path,
    ) -> SAM3InferenceResponse:
        actual_sha = hashlib.sha256(image_path.read_bytes()).hexdigest()
        pp_cfg = _postprocess_config_from_dict(request.postprocess_config)
        provenance = SAM3ModelProvenance(
            model_id=request.model_id,
            checkpoint_revision="stub-scene-aligned-1.0",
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
        w, h = request.image_width, request.image_height
        specs = self.scene_boxes_by_photo.get(request.photo_id, [])
        raw_preds: list[RawSAM3Prediction] = []
        raw_dicts: list[dict[str, Any]] = []
        mask_artifacts: list[MaskArtifact] = []

        for idx, (bbox, mask_arr, conf) in enumerate(specs, start=1):
            raw_id = f"raw_{idx:03d}"
            mask_id = f"mask_{idx:03d}"
            concept = request.selected_concepts[(idx - 1) % len(request.selected_concepts)]
            prompt = str(concept["prompts"][0])
            artifact = save_mask_artifact(mask_arr, output_dir, raw_id, mask_id)
            mask_artifacts.append(artifact)
            raw_preds.append(
                RawSAM3Prediction(
                    raw_id=raw_id,
                    photo_id=request.photo_id,
                    source_prompt=prompt,
                    confidence=conf,
                    bbox_xyxy=bbox,
                    image_width=w,
                    image_height=h,
                    mask=mask_arr,
                    mask_ref=artifact.relative_path,
                )
            )
            raw_dicts.append(
                {
                    "raw_id": raw_id,
                    "photo_id": request.photo_id,
                    "source_prompt": prompt,
                    "confidence": conf,
                    "bbox_xyxy": list(bbox),
                    "mask_ref": artifact.relative_path,
                }
            )

        pp_res = postprocess_predictions(raw_preds, self.vocabulary, pp_cfg)
        resp = SAM3InferenceResponse(
            request_id=request.request_id,
            case_id=request.case_id,
            photo_id=request.photo_id,
            photo_sha256=actual_sha,
            status="completed",
            provenance=provenance,
            raw_predictions=raw_dicts,
            processed_retained=[asdict(p) for p in pp_res.retained],
            processed_suppressed=[asdict(p) for p in pp_res.suppressed],
            masks=mask_artifacts,
            inference_duration_ms=8.0,
            peak_gpu_memory_mb=0.0,
            errors=[],
            completed_at=datetime.now(timezone.utc).isoformat(),
            resumable=False,
        )
        write_response_package(resp, output_dir)
        return resp


def _encode_jpeg_with_exif6(rgb_array: np.ndarray) -> bytes:
    """Encode an RGB array as JPEG with EXIF Orientation 6 (raw stored 480x640 -> display 640x480)."""
    pil_disp = Image.fromarray(rgb_array, mode="RGB")
    pil_raw = pil_disp.transpose(Image.Transpose.ROTATE_90)
    exif = pil_raw.getexif()
    exif[0x0112] = 6
    buf = io.BytesIO()
    pil_raw.save(buf, format="JPEG", quality=95, exif=exif.tobytes())
    return buf.getvalue()


class _DeterministicTierBClient:
    """Offline mock LLM client matching frozen CaseAnalysisService/pipeline contract."""

    def analyze_case(self, *, case_context: dict[str, Any], assigned_analysis_type: str) -> LLMResponse:
        tl = case_context.get("timeline") or []
        notes = case_context.get("notes") or []
        refs: list[str] = []
        if len(tl) >= 2:
            locked = next((t for t in tl if "locked" in str(t.get("description", "")).lower()), tl[0])
            moving = next((t for t in tl if t is not locked), tl[1])
            refs.extend([str(locked["ref"]), str(moving["ref"])])
        elif tl and len(notes) >= 2:
            refs.extend([str(notes[0]["ref"]), str(tl[0]["ref"])])
        elif len(notes) >= 2:
            refs.extend([str(notes[0]["ref"]), str(notes[1]["ref"])])

        suggestion = {
            "suggestion_id": "S1",
            "type": assigned_analysis_type,
            "severity": "medium",
            "title": "Reported Study Doorway Activity Discrepancy",
            "summary": (
                f"Witness accounts differ between {refs[0]} (doorway observed locked from outside "
                f"with no movement at 21:15) and {refs[1]} (individual observed moving inside near doorway)."
            ),
            "reasoning": (
                f"{refs[0]} and {refs[1]} record differing accounts of activity near the study doorway "
                "that require investigator verification."
            ),
            "suggested_action": f"Re-interview witnesses cited in {refs[0]} and {refs[1]}.",
            "confidence": "medium",
            "evidence_refs": refs,
        }
        return LLMResponse(
            {
                "status": "success",
                "suggestions": [suggestion],
                "error": None,
                "provider": "mock_offline",
                "model": "mock-tier-b-v1",
                "attempts": 1,
                "latency_ms": 2.5,
                "usage": {"prompt_tokens": 120, "completion_tokens": 45, "total_tokens": 165},
                "raw_response": json.dumps({"suggestions": [suggestion]}),
            }
        )

    def close(self) -> None:
        return None


def populate_comprehensive_synthetic_case(
    workspace: InvestigationWorkspace,
    case_id: str = "CASE-RPT-001",
    *,
    actor: str = "Det. A. Rao",
) -> dict[str, Any]:
    """Populate a complete 5-module synthetic case via real production services."""
    ctx_svc = CaseContextService(workspace)
    ctx_svc.create_case(
        case_id,
        "Study Room Forced Entry & Evidence Mapping",
        description="Synthetic 5-module benchmark case for Module 6 PDF report verification.",
        investigator=actor,
    )

    bridge = VisualPersistenceBridge(workspace, ctx_svc)
    yolo = bridge.create_detection_service(StubDetectorBackend())
    vocab = load_vocabulary()

    scene1 = build_synthetic_demo_scene(exif_orientation=1)
    scene2 = build_synthetic_demo_scene(exif_orientation=6)
    p2_jpeg_bytes = _encode_jpeg_with_exif6(scene2.canonical_image.rgb)

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        p1_path = td_path / "study_overview.png"
        p2_path = td_path / "study_side_exif6.jpg"
        p1_path.write_bytes(scene1.png_bytes)
        p2_path.write_bytes(p2_jpeg_bytes)

        p1 = yolo.register_photo(case_id, p1_path, room="study")
        p2 = yolo.register_photo(case_id, p2_path, room="study")

    decoy_mask = np.zeros((480, 640), dtype=bool)
    decoy_mask[380:420, 480:540] = True
    shadow_mask = np.zeros((480, 640), dtype=bool)
    shadow_mask[90:130, 90:140] = True

    worker = _SceneAlignedStubSAM3Worker(
        vocab,
        {
            p1.photo_id: [
                (scene1.detections["d1"].bbox_xyxy, scene1.detections["d1"].mask, 0.94),
                (scene1.detections["d2"].bbox_xyxy, scene1.detections["d2"].mask, 0.91),
                ((480.0, 380.0, 540.0, 420.0), decoy_mask, 0.62),
            ],
            p2.photo_id: [
                ((90.0, 90.0, 140.0, 130.0), shadow_mask, 0.58),
            ],
        },
    )

    sam1 = yolo.run_sam3_worker(
        case_id,
        p1.photo_id,
        worker,
        vocabulary=vocab,
        generate_preview=True,
    )
    sam2 = yolo.run_sam3_worker(
        case_id,
        p2.photo_id,
        worker,
        vocabulary=vocab,
        generate_preview=True,
    )

    # Match retained candidates by bounding-box alignment so overlays, crops, and spatial positions are 100% coherent
    def _nearest_cand(target_bbox: tuple[float, float, float, float]) -> Any:
        return min(
            sam1.candidates,
            key=lambda c: sum(abs(float(a) - float(b)) for a, b in zip(c.bbox_xyxy, target_bbox)),
        )

    cand_d1 = _nearest_cand(scene1.detections["d1"].bbox_xyxy)
    cand_d2 = _nearest_cand(scene1.detections["d2"].bbox_xyxy)
    yolo.confirm_detection(case_id, cand_d1.ref, reviewer_id=actor)
    yolo.confirm_detection(case_id, cand_d2.ref, reviewer_id=actor)
    ev1, _ = yolo.promote_detection_to_evidence(case_id, cand_d1.ref, label="Folding Knife", created_by=actor)
    ev2, _ = yolo.promote_detection_to_evidence(case_id, cand_d2.ref, label="Leather Wallet", created_by=actor)
    ev3, _ = yolo.create_manual_evidence(
        case_id,
        label="Reddish Stain Sample",
        description="Uncertain reddish stain swabbed near doorway.",
        photo_refs=[p1.ref],
        created_by=actor,
    )

    unreviewed_det = next(c for c in sam1.candidates if c.ref not in (cand_d1.ref, cand_d2.ref))
    dismissed_det = sam2.candidates[0]
    yolo.dismiss_detection(case_id, dismissed_det.ref, reason="Duplicate background shadow", reviewer_id=actor)

    # Notes (with revision 1 -> revision 2 + XML special characters < & >)
    n1 = ctx_svc.add_note(
        case_id,
        (
            "At 2026-11-10 21:15, Witness A observed the study doorway locked from outside & no movement <near study desk>. "
            "Uncertain reddish stain noted beside Folding Knife."
        ),
        note_type="witness_statement",
        author=actor,
    )
    ctx_svc.edit_note(
        case_id,
        n1.ref,
        (
            "At 2026-11-10 21:15, Witness A observed the study doorway locked from outside & no movement <near study desk>. "
            "Uncertain reddish stain noted beside Folding Knife (revised measurement note)."
        ),
        change_reason="Clarified location beside Folding Knife",
        author=actor,
    )
    n2 = ctx_svc.add_note(
        case_id,
        "Between 21:10 and 21:20 on 2026-11-10, Witness B observed an individual moving inside the study near the doorway.",
        note_type="witness_statement",
        author="Sgt. K. Nair",
    )
    n3 = ctx_svc.add_note(
        case_id,
        "About 10 minutes later, first responder secured the perimeter; exact lock-tamper time remains unknown.",
        note_type="observation",
        author=actor,
    )

    # Hybrid extraction with accepted, corrected, rejected, and pending candidates
    n1_cur = ctx_svc.get_note(case_id, n1.ref)
    n2_cur = ctx_svc.get_note(case_id, n2.ref)
    n3_cur = ctx_svc.get_note(case_id, n3.ref)

    ext1 = ContextExtractionService(
        workspace,
        ctx_svc,
        backend=StubExtractionBackend(
            response_payload={
                "source_ref": n1_cur.ref,
                "source_revision": n1_cur.current_revision,
                "candidates": [
                    {
                        "category": "witness_statement",
                        "content": "Witness A observed doorway locked from outside & no movement <near study desk> at 21:15.",
                        "attribution": "Witness A",
                        "source_excerpt": "Witness A observed the study doorway locked from outside & no movement <near study desk>",
                        "temporal_information": {
                            "original_expression": "2026-11-10 21:15",
                            "normalized_time": "2026-11-10T21:15:00",
                            "precision": "exact",
                        },
                        "evidence_refs": [ev1.ref],
                    },
                    {
                        "category": "uncertainty",
                        "content": "Uncertain reddish stain noted beside Folding Knife.",
                        "attribution": actor,
                        "source_excerpt": "Uncertain reddish stain noted beside Folding Knife",
                        "temporal_information": None,
                        "evidence_refs": [ev3.ref],
                    },
                    {
                        "category": "hypothesis",
                        "content": "REJECTED_HYPOTHESIS_SECRET_MARKER: Suspect entered exclusively via chimney.",
                        "attribution": actor,
                        "source_excerpt": "Witness A observed the study doorway locked",
                        "temporal_information": None,
                        "evidence_refs": [],
                    },
                    {
                        "category": "observation",
                        "content": "PENDING_CANDIDATE_SECRET_MARKER: Unreviewed floor scuff draft.",
                        "attribution": actor,
                        "source_excerpt": "revised measurement note",
                        "temporal_information": None,
                        "evidence_refs": [],
                    },
                ]
            }
        ),
    )
    run1 = ext1.extract_note(case_id, n1.ref, actor=actor)
    c_n1 = list(run1.candidates)
    ext1.accept_candidate(case_id, c_n1[0].candidate_id, actor=actor)
    ext1.correct_candidate(
        case_id,
        c_n1[1].candidate_id,
        content="Reddish stain near Folding Knife requires serology confirmation.",
        category="uncertainty",
        actor=actor,
    )
    ext1.reject_candidate(case_id, c_n1[2].candidate_id, reason="Unsupported speculation", actor=actor)
    # Leave c_n1[3] as 'pending' intentionally for authority firewall verification

    ext2 = ContextExtractionService(
        workspace,
        ctx_svc,
        backend=StubExtractionBackend(
            response_payload={
                "source_ref": n2_cur.ref,
                "source_revision": n2_cur.current_revision,
                "candidates": [
                    {
                        "category": "witness_statement",
                        "content": "Witness B observed an individual moving inside the study near the doorway.",
                        "attribution": "Witness B",
                        "source_excerpt": "Witness B observed an individual moving inside the study near the doorway",
                        "temporal_information": {
                            "original_expression": "Between 21:10 and 21:20 on 2026-11-10",
                            "normalized_time": "2026-11-10T21:10:00",
                            "precision": "interval",
                        },
                        "evidence_refs": [ev2.ref],
                    }
                ]
            }
        ),
    )
    run2 = ext2.extract_note(case_id, n2.ref, actor=actor)
    c_n2 = list(run2.candidates)
    ext2.accept_candidate(case_id, c_n2[0].candidate_id, actor=actor)

    ext3 = ContextExtractionService(
        workspace,
        ctx_svc,
        backend=StubExtractionBackend(
            response_payload={
                "source_ref": n3_cur.ref,
                "source_revision": n3_cur.current_revision,
                "candidates": [
                    {
                        "category": "observation",
                        "content": "First responder secured perimeter; lock-tamper time unknown.",
                        "attribution": actor,
                        "source_excerpt": "first responder secured the perimeter; exact lock-tamper time remains unknown",
                        "temporal_information": {
                            "original_expression": "About 10 minutes later",
                            "normalized_time": None,
                            "precision": "approximate",
                        },
                        "evidence_refs": [],
                    }
                ]
            }
        ),
    )
    run3 = ext3.extract_note(case_id, n3.ref, actor=actor)
    c_n3 = list(run3.candidates)
    ext3.accept_candidate(case_id, c_n3[0].candidate_id, actor=actor)

    # Deterministic timeline
    tl_svc = TimelineService(workspace)
    tl_svc.regenerate_timeline(case_id)

    # Spatial mapping: plane, calibration, checkpoint, confirm, positions, measurement, export selection
    sp = SpatialMappingService(workspace)
    plane, _ = sp.create_plane(
        case_id,
        name="Study Floor",
        surface_type="floor",
        room="study",
        calibration_state="metric_calibrated",
        width_m=scene1.plane_width_m,
        length_m=scene1.plane_length_m,
        confirm=True,
        actor=actor,
    )
    plane_corners = build_rectangular_plane_corners(scene1.plane_width_m, scene1.plane_length_m, unit="meters")
    corrs = [
        Correspondence(CanonicalImagePoint(u, v), plane_corners[i], label=f"C{i}")
        for i, (u, v) in enumerate(scene1.corners_uv)
    ]
    cp_u, cp_v = scene1.detections["d1"].anchor_uv
    cp_x, cp_y = scene1.detections["d1"].true_plane_xy
    _, cal_r1 = sp.create_calibration_draft(
        case_id,
        photo_id=p1.photo_id,
        plane_id=plane.plane_id,
        correspondences=corrs,
        checkpoints=[Correspondence(CanonicalImagePoint(cp_u, cp_v), PlanePoint(cp_x, cp_y, unit="meters"), label="CP1")],
        actor=actor,
    )
    cal_conf, _ = sp.confirm_calibration_revision(case_id, cal_r1.calibration_revision_id, actor=actor)

    u1, v1 = scene1.detections["d1"].anchor_uv
    u2, v2 = scene1.detections["d2"].anchor_uv
    _, pos1_d = sp.create_position_draft(
        case_id,
        evidence_id=ev1.ref,
        calibration_revision_id=cal_conf.calibration_revision_id,
        image_u=u1,
        image_v=v1,
        det_ref=cand_d1.ref,
        plane_membership_confirmed=True,
        actor=actor,
    )
    pos1_c = sp.confirm_position_revision(case_id, pos1_d.position_revision_id, actor=actor)

    _, pos2_d = sp.create_position_draft(
        case_id,
        evidence_id=ev2.ref,
        calibration_revision_id=cal_conf.calibration_revision_id,
        image_u=u2,
        image_v=v2,
        det_ref=cand_d2.ref,
        plane_membership_confirmed=True,
        actor=actor,
    )
    pos2_c = sp.confirm_position_revision(case_id, pos2_d.position_revision_id, actor=actor)
    sp.select_export_position(case_id, ev1.ref, pos1_c.position_revision_id, actor=actor)
    sp.select_export_position(case_id, ev2.ref, pos2_c.position_revision_id, actor=actor)

    meas_res = sp.measure_positions(
        case_id,
        pos1_c.position_revision_id,
        pos2_c.position_revision_id,
        include_uncertainty=True,
        uncertainty_config=UncertaintyConfig(n_samples=100, seed=42),
        actor=actor,
        save=True,
    )

    # Analytical run (Tier A + deterministic mocked Tier B)
    anl_svc = CaseAnalysisService(workspace)
    anl_run = anl_svc.run_analysis(
        case_id,
        tier_b_types=["timeline_contradiction"],
        client=_DeterministicTierBClient(),
        actor=actor,
    )

    return {
        "case_id": case_id,
        "photos": [p1.photo_id, p2.photo_id],
        "evidence_refs": [ev1.ref, ev2.ref, ev3.ref],
        "unreviewed_det_ref": unreviewed_det.ref,
        "dismissed_det_ref": dismissed_det.ref,
        "rejected_secret": "REJECTED_HYPOTHESIS_SECRET_MARKER",
        "pending_secret": "PENDING_CANDIDATE_SECRET_MARKER",
        "measurement_id": meas_res["persisted_record"].measurement_id,
        "analysis_id": anl_run.analysis_id,
        "note_refs": [n1_cur.ref, n2_cur.ref, n3_cur.ref],
    }


def populate_minimal_incomplete_case(
    workspace: InvestigationWorkspace,
    case_id: str = "CASE-MIN-001",
    *,
    actor: str = "Det. B. Sen",
) -> dict[str, Any]:
    """Populate a minimal incomplete case (metadata + 1 note only; zero photos/spatial/timeline/analysis)."""
    ctx_svc = CaseContextService(workspace)
    ctx_svc.create_case(
        case_id,
        "Minimal Preliminary Intake Case",
        description="Incomplete intake record with no photographs, spatial map, or analysis.",
        investigator=actor,
    )
    note = ctx_svc.add_note(
        case_id,
        "Initial dispatch log recorded; awaiting crime scene photographs & lab swabs.",
        note_type="general",
        author=actor,
    )
    return {"case_id": case_id, "note_ref": note.ref}
