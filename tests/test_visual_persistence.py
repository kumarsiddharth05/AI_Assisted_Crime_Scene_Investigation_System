"""Offline end-to-end tests for Phase C4 Visual Detection Persistence Integration."""

from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path

import pytest

from src.analysis.refs import resolve_ref
from src.analysis.tier_a import run_tier_a
from src.case_context import (
    CaseContextService,
    ContextExtractionService,
    ReferenceResolutionError,
    StubExtractionBackend,
    VisualPersistenceBridge,
)
from src.persistence import DuplicateIdentifierError, InvestigationWorkspace
from src.yolo import (
    StubDetectorBackend,
    StubSAM3Worker,
    YoloCaseStore,
    YoloDetectionService,
    export_case_context,
    load_vocabulary,
)


def _make_solid_png(width: int, height: int, rgb: tuple[int, int, int] = (40, 80, 120)) -> bytes:
    sig = b"\x89PNG\r\n\x1a\n"
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    ihdr = struct.pack(">I", 13) + b"IHDR" + ihdr_data + struct.pack(">I", zlib.crc32(b"IHDR" + ihdr_data))
    row = b"\x00" + bytes(rgb) * width
    compressed = zlib.compress(row * height)
    idat = struct.pack(">I", len(compressed)) + b"IDAT" + compressed + struct.pack(">I", zlib.crc32(b"IDAT" + compressed))
    iend = struct.pack(">I", 0) + b"IEND" + struct.pack(">I", zlib.crc32(b"IEND"))
    return sig + ihdr + idat + iend


def test_c4_frozen_yolo_service_on_sqlite_store_and_export(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    img_path = tmp_path / "scene.png"
    img_path.write_bytes(_make_solid_png(120, 90))

    with InvestigationWorkspace(ws_root) as ws:
        ctx_svc = CaseContextService(ws)
        ctx_svc.create_case("CASE-VIS", "Visual Integration Case", rooms_covered=["kitchen"])
        bridge = VisualPersistenceBridge(ws, ctx_svc)
        service = bridge.create_detection_service(StubDetectorBackend())

        photo = service.register_photo("CASE-VIS", img_path, room="kitchen")
        assert photo.ref == "photos.P1"
        case_dir = ws.assets.get_case_dir("CASE-VIS")
        assert (case_dir / photo.original_path).is_file()
        assert not (case_dir / "module_state.json").exists()
        assert not (case_dir / "evidence" / "records.json").exists()

        vocab = load_vocabulary()
        run_res = service.run_sam3_worker(
            "CASE-VIS",
            photo.photo_id,
            StubSAM3Worker(vocab),
            vocabulary=vocab,
            generate_preview=True,
            show_masks=True,
        )
        assert run_res.run.status == "completed"
        assert len(run_res.candidates) >= 2
        assert run_res.preview is not None and Path(run_res.preview.preview_path).is_file()
        assert ws.verify_workspace_integrity(raise_on_error=True)["ok"] is True

        # Confirm d1 -> promote to E1; dismiss d2; create manual E2
        c1 = run_res.candidates[0]
        c2 = run_res.candidates[1]
        service.confirm_detection("CASE-VIS", c1.ref, reviewer_id="det_1")
        ev1, _ = service.promote_detection_to_evidence(
            "CASE-VIS", c1.ref, label="Promoted Item", created_by="det_1"
        )
        assert ev1.ref == "evidence.E1"
        service.dismiss_detection("CASE-VIS", c2.ref, reason="False positive shadow", reviewer_id="det_1")
        ev2, _ = service.create_manual_evidence(
            "CASE-VIS", label="Manual Evidence", description="Collected manually", created_by="det_1"
        )
        assert ev2.ref == "evidence.E2"
        assert not (case_dir / "evidence" / "records.json").exists()
        assert len(bridge.yolo_store.list_review_events("CASE-VIS")) == 2
        assert len(bridge.yolo_store.list_evidence_events("CASE-VIS")) == 2

        # Export via frozen exporter -> Draft-07 + Module 1 refs & Tier A
        exported = export_case_context(bridge.yolo_store, "CASE-VIS")
        serialized = json.dumps(exported.case_context)
        assert "mask_ref" not in serialized and "mask_sha256" not in serialized
        assert resolve_ref(exported.case_context, "photos.P1") is not None
        assert resolve_ref(exported.case_context, ev1.ref) is not None
        flags = run_tier_a(exported.case_context)
        assert isinstance(flags, list)


def test_c4_context_and_extraction_association_with_visual_records(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    img_path = tmp_path / "scene.png"
    img_path.write_bytes(_make_solid_png(120, 90))

    with InvestigationWorkspace(ws_root) as ws:
        ctx_svc = CaseContextService(ws)
        ctx_svc.create_case("CASE-ASSOC", "Association Case")
        bridge = VisualPersistenceBridge(ws, ctx_svc)
        service = bridge.create_detection_service(StubDetectorBackend())
        photo = service.register_photo("CASE-ASSOC", img_path, room="study")

        vocab = load_vocabulary()
        run_res = service.run_sam3_worker("CASE-ASSOC", photo.photo_id, StubSAM3Worker(vocab), vocabulary=vocab)
        assert len(run_res.candidates) >= 3
        c_conf, _, c_unrev = run_res.candidates[0], run_res.candidates[1], run_res.candidates[2]
        service.confirm_detection("CASE-ASSOC", c_conf.ref)
        ev1, _ = service.promote_detection_to_evidence("CASE-ASSOC", c_conf.ref, label="Kitchen Knife")

        manual_ctx = ctx_svc.create_context_record("CASE-ASSOC", "observation", "Knife near door.")
        assoc_ev = bridge.associate_context_with_visual("CASE-ASSOC", manual_ctx.ref, "evidence", ev1.ref)
        assert assoc_ev.is_unreviewed_candidate is False
        assert assoc_ev.forensic_notice is None

        assoc_det = bridge.associate_context_with_visual("CASE-ASSOC", manual_ctx.ref, "detection", c_unrev.ref)
        assert assoc_det.is_unreviewed_candidate is True
        assert assoc_det.target_disposition == "unreviewed"
        assert "unreviewed machine detection" in (assoc_det.forensic_notice or "").lower()

        # Run extraction on note citing evidence.E1
        ctx_svc.add_note("CASE-ASSOC", "Officer observed a kitchen knife near the door.")
        stub = StubExtractionBackend(
            response_payload={
                "source_ref": "notes.N1",
                "source_revision": 1,
                "candidates": [
                    {
                        "category": "evidence_association",
                        "content": "Kitchen knife linked to evidence.E1.",
                        "attribution": "Officer",
                        "source_excerpt": "kitchen knife near the door",
                        "temporal_information": None,
                        "evidence_refs": [ev1.ref],
                    }
                ],
            }
        )
        ext_svc = ContextExtractionService(ws, ctx_svc, stub)
        ext_res = ext_svc.extract_note("CASE-ASSOC", "notes.N1")
        assert stub.last_payload is not None
        assert any(e["ref"] == ev1.ref for e in stub.last_payload["known_evidence"])
        assert len(ctx_svc.list_context_records("CASE-ASSOC")) == 1

        accepted = ext_svc.accept_candidate("CASE-ASSOC", ext_res.candidates[0].candidate_id)
        assert any(r.target_ref == ev1.ref for r in accepted.references)


def test_c4_legacy_json_migration_and_counter_advancement(tmp_path: Path) -> None:
    legacy_root = tmp_path / "legacy_yolo"
    img_path = tmp_path / "legacy.png"
    img_path.write_bytes(_make_solid_png(100, 80))

    legacy_store = YoloCaseStore(base_dir=legacy_root)
    legacy_svc = YoloDetectionService(legacy_store, StubDetectorBackend())
    photo = legacy_svc.register_photo("CASE-LEG", img_path, room="hall")
    vocab = load_vocabulary()
    run_res = legacy_svc.run_sam3_worker("CASE-LEG", photo.photo_id, StubSAM3Worker(vocab), vocabulary=vocab)
    legacy_svc.confirm_detection("CASE-LEG", run_res.candidates[0].ref)
    legacy_svc.promote_detection_to_evidence("CASE-LEG", run_res.candidates[0].ref, label="Legacy Knife")

    with InvestigationWorkspace(tmp_path / "ws") as ws:
        ctx_svc = CaseContextService(ws)
        bridge = VisualPersistenceBridge(ws, ctx_svc)
        imp = bridge.import_legacy_yolo_case(
            legacy_store, "CASE-LEG", create_case_if_missing=True, title="Migrated Legacy Case"
        )
        assert imp.photos_imported == 1
        assert imp.runs_imported == 1
        assert imp.candidates_imported >= 1
        assert imp.reviews_imported == 1
        assert imp.evidence_imported == 1
        assert ws.verify_workspace_integrity(raise_on_error=True)["ok"] is True

        # Next allocated evidence ID must be E2 (no collision with imported E1)
        new_svc = bridge.create_detection_service(StubDetectorBackend())
        ev2, _ = new_svc.create_manual_evidence("CASE-LEG", label="Post-Migration Evidence")
        assert ev2.ref == "evidence.E2"

        # Duplicate import rejected
        with pytest.raises(DuplicateIdentifierError):
            bridge.import_legacy_yolo_case(legacy_store, "CASE-LEG")


def test_c4_integrity_tamper_restart_and_cross_case_isolation(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    img_path = tmp_path / "scene.png"
    img_path.write_bytes(_make_solid_png(80, 60))

    with InvestigationWorkspace(ws_root) as ws:
        ctx_svc = CaseContextService(ws)
        ctx_svc.create_case("CASE-A", "Case A")
        ctx_svc.create_case("CASE-B", "Case B")
        bridge = VisualPersistenceBridge(ws, ctx_svc)
        svc = bridge.create_detection_service(StubDetectorBackend())
        photo = svc.register_photo("CASE-A", img_path)
        vocab = load_vocabulary()
        run_res = svc.run_sam3_worker("CASE-A", photo.photo_id, StubSAM3Worker(vocab), vocabulary=vocab)
        cand = run_res.candidates[0]
        ctx_b = ctx_svc.create_context_record("CASE-B", "observation", "Case B obs")

        # Cross-case visual linking rejected
        with pytest.raises(ReferenceResolutionError):
            bridge.associate_context_with_visual("CASE-B", ctx_b.ref, "detection", cand.ref)

    # Reopen workspace -> records & masks survive intact
    with InvestigationWorkspace(ws_root) as ws2:
        ctx2 = CaseContextService(ws2)
        bridge2 = VisualPersistenceBridge(ws2, ctx2)
        assert len(bridge2.yolo_store.list_photos("CASE-A")) == 1
        assert ws2.verify_workspace_integrity(raise_on_error=True)["ok"] is True

        # Tamper with stored .npz mask -> verify_workspace_integrity detects failure
        cand2 = bridge2.yolo_store.list_candidates("CASE-A")[0]
        assert cand2.mask_ref is not None
        mask_file = ws2.assets.resolve_asset_path("CASE-A", cand2.mask_ref)
        mask_file.write_bytes(b"corrupted-npz")
        report = ws2.verify_workspace_integrity()
        assert report["ok"] is False
        assert any(f["type"] == "mask" for f in report["asset_failures"])


def test_c4_failure_injection_and_all_or_nothing_rollback(tmp_path: Path, monkeypatch) -> None:
    import hashlib
    import numpy as np
    import pytest
    from src.persistence.exceptions import DatabaseError
    from src.yolo.exceptions import IntegrityError as YoloIntegrityError
    from src.yolo.models import DetectionCandidate, DetectionRun

    ws_root = tmp_path / "ws"
    img1 = tmp_path / "scene1.png"
    img2 = tmp_path / "scene2.png"
    img1.write_bytes(_make_solid_png(64, 48, (20, 40, 60)))
    img2.write_bytes(_make_solid_png(72, 54, (90, 30, 10)))

    with InvestigationWorkspace(ws_root) as ws:
        ctx_svc = CaseContextService(ws)
        ctx_svc.create_case("CASE-FAIL", "Failure Injection Case")
        bridge = VisualPersistenceBridge(ws, ctx_svc)
        svc = bridge.create_detection_service(StubDetectorBackend())
        vocab = load_vocabulary()

        # Pre-existing photo, Run 1, confirmed evidence
        p1 = svc.register_photo("CASE-FAIL", img1)
        p1_orig_file = ws.assets.resolve_asset_path("CASE-FAIL", p1.original_path)
        p1_bytes_before = p1_orig_file.read_bytes()
        r1 = svc.run_sam3_worker("CASE-FAIL", p1.photo_id, StubSAM3Worker(vocab), vocabulary=vocab)
        c1_id = r1.candidates[0].ref
        svc.confirm_detection("CASE-FAIL", c1_id, reviewer_id="det")
        svc.promote_detection_to_evidence("CASE-FAIL", c1_id, label="Preexisting Evidence", created_by="det")
        c2_id = r1.candidates[1].ref

        # 1. ingest_photo DB failure-injection -> 0 new DB rows, 0 orphan file, P1 byte-identical
        orig_tx = ws.db.transaction

        def _fail_next_tx(*args, **kwargs):
            raise DatabaseError("Injected DB failure")

        monkeypatch.setattr(ws.db, "transaction", _fail_next_tx)
        with pytest.raises(DatabaseError):
            bridge.yolo_store.ingest_photo("CASE-FAIL", source_path=img2)
        monkeypatch.setattr(ws.db, "transaction", orig_tx)

        assert len(bridge.yolo_store.list_photos("CASE-FAIL")) == 1
        assert list((ws.assets.get_case_dir("CASE-FAIL") / "photos" / "originals").iterdir()) == [p1_orig_file]
        assert p1_orig_file.read_bytes() == p1_bytes_before

        # 2a. save_sam3_inference_artifacts mid-write SHA mismatch -> cleans up Run 2 staged files, Run 1 intact
        m1_path = tmp_path / "m1.npz"
        m2_path = tmp_path / "m2.npz"
        np.savez_compressed(m1_path, mask=np.ones((48, 64), dtype=bool))
        np.savez_compressed(m2_path, mask=np.ones((48, 64), dtype=bool))
        m1_sha = hashlib.sha256(m1_path.read_bytes()).hexdigest()
        with pytest.raises(YoloIntegrityError):
            bridge.yolo_store.save_sam3_inference_artifacts(
                "CASE-FAIL",
                "RUN901",
                {"cfg": 1},
                [],
                {},
                {"r1": (m1_path, m1_sha, 10), "r2": (m2_path, "0" * 64, 10)},
            )
        assert not (ws.assets.get_case_dir("CASE-FAIL") / "inference" / "RUN901" / "configuration.json").exists()
        assert not (ws.assets.get_case_dir("CASE-FAIL") / "inference" / "RUN901" / "masks" / "r1.npz").exists()
        assert ws.verify_workspace_integrity(raise_on_error=True)["ok"] is True

        # 2b. save_detection_run DB failure after save_sam3_inference_artifacts -> cleans up Run 2 staged files & rows
        m2_sha = hashlib.sha256(m2_path.read_bytes()).hexdigest()
        rel_inf, stored_masks = bridge.yolo_store.save_sam3_inference_artifacts(
            "CASE-FAIL",
            "RUN902",
            {"cfg": 1},
            [],
            {},
            {"r1": (m1_path, m1_sha, 10)},
        )
        assert (ws.assets.get_case_dir("CASE-FAIL") / rel_inf / "masks" / "r1.npz").is_file()
        bad_cand = DetectionCandidate(
            det_id="d99",
            ref="photos.P1.d99",
            photo_id=p1.photo_id,
            run_id="RUN902",
            class_id=0,
            class_name="wallet",
            confidence=0.9,
            bbox_xyxy=(1.0, 1.0, 10.0, 10.0),
            image_width=64,
            image_height=48,
            normalized_bbox_xyxy=(0.01, 0.01, 0.2, 0.2),
            mask_ref=stored_masks["r1"]["mask_ref"],
            mask_sha256=stored_masks["r1"]["mask_sha256"],
        )
        def _fail_once_tx(*args, **kwargs):
            monkeypatch.setattr(ws.db, "transaction", orig_tx)
            raise DatabaseError("Injected DB failure")

        bridge.yolo_store.save_candidates("CASE-FAIL", [bad_cand])
        monkeypatch.setattr(ws.db, "transaction", _fail_once_tx)
        with pytest.raises(DatabaseError):
            bridge.yolo_store.save_detection_run(
                "CASE-FAIL",
                DetectionRun(
                    run_id="RUN902",
                    photo_id=p1.photo_id,
                    case_id="CASE-FAIL",
                    model_name="sam3",
                    model_version="v1",
                    weights_identifier="sam3",
                    confidence_threshold=0.25,
                    iou_threshold=0.5,
                    image_size=640,
                    device="cpu",
                    executed_at="2026-12-12T00:00:00Z",
                    status="completed",
                ),
            )
        monkeypatch.setattr(ws.db, "transaction", orig_tx)
        assert not (ws.assets.get_case_dir("CASE-FAIL") / rel_inf / "masks" / "r1.npz").exists()
        assert len(bridge.yolo_store.list_detection_runs("CASE-FAIL")) == 1

        # 3a. import_legacy_yolo_case corrupted 2nd mask SHA-256 -> case NOT created, 0 files copied
        legacy_root = tmp_path / "legacy"
        legacy_store = YoloCaseStore(base_dir=legacy_root)
        lp1 = legacy_store.ingest_photo("CASE-IMP-FAIL", source_path=img1)
        legacy_case_dir = legacy_store._get_case_dir("CASE-IMP-FAIL")
        bad_mask_file = legacy_case_dir / "inference" / "RUN001" / "masks" / "m_bad.npz"
        bad_mask_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(bad_mask_file, mask=np.ones((48, 64), dtype=bool))
        legacy_store.save_candidates(
            "CASE-IMP-FAIL",
            [
                DetectionCandidate(
                    det_id="d1",
                    ref="photos.P1.d1",
                    photo_id=lp1.photo_id,
                    run_id="RUN001",
                    class_id=0,
                    class_name="wallet",
                    confidence=0.9,
                    bbox_xyxy=(1.0, 1.0, 10.0, 10.0),
                    image_width=64,
                    image_height=48,
                    normalized_bbox_xyxy=(0.01, 0.01, 0.2, 0.2),
                    mask_ref="inference/RUN001/masks/m_bad.npz",
                    mask_sha256="f" * 64,
                )
            ],
        )
        with pytest.raises(YoloIntegrityError):
            bridge.import_legacy_yolo_case(legacy_store, "CASE-IMP-FAIL", create_case_if_missing=True)
        assert not ws.assets.get_case_dir("CASE-IMP-FAIL").exists()
        assert all(c["case_id"] != "CASE-IMP-FAIL" for c in ws.list_cases())

        # 3b. import_legacy_yolo_case DB error mid-transaction -> auto-created case absent & copied files cleaned up
        good_sha = hashlib.sha256(bad_mask_file.read_bytes()).hexdigest()
        legacy_store.save_candidates(
            "CASE-IMP-FAIL",
            [
                DetectionCandidate(
                    det_id="d1",
                    ref="photos.P1.d1",
                    photo_id=lp1.photo_id,
                    run_id="RUN001",
                    class_id=0,
                    class_name="wallet",
                    confidence=0.9,
                    bbox_xyxy=(1.0, 1.0, 10.0, 10.0),
                    image_width=64,
                    image_height=48,
                    normalized_bbox_xyxy=(0.01, 0.01, 0.2, 0.2),
                    mask_ref="inference/RUN001/masks/m_bad.npz",
                    mask_sha256=good_sha,
                )
            ],
        )
        monkeypatch.setattr(ws.db, "transaction", _fail_next_tx)
        with pytest.raises(DatabaseError):
            bridge.import_legacy_yolo_case(legacy_store, "CASE-IMP-FAIL", create_case_if_missing=True)
        monkeypatch.setattr(ws.db, "transaction", orig_tx)
        assert not ws.assets.get_case_dir("CASE-IMP-FAIL").exists()
        assert all(c["case_id"] != "CASE-IMP-FAIL" for c in ws.list_cases())

        # 4. Evidence promotion failure-injection -> 0 partial evidence or evidence_events
        c3_id = r1.candidates[2].ref
        svc.confirm_detection("CASE-FAIL", c3_id, reviewer_id="det")
        ev_count_before = len(bridge.yolo_store.list_evidence("CASE-FAIL"))
        monkeypatch.setattr(
            bridge.yolo_store,
            "_insert_evidence_event_conn",
            lambda *a, **kw: (_ for _ in ()).throw(DatabaseError("Injected ev event error")),
        )
        with pytest.raises(DatabaseError):
            svc.promote_detection_to_evidence("CASE-FAIL", c3_id, label="Should Rollback", created_by="det")
        assert len(bridge.yolo_store.list_evidence("CASE-FAIL")) == ev_count_before

        # 5. Investigator review failure-injection -> candidate stays unreviewed, 0 partial detection_reviews
        rev_count_before = len(bridge.yolo_store.list_review_events("CASE-FAIL", c2_id))
        monkeypatch.setattr(
            bridge.yolo_store,
            "_insert_review_event_conn",
            lambda *a, **kw: (_ for _ in ()).throw(DatabaseError("Injected review event error")),
        )
        with pytest.raises(DatabaseError):
            svc.confirm_detection("CASE-FAIL", c2_id, reviewer_id="det")
        assert bridge.yolo_store.get_candidate("CASE-FAIL", c2_id).disposition == "unreviewed"
        assert len(bridge.yolo_store.list_review_events("CASE-FAIL", c2_id)) == rev_count_before
        assert ws.verify_workspace_integrity(raise_on_error=True)["ok"] is True
