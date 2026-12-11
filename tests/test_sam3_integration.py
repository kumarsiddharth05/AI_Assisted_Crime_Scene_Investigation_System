"""Offline end-to-end integration tests for Stage V7 (SAM 3 + Module 2 + Module 1)."""

from __future__ import annotations

import hashlib
import json
import struct
import zlib
from pathlib import Path

import pytest

from src.analysis.pipeline import run_pipeline
from src.analysis.refs import resolve_ref
from src.analysis.tier_a import run_tier_a
from src.yolo import (
    DetectorError,
    IntegrityError,
    RawPrediction,
    StubDetectorBackend,
    StubSAM3Worker,
    YoloCaseStore,
    YoloCLI,
    YoloDetectionService,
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


def test_v7_end_to_end_sam3_workflow_and_module1_export(tmp_path: Path) -> None:
    store = YoloCaseStore(base_dir=tmp_path / "cases")
    service = YoloDetectionService(store=store, detector=StubDetectorBackend())

    img_bytes = _make_solid_png(120, 90)
    img_path = tmp_path / "scene.png"
    img_path.write_bytes(img_bytes)

    photo = service.register_photo("CASE_V7", img_path, room="kitchen")
    pre_sha = photo.sha256

    # Order vocabulary so bloodstain (P0) and custom prompt are within StubSAM3Worker's slice
    base_vocab = load_vocabulary()
    p0_concepts = tuple(c for c in base_vocab.concepts if c.priority == "P0")
    from src.yolo import ForensicVocabulary

    focused_vocab = ForensicVocabulary(
        configuration_version=base_vocab.configuration_version,
        concepts=p0_concepts,
        categories=tuple(dict.fromkeys(c.category for c in p0_concepts)),
        baseline_reference=base_vocab.baseline_reference,
    )
    custom_vocab = focused_vocab.with_custom_concepts(["crowbar"])
    worker = StubSAM3Worker(custom_vocab)

    run_res = service.run_sam3_worker(
        "CASE_V7",
        photo.photo_id,
        worker,
        vocabulary=focused_vocab,
        custom_prompts=["crowbar"],
        generate_preview=True,
        show_masks=True,
    )

    assert run_res.run.backend_type == "sam3"
    assert run_res.run.inference_dir == "inference/RUN001"
    assert len(run_res.candidates) == 3

    case_dir = store._get_case_dir("CASE_V7")
    assert (case_dir / "inference" / "RUN001" / "configuration.json").is_file()
    assert (case_dir / "inference" / "RUN001" / "raw_predictions.json").is_file()
    assert (case_dir / "inference" / "RUN001" / "processed_predictions.json").is_file()

    blood_cand = next(c for c in run_res.candidates if c.canonical_label == "bloodstain")
    assert blood_cand.display_label == "Suspected bloodstain"
    assert blood_cand.disposition == "unreviewed"
    assert store.verify_candidate_mask_integrity("CASE_V7", blood_cand.ref) is True

    # Preview generated without altering original photo SHA-256
    assert run_res.preview is not None
    assert Path(run_res.preview.preview_path).is_file()
    assert store.verify_photo_integrity("CASE_V7", photo.photo_id) is True
    assert hashlib.sha256((case_dir / photo.original_path).read_bytes()).hexdigest() == pre_sha

    # Investigator review + promotion + manual evidence
    confirmed, _ = service.confirm_detection("CASE_V7", blood_cand.ref)
    assert confirmed.canonical_label == "bloodstain"
    assert confirmed.mask_ref == blood_cand.mask_ref  # preserved across review

    other_cand = next(c for c in run_res.candidates if c.ref != blood_cand.ref)
    service.dismiss_detection("CASE_V7", other_cand.ref, "False positive reflection")
    service.promote_detection_to_evidence("CASE_V7", blood_cand.ref, description="Suspected trace on floor")
    service.create_manual_evidence("CASE_V7", "broken_lock", photo_refs=[photo.ref])

    # Export Draft-07 case_context and verify zero mask fields leaked
    exported = service.export_case_context("CASE_V7")
    serialized = json.dumps(exported.case_context)
    assert "mask_ref" not in serialized
    assert "mask_sha256" not in serialized
    assert "mask_area_pixels" not in serialized

    for ref in exported.exported_refs:
        assert resolve_ref(exported.case_context, ref) is not None

    flags = run_tier_a(exported.case_context)
    assert isinstance(flags, list)
    pipe_res = run_pipeline(exported.case_context, tier_a_only=True, write_audit=False)
    assert pipe_res.status == "success"


def test_v7_11_idempotent_duplicate_import(tmp_path: Path) -> None:
    store = YoloCaseStore(base_dir=tmp_path / "cases")
    service = YoloDetectionService(store=store, detector=StubDetectorBackend())
    img_path = tmp_path / "s.png"
    img_path.write_bytes(_make_solid_png(80, 60))
    photo = service.register_photo("CASE_IDEM", img_path)

    vocab = load_vocabulary()
    pkg_dir = tmp_path / "pkg"
    req, _ = service.create_sam3_request("CASE_IDEM", photo.photo_id, vocabulary=vocab, output_dir=pkg_dir)
    StubSAM3Worker(vocab).execute_request(req, store._get_case_dir("CASE_IDEM") / photo.original_path, pkg_dir)

    first = service.import_sam3_response("CASE_IDEM", pkg_dir)
    second = service.import_sam3_response("CASE_IDEM", pkg_dir)
    assert first.run.run_id == second.run.run_id
    assert "duplicate_import_skipped" in second.warnings
    assert len(service.list_detection_runs("CASE_IDEM")) == 1
    assert len(service.list_candidates("CASE_IDEM")) == len(first.candidates)


def test_v7_03_04_reject_tampered_and_non_completed_packages(tmp_path: Path) -> None:
    store = YoloCaseStore(base_dir=tmp_path / "cases")
    service = YoloDetectionService(store=store, detector=StubDetectorBackend())
    img_path = tmp_path / "s.png"
    img_path.write_bytes(_make_solid_png(80, 60))
    photo = service.register_photo("CASE_SEC", img_path)
    vocab = load_vocabulary()

    # Non-completed (interrupted) package rejected
    pkg_int = tmp_path / "pkg_int"
    req_int, _ = service.create_sam3_request("CASE_SEC", photo.photo_id, vocabulary=vocab, output_dir=pkg_int)
    StubSAM3Worker(vocab, simulate_status="interrupted").execute_request(
        req_int, store._get_case_dir("CASE_SEC") / photo.original_path, pkg_int
    )
    with pytest.raises(DetectorError, match="status='interrupted'"):
        service.import_sam3_response("CASE_SEC", pkg_int)

    # Corrupted mask in package rejected
    pkg_bad_mask = tmp_path / "pkg_bad_mask"
    req_ok, _ = service.create_sam3_request("CASE_SEC", photo.photo_id, vocabulary=vocab, output_dir=pkg_bad_mask)
    StubSAM3Worker(vocab).execute_request(
        req_ok, store._get_case_dir("CASE_SEC") / photo.original_path, pkg_bad_mask
    )
    (pkg_bad_mask / "masks" / "mask_001.npz").write_bytes(b"corrupted")
    with pytest.raises(IntegrityError, match="SHA-256 mismatch"):
        service.import_sam3_response("CASE_SEC", pkg_bad_mask)

    # Tampered original photo rejected on import
    pkg_good = tmp_path / "pkg_good"
    req_good, _ = service.create_sam3_request("CASE_SEC", photo.photo_id, vocabulary=vocab, output_dir=pkg_good)
    StubSAM3Worker(vocab).execute_request(
        req_good, store._get_case_dir("CASE_SEC") / photo.original_path, pkg_good
    )
    (store._get_case_dir("CASE_SEC") / photo.original_path).write_bytes(b"tampered-original")
    with pytest.raises(IntegrityError, match="Integrity verification failed"):
        service.import_sam3_response("CASE_SEC", pkg_good)


def test_v7_02_legacy_yolov8_compatibility_alongside_sam3(tmp_path: Path) -> None:
    store = YoloCaseStore(base_dir=tmp_path / "cases")
    stub_yolo = StubDetectorBackend(
        predictions=[RawPrediction(0, "knife", 0.91, (10.0, 10.0, 40.0, 40.0))]
    )
    service = YoloDetectionService(store=store, detector=stub_yolo)
    img_path = tmp_path / "legacy_and_sam3.png"
    img_path.write_bytes(_make_solid_png(100, 80))
    photo = service.register_photo("CASE_MIX", img_path, room="study")

    # Legacy YOLOv8 run
    yolo_res = service.run_detection("CASE_MIX", photo.photo_id)
    assert yolo_res.run.backend_type == "yolov8"
    legacy_cand = yolo_res.candidates[0]
    assert store.verify_candidate_mask_integrity("CASE_MIX", legacy_cand.ref) is None

    # SAM 3 run on same photo
    vocab = load_vocabulary()
    sam3_res = service.run_sam3_worker("CASE_MIX", photo.photo_id, StubSAM3Worker(vocab), vocabulary=vocab)
    assert sam3_res.run.backend_type == "sam3"
    sam3_cand = sam3_res.candidates[0]
    assert store.verify_candidate_mask_integrity("CASE_MIX", sam3_cand.ref) is True

    # Both reviewable, previewable, and schema-valid on export
    service.confirm_detection("CASE_MIX", legacy_cand.ref)
    service.confirm_detection("CASE_MIX", sam3_cand.ref)
    assert service.regenerate_preview("CASE_MIX", photo.photo_id, run_id=yolo_res.run.run_id).candidate_count == 1
    assert service.regenerate_preview("CASE_MIX", photo.photo_id, run_id=sam3_res.run.run_id).candidate_count == len(sam3_res.candidates)
    exported = service.export_case_context("CASE_MIX")
    assert len(exported.case_context["photos"][0]["detections"]) == 1 + len(sam3_res.candidates)


def test_v7_cli_sam3_request_import_review_and_export(tmp_path: Path) -> None:
    store = YoloCaseStore(base_dir=tmp_path / "cases")
    service = YoloDetectionService(store=store, detector=StubDetectorBackend())
    img_path = tmp_path / "cli_scene.png"
    img_path.write_bytes(_make_solid_png(100, 80))

    req_dir = tmp_path / "cli_pkg"
    vocab = load_vocabulary()

    # Pre-run StubSAM3Worker once we know the photo is registered via CLI:
    # First register & export request via CLI (options 1, 2, 14, 13)
    outputs_1: list[str] = []
    inputs_1 = iter([
        "1", "CLI_SAM3",
        "2", str(img_path), "hall", "n",
        "14", "P1", str(req_dir), "crowbar",
        "13",
    ])
    cli_1 = YoloCLI(service, input_fn=lambda _: next(inputs_1), output_fn=outputs_1.append)
    cli_1.run()
    assert (req_dir / "request.json").is_file()

    # Execute worker on exported request
    from src.yolo import load_request_package

    req = load_request_package(req_dir)
    StubSAM3Worker(vocab).execute_request(req, store._get_case_dir("CLI_SAM3") / "photos/originals/P1_original.png", req_dir)

    # Import response, view detections, confirm P1.d1, export case_context (15, 5, 6, 10, 13)
    outputs_2: list[str] = []
    inputs_2 = iter([
        "15", str(req_dir), "y",
        "5", "", "",
        "6", "photos.P1.d1", "C",
        "10", "",
        "13",
    ])
    cli_2 = YoloCLI(service, case_id="CLI_SAM3", input_fn=lambda _: next(inputs_2), output_fn=outputs_2.append)
    hist = cli_2.run()
    actions = [h.action for h in hist]
    assert "import_sam3_response" in actions
    assert "export_case_context" in actions
    assert service.list_candidates("CLI_SAM3", disposition="confirmed")[0].ref == "photos.P1.d1"
