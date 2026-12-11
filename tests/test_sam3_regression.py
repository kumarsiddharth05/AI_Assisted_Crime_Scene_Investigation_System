"""Stage V8 offline regression suite covering all 14 V8.4 critical edge cases & V8-03 CI isolation."""

from __future__ import annotations

import hashlib
import io
import json
import os
import struct
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pytest

from src.yolo import (
    DetectorError,
    ExclusionRegion,
    IntegrityError,
    InvalidTransitionError,
    MaskArtifact,
    PostProcessConfig,
    RawPrediction,
    RawSAM3Prediction,
    SAM3InferenceResponse,
    SAM3ModelProvenance,
    StubDetectorBackend,
    StubSAM3Worker,
    YoloCaseStore,
    YoloDetectionService,
    build_inference_request,
    load_vocabulary,
    postprocess_predictions,
    save_mask_artifact,
    write_request_package,
    write_response_package,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_solid_png(width: int, height: int, rgb: tuple[int, int, int] = (30, 60, 90)) -> bytes:
    sig = b"\x89PNG\r\n\x1a\n"
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    ihdr = struct.pack(">I", 13) + b"IHDR" + ihdr_data + struct.pack(">I", zlib.crc32(b"IHDR" + ihdr_data))
    row = b"\x00" + bytes(rgb) * width
    compressed = zlib.compress(row * height)
    idat = struct.pack(">I", len(compressed)) + b"IDAT" + compressed + struct.pack(">I", zlib.crc32(b"IDAT" + compressed))
    iend = struct.pack(">I", 0) + b"IEND" + struct.pack(">I", zlib.crc32(b"IEND"))
    return sig + ihdr + idat + iend


def _make_exif_jpeg(width: int, height: int, orientation: int) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    img = Image.new("RGB", (width, height), (50, 90, 140))
    exif = Image.Exif()
    exif[0x0112] = orientation
    img.save(buf, format="JPEG", exif=exif.tobytes())
    return buf.getvalue()


class _CustomRawWorker:
    """Offline test worker injecting custom RawSAM3Prediction batches."""

    def __init__(self, raws: list[RawSAM3Prediction], pp_cfg: PostProcessConfig | None = None) -> None:
        self.raws = raws
        self.pp_cfg = pp_cfg or PostProcessConfig()
        self.vocab = load_vocabulary()

    def execute_request(self, request, image_path: Path, output_dir: Path) -> SAM3InferenceResponse:
        masks: list[MaskArtifact] = []
        raw_dicts: list[dict] = []
        updated_raws: list[RawSAM3Prediction] = []
        for idx, r in enumerate(self.raws, start=1):
            m_ref = None
            if r.mask is not None:
                art = save_mask_artifact(r.mask, output_dir, r.raw_id, f"mask_{idx:03d}")
                masks.append(art)
                m_ref = art.relative_path
            updated_raws.append(
                RawSAM3Prediction(
                    r.raw_id, r.photo_id, r.source_prompt, r.confidence,
                    r.bbox_xyxy, r.image_width, r.image_height, mask=r.mask, mask_ref=m_ref,
                )
            )
            raw_dicts.append({
                "raw_id": r.raw_id, "photo_id": r.photo_id, "source_prompt": r.source_prompt,
                "confidence": r.confidence, "bbox_xyxy": list(r.bbox_xyxy), "mask_ref": m_ref,
            })
        pp_res = postprocess_predictions(updated_raws, self.vocab, self.pp_cfg)
        from dataclasses import asdict
        resp = SAM3InferenceResponse(
            request_id=request.request_id,
            case_id=request.case_id,
            photo_id=request.photo_id,
            photo_sha256=request.photo_sha256,
            status="completed",
            provenance=SAM3ModelProvenance(
                vocabulary_version=request.vocabulary_version,
                vocabulary_sha256=request.vocabulary_sha256,
                postprocess_version=self.pp_cfg.configuration_version,
                postprocess_sha256=self.pp_cfg.config_sha256(),
            ),
            raw_predictions=raw_dicts,
            processed_retained=[asdict(p) for p in pp_res.retained],
            processed_suppressed=[asdict(p) for p in pp_res.suppressed],
            masks=masks,
            inference_duration_ms=5.0,
            peak_gpu_memory_mb=0.0,
        )
        write_response_package(resp, output_dir)
        return resp


def test_v8_edge_01_zero_object_photograph(tmp_path: Path) -> None:
    store = YoloCaseStore(base_dir=tmp_path / "cases")
    service = YoloDetectionService(store, StubDetectorBackend())
    img_path = tmp_path / "empty.png"
    img_path.write_bytes(_make_solid_png(100, 80))
    photo = service.register_photo("CASE_E1", img_path, room="hall")

    res = service.run_sam3_worker("CASE_E1", photo.photo_id, _CustomRawWorker([]))
    assert res.run.status == "completed"
    assert len(res.candidates) == 0
    assert res.preview is not None and Path(res.preview.preview_path).is_file()
    exported = service.export_case_context("CASE_E1")
    assert exported.case_context["photos"][0]["detections"] == []


def test_v8_edge_02_zero_retained_all_suppressed(tmp_path: Path) -> None:
    store = YoloCaseStore(base_dir=tmp_path / "cases")
    service = YoloDetectionService(store, StubDetectorBackend())
    img_path = tmp_path / "suppressed.png"
    img_path.write_bytes(_make_solid_png(100, 100))
    photo = service.register_photo("CASE_E2", img_path)

    excl = ExclusionRegion("hud", (0, 0, 100, 30), "UI banner")
    pp_cfg = PostProcessConfig(exclusion_regions=(excl,))
    raws = [
        RawSAM3Prediction("r1", photo.photo_id, "knife", 0.10, (40, 40, 80, 80), 100, 100),  # below 0.25
        RawSAM3Prediction("r2", photo.photo_id, "person", 0.90, (10, 0, 50, 25), 100, 100),  # inside excl
    ]
    res = service.run_sam3_worker("CASE_E2", photo.photo_id, _CustomRawWorker(raws, pp_cfg), postprocess_config=pp_cfg)
    assert res.run.status == "completed"
    assert len(res.candidates) == 0
    assert res.run.suppressed_count == 2
    proc_path = store._get_case_dir("CASE_E2") / res.run.inference_dir / "processed_predictions.json"
    proc_data = json.loads(proc_path.read_text(encoding="utf-8"))
    assert len(proc_data["retained"]) == 0
    assert len(proc_data["suppressed"]) == 2


def test_v8_edge_03_high_volume_300_prediction_stress(tmp_path: Path) -> None:
    vocab = load_vocabulary()
    pp_cfg = PostProcessConfig(class_confidence_thresholds={"bloodstain": 0.35})
    raws: list[RawSAM3Prediction] = [
        RawSAM3Prediction("valid_k", "P1", "knife", 0.91, (10, 10, 45, 45), 400, 400),
        RawSAM3Prediction("valid_h", "P1", "handgun", 0.88, (200, 200, 250, 250), 400, 400),
    ]
    for i in range(150):
        raws.append(RawSAM3Prediction(f"low_{i}", "P1", "bloodstain", 0.28, (60, 60, 90, 90), 400, 400))
        raws.append(RawSAM3Prediction(f"dup_{i}", "P1", "kitchen knife", 0.50 + (i % 20) * 0.01, (11, 11, 44, 44), 400, 400))

    assert len(raws) == 302
    t0 = time.perf_counter()
    pp_res = postprocess_predictions(raws, vocab, pp_cfg)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 2000.0
    assert pp_res.retained_count == 2
    assert pp_res.suppressed_count == 300
    assert pp_res.suppression_summary == {"below_confidence_threshold": 150, "duplicate_same_class": 150}


def test_v8_edge_04_nearby_distinct_same_class_retained() -> None:
    vocab = load_vocabulary()
    raws = [
        RawSAM3Prediction("b1", "P1", "bloodstain", 0.80, (10, 10, 30, 30), 200, 200),
        RawSAM3Prediction("b2", "P1", "bloodstain", 0.78, (35, 10, 55, 30), 200, 200),
        RawSAM3Prediction("c1", "P1", "bullet_casing", 0.70, (80, 80, 90, 90), 200, 200),
        RawSAM3Prediction("c2", "P1", "bullet_casing", 0.69, (95, 80, 105, 90), 200, 200),
    ]
    res = postprocess_predictions(raws, vocab)
    assert res.retained_count == 4
    assert res.suppressed_count == 0


def test_v8_edge_05_legitimate_different_class_overlap(tmp_path: Path) -> None:
    store = YoloCaseStore(base_dir=tmp_path / "cases")
    service = YoloDetectionService(store, StubDetectorBackend())
    img_path = tmp_path / "overlap.png"
    img_path.write_bytes(_make_solid_png(100, 100))
    photo = service.register_photo("CASE_E5", img_path)

    m_knife = np.zeros((100, 100), dtype=bool)
    m_knife[20:50, 20:50] = True
    m_table = np.zeros((100, 100), dtype=bool)
    m_table[15:60, 15:60] = True

    raws = [
        RawSAM3Prediction("k1", photo.photo_id, "knife", 0.85, (20, 20, 50, 50), 100, 100, mask=m_knife),
        RawSAM3Prediction("t1", photo.photo_id, "table", 0.90, (15, 15, 60, 60), 100, 100, mask=m_table),
    ]
    res = service.run_sam3_worker("CASE_E5", photo.photo_id, _CustomRawWorker(raws))
    assert len(res.candidates) == 2
    for c in res.candidates:
        assert store.verify_candidate_mask_integrity("CASE_E5", c.ref) is True


def test_v8_edge_06_wrong_photo_or_mask_shape_rejected(tmp_path: Path) -> None:
    store = YoloCaseStore(base_dir=tmp_path / "cases")
    service = YoloDetectionService(store, StubDetectorBackend())
    p1_path = tmp_path / "p1.png"
    p1_path.write_bytes(_make_solid_png(100, 80, (10, 20, 30)))
    p2_path = tmp_path / "p2.png"
    p2_path.write_bytes(_make_solid_png(120, 90, (40, 50, 60)))
    p1 = service.register_photo("CASE_E6", p1_path)
    p2 = service.register_photo("CASE_E6", p2_path)

    vocab = load_vocabulary()
    pkg_dir = tmp_path / "pkg_wrong_photo"
    req_p2, _ = service.create_sam3_request("CASE_E6", p2.photo_id, vocabulary=vocab, output_dir=pkg_dir)
    StubSAM3Worker(vocab).execute_request(req_p2, store._get_case_dir("CASE_E6") / p2.original_path, pkg_dir)
    # Tamper response.json to claim photo_id=P1 while keeping P2's sha256
    resp_json = json.loads((pkg_dir / "response.json").read_text(encoding="utf-8"))
    resp_json["photo_id"] = p1.photo_id
    (pkg_dir / "response.json").write_text(json.dumps(resp_json), encoding="utf-8")

    with pytest.raises(IntegrityError, match="photo_sha256 mismatch"):
        service.import_sam3_response("CASE_E6", pkg_dir)
    assert len(service.list_candidates("CASE_E6")) == 0


def test_v8_edge_07_incomplete_or_malformed_response_rejected(tmp_path: Path) -> None:
    store = YoloCaseStore(base_dir=tmp_path / "cases")
    service = YoloDetectionService(store, StubDetectorBackend())
    p_path = tmp_path / "p.png"
    p_path.write_bytes(_make_solid_png(80, 60))
    service.register_photo("CASE_E7", p_path)

    empty_dir = tmp_path / "missing_resp"
    empty_dir.mkdir()
    with pytest.raises(IntegrityError, match="not found"):
        service.import_sam3_response("CASE_E7", empty_dir)

    bad_json_dir = tmp_path / "bad_json"
    bad_json_dir.mkdir()
    (bad_json_dir / "response.json").write_text("{truncated", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        service.import_sam3_response("CASE_E7", bad_json_dir)
    assert len(service.list_candidates("CASE_E7")) == 0


def test_v8_edge_08_post_import_corrupted_or_deleted_mask(tmp_path: Path) -> None:
    store = YoloCaseStore(base_dir=tmp_path / "cases")
    service = YoloDetectionService(store, StubDetectorBackend())
    p_path = tmp_path / "p.png"
    p_path.write_bytes(_make_solid_png(80, 60))
    photo = service.register_photo("CASE_E8", p_path)
    res = service.run_sam3_worker("CASE_E8", photo.photo_id, StubSAM3Worker(load_vocabulary()))
    cand = res.candidates[0]
    assert cand.mask_ref is not None
    mask_abs = store._get_case_dir("CASE_E8") / cand.mask_ref

    mask_abs.write_bytes(b"corrupted-npz")
    assert store.verify_candidate_mask_integrity("CASE_E8", cand.ref) is False
    with pytest.raises(IntegrityError, match="SHA-256 mismatch"):
        store.load_candidate_mask("CASE_E8", cand.ref)

    mask_abs.unlink()
    assert store.verify_candidate_mask_integrity("CASE_E8", cand.ref) is False
    with pytest.raises(IntegrityError, match="Missing mask artifact"):
        store.load_candidate_mask("CASE_E8", cand.ref)


def test_v8_edge_09_duplicate_import_idempotency(tmp_path: Path) -> None:
    store = YoloCaseStore(base_dir=tmp_path / "cases")
    service = YoloDetectionService(store, StubDetectorBackend())
    p_path = tmp_path / "p.png"
    p_path.write_bytes(_make_solid_png(80, 60))
    photo = service.register_photo("CASE_E9", p_path)
    vocab = load_vocabulary()
    pkg_dir = tmp_path / "pkg"
    req, _ = service.create_sam3_request("CASE_E9", photo.photo_id, vocabulary=vocab, output_dir=pkg_dir)
    StubSAM3Worker(vocab).execute_request(req, store._get_case_dir("CASE_E9") / photo.original_path, pkg_dir)

    r1 = service.import_sam3_response("CASE_E9", pkg_dir)
    r2 = service.import_sam3_response("CASE_E9", pkg_dir)
    assert r1.run.run_id == r2.run.run_id
    assert "duplicate_import_skipped" in r2.warnings
    assert len(service.list_candidates("CASE_E9")) == len(r1.candidates)


@pytest.mark.parametrize("orientation", [6, 8])
def test_v8_edge_10_exif_rotated_photographs(tmp_path: Path, orientation: int) -> None:
    store = YoloCaseStore(base_dir=tmp_path / "cases")
    service = YoloDetectionService(store, StubDetectorBackend())
    jpg_bytes = _make_exif_jpeg(64, 48, orientation)
    jpg_path = tmp_path / f"exif_{orientation}.jpg"
    jpg_path.write_bytes(jpg_bytes)

    photo = service.register_photo(f"CASE_EXIF_{orientation}", jpg_path)
    assert photo.width == 64 and photo.height == 48 and photo.exif_orientation == orientation
    orig_sha = photo.sha256

    req, _ = service.create_sam3_request(f"CASE_EXIF_{orientation}", photo.photo_id)
    assert (req.image_width, req.image_height) == (48, 64)

    res = service.run_sam3_worker(
        f"CASE_EXIF_{orientation}",
        photo.photo_id,
        StubSAM3Worker(load_vocabulary()),
        show_masks=True,
    )
    cand = res.candidates[0]
    mask = store.load_candidate_mask(f"CASE_EXIF_{orientation}", cand.ref)
    assert mask is not None and mask.shape == (64, 48)
    assert res.preview is not None and (res.preview.width, res.preview.height) == (48, 64)
    assert store.verify_photo_integrity(f"CASE_EXIF_{orientation}", photo.photo_id) is True
    assert hashlib.sha256((store._get_case_dir(f"CASE_EXIF_{orientation}") / photo.original_path).read_bytes()).hexdigest() == orig_sha


def test_v8_edge_11_legacy_yolov8_coexistence(tmp_path: Path) -> None:
    store = YoloCaseStore(base_dir=tmp_path / "cases")
    service = YoloDetectionService(
        store,
        StubDetectorBackend(predictions=[RawPrediction(0, "knife", 0.85, (10.0, 10.0, 40.0, 40.0))]),
    )
    p_path = tmp_path / "mix.png"
    p_path.write_bytes(_make_solid_png(100, 80))
    photo = service.register_photo("CASE_E11", p_path, room="study")

    y_res = service.run_detection("CASE_E11", photo.photo_id)
    s_res = service.run_sam3_worker("CASE_E11", photo.photo_id, StubSAM3Worker(load_vocabulary()))

    assert store.verify_candidate_mask_integrity("CASE_E11", y_res.candidates[0].ref) is None
    assert store.verify_candidate_mask_integrity("CASE_E11", s_res.candidates[0].ref) is True
    exported = service.export_case_context("CASE_E11")
    assert len(exported.case_context["photos"][0]["detections"]) == 1 + len(s_res.candidates)


def test_v8_edge_12_promotion_guard_on_sam3_candidates(tmp_path: Path) -> None:
    store = YoloCaseStore(base_dir=tmp_path / "cases")
    service = YoloDetectionService(store, StubDetectorBackend())
    p_path = tmp_path / "p.png"
    p_path.write_bytes(_make_solid_png(80, 60))
    photo = service.register_photo("CASE_E12", p_path)
    res = service.run_sam3_worker("CASE_E12", photo.photo_id, StubSAM3Worker(load_vocabulary()))

    c0, c1 = res.candidates[0], res.candidates[1]
    with pytest.raises(InvalidTransitionError, match="confirmed"):
        service.promote_detection_to_evidence("CASE_E12", c0.ref)

    service.dismiss_detection("CASE_E12", c1.ref, "Not relevant")
    with pytest.raises(InvalidTransitionError, match="confirmed"):
        service.promote_detection_to_evidence("CASE_E12", c1.ref)

    service.confirm_detection("CASE_E12", c0.ref)
    ev, _ = service.promote_detection_to_evidence("CASE_E12", c0.ref)
    assert c0.ref in ev.det_refs


def test_v8_edge_13_malicious_paths_and_secret_leak_blocked(tmp_path: Path) -> None:
    for bad_path in ("../escape.npz", "/abs/mask.npz", "C:\\evil.npz", "masks/sub\x00.npz"):
        with pytest.raises(IntegrityError):
            MaskArtifact("m1", "r1", bad_path, "a" * 64, 50, 50, 10)

    vocab = load_vocabulary()
    req = build_inference_request(
        request_id="REQ_hf_SecretToken12345",
        case_id="C1",
        photo_id="P1",
        photo_sha256="a" * 64,
        image_relative_path="p.png",
        image_width=50,
        image_height=50,
        vocabulary=vocab,
    )
    with pytest.raises(IntegrityError, match="Secret-leak guard"):
        write_request_package(req, tmp_path / "leak_req")


def test_v8_edge_14_original_modified_after_inference(tmp_path: Path) -> None:
    store = YoloCaseStore(base_dir=tmp_path / "cases")
    service = YoloDetectionService(store, StubDetectorBackend())
    p_path = tmp_path / "p.png"
    p_path.write_bytes(_make_solid_png(80, 60))
    photo = service.register_photo("CASE_E14", p_path)
    vocab = load_vocabulary()
    pkg_dir = tmp_path / "pkg"
    req, _ = service.create_sam3_request("CASE_E14", photo.photo_id, vocabulary=vocab, output_dir=pkg_dir)
    StubSAM3Worker(vocab).execute_request(req, store._get_case_dir("CASE_E14") / photo.original_path, pkg_dir)

    # Tamper original before import
    orig_abs = store._get_case_dir("CASE_E14") / photo.original_path
    saved_bytes = orig_abs.read_bytes()
    orig_abs.write_bytes(b"tampered")
    with pytest.raises(IntegrityError, match="Integrity verification failed"):
        service.import_sam3_response("CASE_E14", pkg_dir)

    # Restore, import cleanly, then tamper post-import
    orig_abs.write_bytes(saved_bytes)
    service.import_sam3_response("CASE_E14", pkg_dir)
    orig_abs.write_bytes(b"post-import-tamper")
    assert service.verify_case_photo_integrity("CASE_E14")[photo.photo_id] is False


def test_v8_03_zero_gpu_zero_credential_ci_isolation() -> None:
    env = {k: v for k, v in os.environ.items() if k != "HF_TOKEN"}
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import sys, src.yolo; assert 'torch' not in sys.modules and 'transformers' not in sys.modules",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
