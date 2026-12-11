"""Offline mocked tests for Roboflow Serverless SAM 3 integration (Step R1)."""

from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path

import httpx
import numpy as np
import pytest

from src.analysis.pipeline import run_pipeline
from src.analysis.refs import resolve_ref
from src.analysis.tier_a import run_tier_a
from src.yolo import (
    DetectorError,
    IntegrityError,
    RawPrediction,
    RoboflowConfig,
    RoboflowSAM3Worker,
    StubDetectorBackend,
    StubSAM3Worker,
    YoloCaseStore,
    YoloDetectionService,
    build_inference_request,
    decode_coco_rle,
    load_vocabulary,
    mask_to_bbox_xyxy,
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


def _encode_coco_leb128(mask: np.ndarray) -> dict[str, object]:
    """Reference COCO LEB128 RLE encoder (column-major / Fortran order)."""
    h, w = mask.shape
    flat = np.asarray(mask, dtype=bool).ravel(order="F")
    counts: list[int] = []
    cur_val = False
    run = 0
    for b in flat:
        if bool(b) == cur_val:
            run += 1
        else:
            counts.append(run)
            cur_val = bool(b)
            run = 1
    counts.append(run)

    out_chars: list[str] = []
    for i, x in enumerate(counts):
        val = x - counts[i - 2] if i > 2 else x
        more = True
        while more:
            c = val & 0x1F
            val >>= 5
            more = not ((val == 0 and (c & 0x10) == 0) or (val == -1 and (c & 0x10) != 0))
            if more:
                c |= 0x20
            out_chars.append(chr(c + 48))
    return {"size": [h, w], "counts": "".join(out_chars)}


def test_rle_leb128_roundtrip_bbox_and_validation() -> None:
    mask = np.zeros((40, 60), dtype=bool)
    mask[5:15, 10:25] = True
    mask[25:35, 40:55] = True

    rle = _encode_coco_leb128(mask)
    decoded = decode_coco_rle(rle, expected_height=40, expected_width=60)
    assert np.array_equal(decoded, mask)
    assert mask_to_bbox_xyxy(decoded) == (10.0, 5.0, 55.0, 35.0)

    # Uncompressed list[int] counts also supported
    uncomp = {"size": [4, 4], "counts": [4, 4, 8]}
    dec_uncomp = decode_coco_rle(uncomp, expected_height=4, expected_width=4)
    assert dec_uncomp.sum() == 4

    # Wrong size & corrupted counts sum rejected
    with pytest.raises(IntegrityError, match="size mismatch"):
        decode_coco_rle(rle, expected_height=50, expected_width=60)
    with pytest.raises(IntegrityError, match="Corrupted COCO RLE"):
        decode_coco_rle({"size": [4, 4], "counts": [1, 2, 3]}, expected_height=4, expected_width=4)


def test_rle_known_pycocotools_verified_string() -> None:
    # pycocotools-verified RLE for 4x5 mask with 5 runs (includes index-2 non-delta and negative delta 'O')
    expected = np.zeros((4, 5), dtype=bool)
    expected[1:4, 1] = True
    expected[0:2, 3] = True
    decoded = decode_coco_rle({"size": [4, 5], "counts": "534O2"}, expected_height=4, expected_width=5)
    assert np.array_equal(decoded, expected)


def test_roboflow_dynamic_batching_and_missing_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    vocab = load_vocabulary()
    monkeypatch.delenv("ROBOFLOW_API_KEY", raising=False)

    with pytest.raises(ValueError, match="max_batch_size"):
        RoboflowConfig(max_batch_size=17)

    img_path = tmp_path / "p.png"
    img_path.write_bytes(_make_solid_png(80, 60))
    import hashlib
    sha = hashlib.sha256(img_path.read_bytes()).hexdigest()
    req_30 = build_inference_request(
        request_id="REQ30",
        case_id="C1",
        photo_id="P1",
        photo_sha256=sha,
        image_relative_path="p.png",
        image_width=80,
        image_height=60,
        vocabulary=vocab,
        include_contextual=True,
    )
    assert len(req_30.selected_concepts) == 30

    # Missing key raises DetectorError before any network call
    with pytest.raises(DetectorError, match="ROBOFLOW_API_KEY"):
        RoboflowSAM3Worker(vocab).execute_request(req_30, img_path, tmp_path / "no_key")

    seen_batch_sizes: list[int] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        prompts = [p["text"] for p in body["prompts"]]
        seen_batch_sizes.append(len(prompts))
        assert request.headers["Authorization"] == "Bearer rf_test_secret_12345"
        return httpx.Response(
            200,
            json={"prompt_results": [{"echo": {"text": t}, "predictions": []} for t in prompts]},
        )

    client = httpx.Client(transport=httpx.MockTransport(_handler))
    worker = RoboflowSAM3Worker(
        vocab,
        config=RoboflowConfig(api_key="rf_test_secret_12345"),
        http_client=client,
    )
    resp = worker.execute_request(req_30, img_path, tmp_path / "out_30")
    assert resp.status == "completed"
    assert seen_batch_sizes == [16, 14]
    assert resp.provenance.batch_count == 2


@pytest.mark.parametrize("status_code", [401, 403])
def test_roboflow_auth_failure_non_resumable_and_no_secret_leak(
    tmp_path: Path, status_code: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    vocab = load_vocabulary()
    secret = "rf_super_secret_token_999"
    monkeypatch.setenv("ROBOFLOW_API_KEY", secret)

    img_path = tmp_path / "p.png"
    img_path.write_bytes(_make_solid_png(60, 60))
    import hashlib
    sha = hashlib.sha256(img_path.read_bytes()).hexdigest()
    req = build_inference_request(
        request_id="REQ_AUTH",
        case_id="C1",
        photo_id="P1",
        photo_sha256=sha,
        image_relative_path="p.png",
        image_width=60,
        image_height=60,
        vocabulary=vocab,
    )

    def _auth_fail(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, text=f"Unauthorized for {secret}")

    client = httpx.Client(transport=httpx.MockTransport(_auth_fail))
    out_dir = tmp_path / f"auth_{status_code}"
    resp = RoboflowSAM3Worker(vocab, http_client=client).execute_request(req, img_path, out_dir)
    assert resp.status == "failed"
    assert resp.resumable is False
    assert secret not in (out_dir / "response.json").read_text(encoding="utf-8")


@pytest.mark.parametrize("failure_mode", ["429", "timeout", "malformed_json"])
def test_roboflow_batch_checkpoint_resume_without_repeating_batch1(
    tmp_path: Path, failure_mode: str
) -> None:
    vocab = load_vocabulary()
    img_path = tmp_path / "p.png"
    img_path.write_bytes(_make_solid_png(60, 60))
    import hashlib
    sha = hashlib.sha256(img_path.read_bytes()).hexdigest()
    req = build_inference_request(
        request_id="REQ_RESUME",
        case_id="C1",
        photo_id="P1",
        photo_sha256=sha,
        image_relative_path="p.png",
        image_width=60,
        image_height=60,
        vocabulary=vocab,
        include_contextual=True,
    )

    m1 = np.zeros((60, 60), dtype=bool)
    m1[5:20, 5:20] = True
    rle1 = _encode_coco_leb128(m1)

    m2 = np.zeros((60, 60), dtype=bool)
    m2[30:45, 30:45] = True
    rle2 = _encode_coco_leb128(m2)

    call_log: list[int] = []
    phase = {"allow_batch2": False}

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        prompts = [p["text"] for p in body["prompts"]]
        batch_num = 1 if len(prompts) == 16 else 2
        call_log.append(batch_num)

        if batch_num == 1:
            results = []
            for t in prompts:
                preds = [{"format": "rle", "confidence": 0.88, "masks": rle1}] if t == "knife" else []
                results.append({"echo": {"text": t}, "predictions": preds})
            return httpx.Response(200, json={"prompt_results": results})

        if not phase["allow_batch2"]:
            if failure_mode == "429":
                return httpx.Response(429, text="Rate limited")
            if failure_mode == "timeout":
                raise httpx.ReadTimeout("Simulated timeout")
            return httpx.Response(200, text="{not-json")

        results = []
        for t in prompts:
            preds = [{"format": "rle", "confidence": 0.77, "masks": rle2}] if t == "chair" else []
            results.append({"echo": {"text": t}, "predictions": preds})
        return httpx.Response(200, json={"prompt_results": results})

    client = httpx.Client(transport=httpx.MockTransport(_handler))
    worker = RoboflowSAM3Worker(
        vocab, config=RoboflowConfig(api_key="rf_resume_key_123"), http_client=client
    )
    out_dir = tmp_path / "resume_pkg"

    r_int = worker.execute_request(req, img_path, out_dir)
    assert r_int.status == "interrupted"
    assert r_int.resumable is True
    assert call_log == [1, 2]
    assert (out_dir / "batch_checkpoint.json").is_file()

    # Resume: Batch 1 MUST NOT be repeated; only Batch 2 is requested
    phase["allow_batch2"] = True
    r_ok = worker.execute_request(req, img_path, out_dir)
    assert r_ok.status == "completed"
    assert call_log == [1, 2, 2]
    labels = {p["canonical_label"] for p in r_ok.processed_retained}
    assert labels == {"knife", "chair"}


def test_roboflow_end_to_end_workflow_and_coexistence(tmp_path: Path) -> None:
    store = YoloCaseStore(base_dir=tmp_path / "cases")
    service = YoloDetectionService(
        store,
        StubDetectorBackend(predictions=[RawPrediction(0, "knife", 0.90, (5.0, 5.0, 25.0, 25.0))]),
    )
    img_path = tmp_path / "scene.png"
    img_path.write_bytes(_make_solid_png(80, 60))
    photo = service.register_photo("CASE_RF", img_path, room="kitchen")
    orig_sha = photo.sha256

    # 1. Legacy YOLOv8 run
    y_res = service.run_detection("CASE_RF", photo.photo_id)
    assert store.verify_candidate_mask_integrity("CASE_RF", y_res.candidates[0].ref) is None

    # 2. Prior Colab stub SAM 3 run
    vocab = load_vocabulary()
    c_res = service.run_sam3_worker("CASE_RF", photo.photo_id, StubSAM3Worker(vocab), vocabulary=vocab)
    assert c_res.run.backend_type == "sam3"

    # 3. Primary Roboflow SAM 3 run (mocked HTTPX transport)
    m_blood = np.zeros((60, 80), dtype=bool)
    m_blood[20:40, 30:55] = True
    rle_blood = _encode_coco_leb128(m_blood)

    def _rf_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        prompts = [p["text"] for p in body["prompts"]]
        results = []
        for t in prompts:
            preds = [{"format": "rle", "confidence": 0.82, "masks": rle_blood}] if t == "bloodstain" else []
            results.append({"echo": {"text": t}, "predictions": preds})
        return httpx.Response(200, json={"prompt_results": results})

    rf_client = httpx.Client(transport=httpx.MockTransport(_rf_handler))
    rf_worker = RoboflowSAM3Worker(
        vocab, config=RoboflowConfig(api_key="rf_e2e_key_123"), http_client=rf_client
    )
    rf_res = service.run_roboflow_sam3("CASE_RF", photo.photo_id, worker=rf_worker, vocabulary=vocab)

    assert rf_res.run.device == "roboflow_api"
    assert len(rf_res.candidates) == 1
    rf_cand = rf_res.candidates[0]
    assert rf_cand.canonical_label == "bloodstain"
    assert rf_cand.display_label == "Suspected bloodstain"
    assert store.verify_candidate_mask_integrity("CASE_RF", rf_cand.ref) is True
    assert rf_res.preview is not None and Path(rf_res.preview.preview_path).is_file()
    assert store.verify_photo_integrity("CASE_RF", photo.photo_id) is True
    assert rf_res.photo.sha256 == orig_sha

    # Review, promote, manual evidence, export to frozen Module 1
    service.confirm_detection("CASE_RF", rf_cand.ref)
    service.promote_detection_to_evidence("CASE_RF", rf_cand.ref, description="Suspected stain")
    service.create_manual_evidence("CASE_RF", "broken_lock", photo_refs=[photo.ref])

    exported = service.export_case_context("CASE_RF")
    assert "mask_ref" not in json.dumps(exported.case_context)
    for ref in exported.exported_refs:
        assert resolve_ref(exported.case_context, ref) is not None
    assert isinstance(run_tier_a(exported.case_context), list)
    assert run_pipeline(exported.case_context, tier_a_only=True, write_audit=False).status == "success"
