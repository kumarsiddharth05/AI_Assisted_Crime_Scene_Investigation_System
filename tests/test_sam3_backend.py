"""Offline unit tests for Stage V6 decoupled SAM 3 inference contract & worker."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.yolo import (
    IntegrityError,
    MaskArtifact,
    PostProcessConfig,
    SAM3InferenceResponse,
    SAM3ModelProvenance,
    StubSAM3Worker,
    build_inference_request,
    load_mask_artifact,
    load_request_package,
    load_vocabulary,
    save_mask_artifact,
    validate_response_package,
    write_request_package,
    write_response_package,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_v6_01_cpu_isolation_no_torch_or_transformers() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import sys, src.yolo.sam3_backend; assert 'torch' not in sys.modules and 'transformers' not in sys.modules",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_v6_03_request_package_round_trip_and_deterministic_hash(tmp_path: Path) -> None:
    vocab = load_vocabulary()
    pp_cfg = PostProcessConfig()
    req1 = build_inference_request(
        request_id="REQ001",
        case_id="C_TEST",
        photo_id="P1",
        photo_sha256="a" * 64,
        image_relative_path="photos/originals/P1_original.jpg",
        image_width=640,
        image_height=480,
        vocabulary=vocab,
        postprocess_config=pp_cfg,
    )
    req2 = build_inference_request(
        request_id="REQ001",
        case_id="C_TEST",
        photo_id="P1",
        photo_sha256="a" * 64,
        image_relative_path="photos/originals/P1_original.jpg",
        image_width=640,
        image_height=480,
        vocabulary=vocab,
        postprocess_config=pp_cfg,
    )
    assert req1.request_sha256 == req2.request_sha256

    pkg_dir = tmp_path / "req_pkg"
    write_request_package(req1, pkg_dir)
    loaded = load_request_package(pkg_dir)
    assert loaded.request_id == "REQ001"
    assert loaded.request_sha256 == req1.request_sha256
    assert loaded.vocabulary_sha256 == vocab.config_sha256()


def test_v6_03_04_stub_worker_end_to_end_and_mask_validation(tmp_path: Path) -> None:
    vocab = load_vocabulary()
    img_path = tmp_path / "sample.jpg"
    img_bytes = b"fake-jpeg-bytes-for-hash-verification"
    img_path.write_bytes(img_bytes)
    img_sha = hashlib.sha256(img_bytes).hexdigest()

    req = build_inference_request(
        request_id="REQ002",
        case_id="C_TEST",
        photo_id="P1",
        photo_sha256=img_sha,
        image_relative_path="sample.jpg",
        image_width=100,
        image_height=80,
        vocabulary=vocab,
    )
    out_dir = tmp_path / "resp_pkg"
    worker = StubSAM3Worker(vocab)
    resp = worker.execute_request(req, img_path, out_dir)

    assert resp.status == "completed"
    assert len(resp.masks) == 3
    assert len(resp.processed_retained) == 3
    # Ensure raw JSON never embeds 2D pixel arrays
    resp_json = json.loads((out_dir / "response.json").read_text(encoding="utf-8"))
    for raw_item in resp_json["raw_predictions"]:
        assert "mask" not in raw_item
        assert raw_item["mask_ref"].startswith("masks/")

    validated = validate_response_package(
        out_dir,
        expected_photo_sha256=img_sha,
        expected_request_id="REQ002",
        verify_masks=True,
    )
    assert validated.request_id == "REQ002"

    loaded_mask = load_mask_artifact(validated.masks[0], out_dir)
    assert loaded_mask.shape == (80, 100)
    assert loaded_mask.dtype == bool


def test_v6_04_07_integrity_and_secret_leak_rejections(tmp_path: Path) -> None:
    vocab = load_vocabulary()
    img_path = tmp_path / "sample.jpg"
    img_path.write_bytes(b"photo-bytes")
    img_sha = hashlib.sha256(b"photo-bytes").hexdigest()

    req = build_inference_request(
        request_id="REQ003",
        case_id="C_TEST",
        photo_id="P1",
        photo_sha256=img_sha,
        image_relative_path="sample.jpg",
        image_width=50,
        image_height=50,
        vocabulary=vocab,
    )
    out_dir = tmp_path / "resp_pkg"
    StubSAM3Worker(vocab).execute_request(req, img_path, out_dir)

    # Wrong photo_sha256
    with pytest.raises(IntegrityError, match="photo_sha256 mismatch"):
        validate_response_package(out_dir, expected_photo_sha256="0" * 64)

    # Wrong request_id
    with pytest.raises(IntegrityError, match="request_id mismatch"):
        validate_response_package(out_dir, expected_request_id="WRONG")

    # Path traversal in MaskArtifact
    with pytest.raises(IntegrityError, match="masks/"):
        MaskArtifact("m1", "r1", "../escape.npz", "a" * 64, 50, 50, 10)

    # Tampered .npz mask bytes
    mask_file = out_dir / "masks" / "mask_001.npz"
    mask_file.write_bytes(b"tampered-bytes")
    with pytest.raises(IntegrityError, match="SHA-256 mismatch"):
        validate_response_package(out_dir, verify_masks=True)

    # Missing mask file
    mask_file.unlink()
    with pytest.raises(IntegrityError, match="Missing mask artifact"):
        validate_response_package(out_dir, verify_masks=True)

    # Secret-leak guard (V6-07)
    bad_resp = SAM3InferenceResponse(
        request_id="REQ003",
        case_id="C_TEST",
        photo_id="P1",
        photo_sha256=img_sha,
        status="failed",
        provenance=SAM3ModelProvenance(),
        errors=["leaked hf_AbCdEfGhIjKlMnOpQrSt"],
    )
    with pytest.raises(IntegrityError, match="Secret-leak guard"):
        write_response_package(bad_resp, tmp_path / "leak_pkg")


def test_v6_05_09_job_lifecycle_interrupted_resumed_and_failed(tmp_path: Path) -> None:
    vocab = load_vocabulary()
    img_path = tmp_path / "sample.jpg"
    img_path.write_bytes(b"lifecycle-bytes")
    img_sha = hashlib.sha256(b"lifecycle-bytes").hexdigest()

    req = build_inference_request(
        request_id="REQ004",
        case_id="C_TEST",
        photo_id="P1",
        photo_sha256=img_sha,
        image_relative_path="sample.jpg",
        image_width=60,
        image_height=60,
        vocabulary=vocab,
    )
    pkg_dir = tmp_path / "job_pkg"

    interrupted = StubSAM3Worker(vocab, simulate_status="interrupted").execute_request(req, img_path, pkg_dir)
    assert interrupted.status == "interrupted"
    assert interrupted.resumable is True

    resumed = StubSAM3Worker(vocab, simulate_status="completed").execute_request(req, img_path, pkg_dir)
    assert resumed.status == "completed"
    assert resumed.resumable is False
    assert validate_response_package(pkg_dir, expected_request_id="REQ004").status == "completed"

    failed_dir = tmp_path / "failed_pkg"
    failed = StubSAM3Worker(vocab, simulate_status="failed", error_message="CUDA OOM").execute_request(
        req, img_path, failed_dir
    )
    assert failed.status == "failed"
    assert failed.resumable is False
    assert failed.errors == ["CUDA OOM"]


def test_sam3_colab_worker_cli_help() -> None:
    proc = subprocess.run(
        [sys.executable, "-B", "scripts/sam3_colab_worker.py", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--reuse-embeddings" in proc.stdout
    assert "--resume" in proc.stdout
