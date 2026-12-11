"""Decoupled Colab / Kaggle GPU worker for SAM 3 inference packages (Stage V6).

Offline-safe: torch, transformers, and PIL are lazy-imported only inside `execute_gpu_job`.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.yolo.postprocess import RawSAM3Prediction, postprocess_predictions
from src.yolo.sam3_backend import (
    MaskArtifact,
    SAM3InferenceRequest,
    SAM3InferenceResponse,
    SAM3ModelProvenance,
    _postprocess_config_from_dict,
    load_request_package,
    load_response_package,
    save_mask_artifact,
    write_response_package,
)
from src.yolo.vocabulary import load_vocabulary


def _get_hf_token() -> str | None:
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    try:
        from google.colab import userdata  # type: ignore[import-not-found]
        return userdata.get("HF_TOKEN")
    except Exception:
        return None


def execute_gpu_job(
    request_dir: Path,
    photos_dir: Path,
    output_dir: Path,
    *,
    vocab_path: Path | None = None,
    precision: str = "fp16",
    reuse_embeddings: bool = False,
    resume: bool = False,
) -> SAM3InferenceResponse:
    """Execute a single SAM3InferenceRequest on GPU (with graceful failed response if deps missing)."""
    request: SAM3InferenceRequest = load_request_package(request_dir)
    pp_cfg = _postprocess_config_from_dict(request.postprocess_config)

    if resume and (output_dir / "response.json").is_file():
        existing = load_response_package(output_dir)
        if existing.status == "completed" and existing.request_id == request.request_id:
            return existing

    img_path = photos_dir / request.image_relative_path
    if not img_path.is_file():
        resp = SAM3InferenceResponse(
            request_id=request.request_id,
            case_id=request.case_id,
            photo_id=request.photo_id,
            photo_sha256=request.photo_sha256,
            status="failed",
            provenance=SAM3ModelProvenance(
                model_id=request.model_id,
                vocabulary_version=request.vocabulary_version,
                vocabulary_sha256=request.vocabulary_sha256,
                postprocess_version=pp_cfg.configuration_version,
                postprocess_sha256=pp_cfg.config_sha256(),
            ),
            errors=[f"Photo not found: {img_path}"],
            completed_at=datetime.now(timezone.utc).isoformat(),
        )
        write_response_package(resp, output_dir)
        return resp

    actual_sha = hashlib.sha256(img_path.read_bytes()).hexdigest()
    if actual_sha != request.photo_sha256.lower():
        resp = SAM3InferenceResponse(
            request_id=request.request_id,
            case_id=request.case_id,
            photo_id=request.photo_id,
            photo_sha256=request.photo_sha256,
            status="failed",
            provenance=SAM3ModelProvenance(
                model_id=request.model_id,
                vocabulary_version=request.vocabulary_version,
                vocabulary_sha256=request.vocabulary_sha256,
                postprocess_version=pp_cfg.configuration_version,
                postprocess_sha256=pp_cfg.config_sha256(),
            ),
            errors=[f"Photo SHA-256 mismatch: expected {request.photo_sha256}, got {actual_sha}"],
            completed_at=datetime.now(timezone.utc).isoformat(),
        )
        write_response_package(resp, output_dir)
        return resp

    try:
        import torch  # type: ignore[import-not-found]
        import transformers  # type: ignore[import-not-found]
        from PIL import Image, ImageOps  # type: ignore[import-not-found]
        from transformers import Sam3Model, Sam3Processor  # type: ignore[import-not-found]
    except Exception as exc:
        resp = SAM3InferenceResponse(
            request_id=request.request_id,
            case_id=request.case_id,
            photo_id=request.photo_id,
            photo_sha256=request.photo_sha256,
            status="failed",
            provenance=SAM3ModelProvenance(
                model_id=request.model_id,
                vocabulary_version=request.vocabulary_version,
                vocabulary_sha256=request.vocabulary_sha256,
                postprocess_version=pp_cfg.configuration_version,
                postprocess_sha256=pp_cfg.config_sha256(),
            ),
            errors=[f"Required GPU/SAM3 dependencies unavailable: {type(exc).__name__}: {exc}"],
            completed_at=datetime.now(timezone.utc).isoformat(),
        )
        write_response_package(resp, output_dir)
        return resp

    vocab = load_vocabulary(vocab_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if (device == "cuda" and precision == "fp16") else torch.float32
    hw_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    token = _get_hf_token()

    processor = Sam3Processor.from_pretrained(request.model_id, token=token)
    model = Sam3Model.from_pretrained(request.model_id, torch_dtype=dtype, token=token).to(device)
    model.eval()
    checkpoint_rev = getattr(getattr(model, "config", None), "_commit_hash", "unknown")

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    with Image.open(img_path) as im:
        rgb_img = ImageOps.exif_transpose(im).convert("RGB")

    # V6.7: Safe embedding-reuse capability check with clean fallback
    embedding_reused = False
    image_embeddings = None
    if reuse_embeddings and hasattr(model, "get_image_embeddings"):
        try:
            enc_inputs = processor(images=rgb_img, return_tensors="pt").to(device)
            with torch.no_grad():
                image_embeddings = model.get_image_embeddings(enc_inputs["pixel_values"])
            embedding_reused = True
        except Exception:
            image_embeddings = None
            embedding_reused = False

    raw_preds: list[RawSAM3Prediction] = []
    raw_dicts: list[dict[str, Any]] = []
    mask_artifacts: list[MaskArtifact] = []
    raw_counter = 1

    for concept in request.selected_concepts:
        prompt = str(concept["prompts"][0])
        conf_thresh = float(concept.get("confidence_threshold", pp_cfg.default_confidence_threshold))
        mask_thresh = float(concept.get("mask_threshold", 0.50))

        inputs = processor(images=rgb_img, text=prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            if embedding_reused and image_embeddings is not None:
                try:
                    outputs = model(image_embeddings=image_embeddings, input_ids=inputs["input_ids"])
                except Exception:
                    outputs = model(**inputs)
                    embedding_reused = False
            else:
                outputs = model(**inputs)

        results = processor.post_process_instance_segmentation(
            outputs,
            threshold=conf_thresh,
            mask_threshold=mask_thresh,
            target_sizes=inputs.get("original_sizes").tolist(),
        )[0]

        scores = results["scores"].detach().cpu().tolist()
        boxes = results["boxes"].detach().cpu().tolist()
        masks = results["masks"].detach().cpu().numpy()

        for score, box, mask_arr in zip(scores, boxes, masks):
            raw_id = f"raw_{raw_counter:03d}"
            mask_id = f"mask_{raw_counter:03d}"
            raw_counter += 1
            mask_bool = mask_arr.astype(bool)
            artifact = save_mask_artifact(mask_bool, output_dir, raw_id, mask_id)
            mask_artifacts.append(artifact)
            raw_preds.append(
                RawSAM3Prediction(
                    raw_id=raw_id,
                    photo_id=request.photo_id,
                    source_prompt=prompt,
                    confidence=float(score),
                    bbox_xyxy=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    image_width=request.image_width,
                    image_height=request.image_height,
                    mask=mask_bool,
                    mask_ref=artifact.relative_path,
                )
            )
            raw_dicts.append(
                {
                    "raw_id": raw_id,
                    "photo_id": request.photo_id,
                    "source_prompt": prompt,
                    "confidence": float(score),
                    "bbox_xyxy": [float(c) for c in box],
                    "mask_ref": artifact.relative_path,
                }
            )

    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    peak_mem = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2) if device == "cuda" else 0.0

    pp_res = postprocess_predictions(raw_preds, vocab, pp_cfg)
    provenance = SAM3ModelProvenance(
        model_id=request.model_id,
        checkpoint_revision=str(checkpoint_rev),
        transformers_version=str(transformers.__version__),
        torch_version=str(torch.__version__),
        precision="fp16" if dtype == torch.float16 else "fp32",
        attention_impl="sdpa",
        device=device,
        hardware_name=hw_name,
        embedding_reuse_used=embedding_reused,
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
        raw_predictions=raw_dicts,
        processed_retained=[asdict(p) for p in pp_res.retained],
        processed_suppressed=[asdict(p) for p in pp_res.suppressed],
        masks=mask_artifacts,
        inference_duration_ms=duration_ms,
        peak_gpu_memory_mb=peak_mem,
        errors=[],
        completed_at=datetime.now(timezone.utc).isoformat(),
        resumable=False,
    )
    write_response_package(resp, output_dir)
    return resp


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage V6 decoupled Colab/Kaggle SAM 3 GPU worker.")
    parser.add_argument("--request", type=Path, default=None, help="Single request package directory (with request.json).")
    parser.add_argument("--requests-dir", type=Path, default=None, help="Directory of request subdirectories.")
    parser.add_argument("--photos-dir", type=Path, required=True, help="Root directory containing image_relative_path.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Root output directory for response packages.")
    parser.add_argument("--vocab", type=Path, default=None, help="Optional path to forensic vocabulary JSON.")
    parser.add_argument("--precision", choices=("fp16", "fp32", "bf16"), default="fp16", help="Inference precision.")
    parser.add_argument("--reuse-embeddings", action="store_true", help="Attempt image-embedding reuse with safe fallback.")
    parser.add_argument("--resume", action="store_true", help="Skip completed requests and resume interrupted ones.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.request is None and args.requests_dir is None:
        raise SystemExit("Either --request or --requests-dir must be provided.")

    if args.request is not None:
        resp = execute_gpu_job(
            args.request,
            args.photos_dir,
            args.output_dir,
            vocab_path=args.vocab,
            precision=args.precision,
            reuse_embeddings=args.reuse_embeddings,
            resume=args.resume,
        )
        print(f"{resp.request_id}: status={resp.status}")
        return 0 if resp.status == "completed" else 1

    req_dirs = sorted(p for p in args.requests_dir.iterdir() if p.is_dir() and (p / "request.json").is_file())
    failures = 0
    for rdir in req_dirs:
        out_sub = args.output_dir / rdir.name
        resp = execute_gpu_job(
            rdir,
            args.photos_dir,
            out_sub,
            vocab_path=args.vocab,
            precision=args.precision,
            reuse_embeddings=args.reuse_embeddings,
            resume=args.resume,
        )
        print(f"{resp.request_id}: status={resp.status}")
        if resp.status != "completed":
            failures += 1
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
