"""Y9 Real-World YOLO Evaluation runner using frozen Module 2 production interfaces."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DATASET_DIR = REPO_ROOT / "data" / "models" / "evaluation" / "Mock_Crime_Scene_Photos"
WEIGHTS_PATH = REPO_ROOT / "data" / "models" / "models" / "yolov8n.pt"
EVAL_STORE_DIR = REPO_ROOT / "data" / "eval_cases" / "y9_eval"
OUTPUT_DIR = REPO_ROOT / "reports" / "yolo_y9"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_info() -> dict[str, Any]:
    def _run(args: list[str]) -> str:
        res = subprocess.run(args, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
        return res.stdout.strip()

    return {
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "commit_sha": _run(["git", "rev-parse", "HEAD"]),
        "working_tree_status": _run(["git", "status", "--short"]),
    }


def _compute_stats(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"min": None, "median": None, "max": None}
    return {
        "min": round(min(values), 4),
        "median": round(statistics.median(values), 4),
        "max": round(max(values), 4),
    }


def validate_dataset(dataset_dir: Path) -> list[dict[str, Any]]:
    from PIL import Image
    from src.yolo.preview import prepare_image_metadata, read_exif_orientation
    from src.yolo.store import YoloCaseStore

    store = YoloCaseStore(base_dir=EVAL_STORE_DIR)
    records: list[dict[str, Any]] = []
    seen_hashes: dict[str, str] = {}

    for category_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
        category = category_dir.name
        for img_path in sorted(p for p in category_dir.iterdir() if p.is_file()):
            raw_bytes = img_path.read_bytes()
            sha256 = hashlib.sha256(raw_bytes).hexdigest()
            duplicate_of = seen_hashes.get(sha256)
            if duplicate_of is None:
                seen_hashes[sha256] = f"{category}/{img_path.name}"

            fmt: str | None = None
            enc_w: int | None = None
            enc_h: int | None = None
            disp_w: int | None = None
            disp_h: int | None = None
            exif_orientation: int | None = None
            header_error: str | None = None
            decode_error: str | None = None

            try:
                fmt, enc_w, enc_h = store._inspect_image_header(raw_bytes)
                exif_orientation = read_exif_orientation(raw_bytes)
                meta = prepare_image_metadata(img_path)
                disp_w = meta.display_width
                disp_h = meta.display_height
            except Exception as exc:
                header_error = str(exc)

            try:
                with Image.open(img_path) as im:
                    im.verify()
                with Image.open(img_path) as im:
                    im.load()
            except Exception as exc:
                decode_error = str(exc)

            records.append(
                {
                    "dataset_category": category,
                    "filename": img_path.name,
                    "source_path": str(img_path),
                    "file_format": fmt,
                    "file_size_bytes": len(raw_bytes),
                    "encoded_width": enc_w,
                    "encoded_height": enc_h,
                    "display_width": disp_w,
                    "display_height": disp_h,
                    "exif_orientation": exif_orientation,
                    "sha256": sha256,
                    "duplicate_of": duplicate_of,
                    "header_status": "ok" if header_error is None else "error",
                    "header_error": header_error,
                    "decode_status": "ok" if decode_error is None else "error",
                    "decode_error": decode_error,
                    "valid": header_error is None and decode_error is None,
                }
            )

    return records


def summarize_group(per_image: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(per_image)
    succeeded = [r for r in per_image if r["execution_status"] == "completed"]
    failed = [r for r in per_image if r["execution_status"] != "completed"]
    zero_det = [r for r in succeeded if r["candidate_count"] == 0]
    truncated_runs = [r for r in succeeded if r["truncated"]]
    integrity_failures = [
        r
        for r in per_image
        if not r["registered_integrity_ok"] or not r["source_integrity_ok"]
    ]

    class_counts: Counter[str] = Counter()
    confidences: list[float] = []
    latencies: list[float] = []

    for r in succeeded:
        latencies.append(r["inference_latency_ms"])
        for c in r["candidates"]:
            class_counts[c["class_name"]] += 1
            confidences.append(float(c["confidence"]))

    return {
        "total_photographs": total,
        "succeeded_photographs": len(succeeded),
        "failed_photographs": len(failed),
        "zero_detection_photographs": len(zero_det),
        "total_candidates": sum(r["candidate_count"] for r in succeeded),
        "unique_classes": sorted(class_counts.keys()),
        "per_class_frequency": dict(sorted(class_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "confidence_stats": _compute_stats(confidences),
        "latency_ms_stats": _compute_stats(latencies),
        "truncation_count": len(truncated_runs),
        "integrity_failure_count": len(integrity_failures),
    }


def write_markdown_report(results: dict[str, Any], out_path: Path) -> None:
    env = results["environment"]
    cfg = results["inference_config"]
    agg = results["aggregates"]
    lines: list[str] = [
        "# Y9 Real-World YOLO Evaluation Report",
        "",
        f"Generated at: `{results['generated_at']}`",
        "",
        "## 1. Environment",
        f"- Git branch: `{env['git']['branch']}`",
        f"- Git commit: `{env['git']['commit_sha']}`",
        f"- Python: `{env['python_version']}` (`{env['python_executable']}`)",
        f"- Ultralytics: `{env['packages'].get('ultralytics')}`, PyTorch: `{env['packages'].get('torch')}`, OpenCV: `{env['packages'].get('cv2')}`, Pillow: `{env['packages'].get('PIL')}`",
        f"- CUDA available: `{env['cuda_available']}` (device count: `{env['cuda_device_count']}`)",
        f"- Weights: `{cfg['weights_path']}` (SHA-256: `{cfg['weights_sha256']}`)",
        "",
        "## 2. Inference Configuration",
        f"- Model: `{cfg['model_name']}`",
        f"- Device requested: `{cfg['device_requested']}` -> resolved: `{cfg['device_resolved']}`",
        f"- Confidence threshold: `{cfg['confidence_threshold']}`",
        f"- IoU threshold: `{cfg['iou_threshold']}`",
        f"- Image size: `{cfg['image_size']}`",
        f"- Max candidates: `{cfg['max_candidates']}`",
        f"- Model initialization time: `{results['model_init_ms']:.2f} ms`",
        "",
        "## 3. Aggregate Results",
        "",
        "| Metric | Labelled | Unlabelled | Complete Dataset |",
        "|---|---:|---:|---:|",
    ]
    for label, key in [
        ("Total photographs", "total_photographs"),
        ("Successfully processed", "succeeded_photographs"),
        ("Failed", "failed_photographs"),
        ("Zero detections", "zero_detection_photographs"),
        ("Total detection candidates", "total_candidates"),
        ("Unique detected classes", "unique_classes"),
        ("Candidate truncations", "truncation_count"),
        ("Integrity failures", "integrity_failure_count"),
    ]:
        l_val = len(agg["Labelled"][key]) if key == "unique_classes" else agg["Labelled"][key]
        u_val = len(agg["Unlabelled"][key]) if key == "unique_classes" else agg["Unlabelled"][key]
        c_val = len(agg["Complete"][key]) if key == "unique_classes" else agg["Complete"][key]
        lines.append(f"| {label} | {l_val} | {u_val} | {c_val} |")

    lines.extend([
        "",
        "## 4. Per-Image Summary",
        "",
        "| Category | Filename | Photo ID | Run ID | Status | Candidates | Latency (ms) | Classes |",
        "|---|---|---|---|---|---:|---:|---|",
    ])
    for r in results["per_image"]:
        classes_str = ", ".join(r["detected_classes"]) if r["detected_classes"] else "-"
        lines.append(
            f"| {r['dataset_category']} | {r['filename']} | {r['photo_id'] or '-'} | "
            f"{r['run_id'] or '-'} | {r['execution_status']} | {r['candidate_count']} | "
            f"{r['inference_latency_ms']:.2f} | {classes_str} |"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    if EVAL_STORE_DIR.exists():
        shutil.rmtree(EVAL_STORE_DIR)
    EVAL_STORE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Keep Ultralytics settings inside isolated evaluation dir
    os.environ["YOLO_CONFIG_DIR"] = str(EVAL_STORE_DIR / ".ultralytics")

    import torch
    from src.yolo.detector import DetectorConfig, UltralyticsYOLOBackend
    from src.yolo.service import YoloDetectionService
    from src.yolo.store import YoloCaseStore

    pkg_versions: dict[str, str] = {}
    for pkg in ("ultralytics", "torch", "cv2", "PIL", "pytest"):
        mod = __import__(pkg)
        pkg_versions[pkg] = str(getattr(mod, "__version__", "unknown"))

    validation_records = validate_dataset(DATASET_DIR)

    default_cfg = DetectorConfig()
    eval_cfg = DetectorConfig(
        model_name=str(WEIGHTS_PATH),
        confidence_threshold=default_cfg.confidence_threshold,
        iou_threshold=default_cfg.iou_threshold,
        image_size=default_cfg.image_size,
        max_candidates=default_cfg.max_candidates,
        device=default_cfg.device,
    )

    store = YoloCaseStore(base_dir=EVAL_STORE_DIR)
    backend = UltralyticsYOLOBackend(model_name=str(WEIGHTS_PATH), device=eval_cfg.device)

    init_t0 = time.perf_counter()
    backend.load()
    model_init_ms = round((time.perf_counter() - init_t0) * 1000.0, 2)

    service = YoloDetectionService(store=store, detector=backend, default_config=eval_cfg)

    per_image_results: list[dict[str, Any]] = []
    detection_csv_rows: list[dict[str, Any]] = []
    image_csv_rows: list[dict[str, Any]] = []

    for val in validation_records:
        category = val["dataset_category"]
        case_id = f"y9_{category.lower()}"
        src_path = Path(val["source_path"])
        photo_id: str | None = None
        run_id: str | None = None
        exec_status = "failed"
        latency_ms = 0.0
        candidates_out: list[dict[str, Any]] = []
        truncated = False
        truncation_warning: str | None = None
        preview_path: str | None = None
        registered_integrity_ok = False
        source_integrity_ok = False
        error_details: str | None = None

        if not val["valid"]:
            error_details = f"Validation failed: header={val['header_error']} decode={val['decode_error']}"
        else:
            try:
                photo = service.register_photo(
                    case_id=case_id,
                    source_path=src_path,
                    ingested_by="y9_eval",
                    room=category.lower(),
                )
                photo_id = photo.photo_id

                t0 = time.perf_counter()
                run_res = service.run_detection(
                    case_id=case_id,
                    photo_id=photo.photo_id,
                    config=eval_cfg,
                    generate_preview=True,
                )
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

                run_id = run_res.run.run_id
                exec_status = run_res.run.status
                truncated = run_res.run.truncated
                truncation_warning = run_res.run.truncation_warning
                preview_path = run_res.preview.preview_path if run_res.preview else None

                for cand in run_res.candidates:
                    candidates_out.append(
                        {
                            "det_ref": cand.ref,
                            "class_id": cand.class_id,
                            "class_name": cand.class_name,
                            "confidence": round(cand.confidence, 6),
                            "bbox_xyxy": [round(v, 2) for v in cand.bbox_xyxy],
                            "normalized_bbox_xyxy": (
                                [round(v, 6) for v in cand.normalized_bbox_xyxy]
                                if cand.normalized_bbox_xyxy is not None
                                else None
                            ),
                            "disposition": cand.disposition,
                        }
                    )
                    detection_csv_rows.append(
                        {
                            "image_filename": val["filename"],
                            "dataset_category": category,
                            "detection_ref": cand.ref,
                            "predicted_class": cand.class_name,
                            "confidence": round(cand.confidence, 6),
                            "bbox_xyxy": json.dumps([round(v, 2) for v in cand.bbox_xyxy]),
                            "review_status": "pending",
                            "corrected_class": "",
                            "reviewer_notes": "",
                        }
                    )

                registered_integrity_ok = store.verify_photo_integrity(case_id, photo.photo_id)
                source_integrity_ok = _sha256_file(src_path) == val["sha256"]
            except Exception as exc:
                error_details = f"{type(exc).__name__}: {exc}"
                if photo_id is not None:
                    registered_integrity_ok = store.verify_photo_integrity(case_id, photo_id)
                source_integrity_ok = _sha256_file(src_path) == val["sha256"]

        detected_classes = [c["class_name"] for c in candidates_out]
        per_image_results.append(
            {
                "dataset_category": category,
                "filename": val["filename"],
                "photo_id": photo_id,
                "run_id": run_id,
                "encoded_dimensions": [val["encoded_width"], val["encoded_height"]],
                "display_dimensions": [val["display_width"], val["display_height"]],
                "exif_orientation": val["exif_orientation"],
                "execution_status": exec_status,
                "inference_latency_ms": latency_ms,
                "candidate_count": len(candidates_out),
                "truncated": truncated,
                "truncation_warning": truncation_warning,
                "detected_classes": detected_classes,
                "class_ids": [c["class_id"] for c in candidates_out],
                "confidences": [c["confidence"] for c in candidates_out],
                "candidates": candidates_out,
                "preview_path": preview_path,
                "registered_integrity_ok": registered_integrity_ok,
                "source_integrity_ok": source_integrity_ok,
                "error_details": error_details,
            }
        )

        image_csv_rows.append(
            {
                "image_filename": val["filename"],
                "dataset_category": category,
                "photo_id": photo_id or "",
                "run_id": run_id or "",
                "execution_status": exec_status,
                "candidate_count": len(candidates_out),
                "detected_classes": "; ".join(detected_classes),
                "preview_path": preview_path or "",
                "missed_objects": "",
                "unsupported_classes": "",
                "scene_characteristics": "",
                "reviewer_notes": "",
            }
        )

    labelled_results = [r for r in per_image_results if r["dataset_category"] == "Labelled"]
    unlabelled_results = [r for r in per_image_results if r["dataset_category"] == "Unlabelled"]

    results_payload: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "git": _git_info(),
            "python_version": sys.version.split()[0],
            "python_executable": sys.executable,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "packages": pkg_versions,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_device_count": int(torch.cuda.device_count()),
        },
        "inference_config": {
            "model_name": eval_cfg.model_name,
            "weights_path": str(WEIGHTS_PATH),
            "weights_sha256": _sha256_file(WEIGHTS_PATH),
            "device_requested": eval_cfg.device,
            "device_resolved": backend._device_resolved,
            "confidence_threshold": eval_cfg.confidence_threshold,
            "iou_threshold": eval_cfg.iou_threshold,
            "image_size": eval_cfg.image_size,
            "max_candidates": eval_cfg.max_candidates,
            "production_default_model_name": default_cfg.model_name,
        },
        "model_init_ms": model_init_ms,
        "dataset_validation": validation_records,
        "per_image": per_image_results,
        "aggregates": {
            "Labelled": summarize_group(labelled_results),
            "Unlabelled": summarize_group(unlabelled_results),
            "Complete": summarize_group(per_image_results),
        },
    }

    json_path = OUTPUT_DIR / "y9_evaluation_results.json"
    md_path = OUTPUT_DIR / "y9_evaluation_report.md"
    det_csv_path = OUTPUT_DIR / "y9_detection_review.csv"
    img_csv_path = OUTPUT_DIR / "y9_image_review.csv"

    json_path.write_text(json.dumps(results_payload, indent=2), encoding="utf-8")
    write_markdown_report(results_payload, md_path)

    with det_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image_filename",
                "dataset_category",
                "detection_ref",
                "predicted_class",
                "confidence",
                "bbox_xyxy",
                "review_status",
                "corrected_class",
                "reviewer_notes",
            ],
        )
        writer.writeheader()
        writer.writerows(detection_csv_rows)

    with img_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image_filename",
                "dataset_category",
                "photo_id",
                "run_id",
                "execution_status",
                "candidate_count",
                "detected_classes",
                "preview_path",
                "missed_objects",
                "unsupported_classes",
                "scene_characteristics",
                "reviewer_notes",
            ],
        )
        writer.writeheader()
        writer.writerows(image_csv_rows)

    print(f"Wrote JSON: {json_path}")
    print(f"Wrote Markdown: {md_path}")
    print(f"Wrote Detection CSV: {det_csv_path} ({len(detection_csv_rows)} rows)")
    print(f"Wrote Image CSV: {img_csv_path} ({len(image_csv_rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
