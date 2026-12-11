"""Deterministic SAM 3 ground-truth evaluation engine for Module 2 (Stage V5).

Pure Python stdlib + NumPy (zero torch/transformers/network dependencies).
Enforces SHA-256 photo identity, human-verification disclosure, 1-to-1 greedy
matching, and strict separation of insufficient-support classes from macro averages.
"""

from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from src.yolo.exceptions import IntegrityError
from src.yolo.postprocess import (
    compute_box_iou,
    compute_box_overlap_fraction,
    compute_mask_iou,
)


def _validate_positive_box(box: tuple[float, float, float, float], label: str) -> tuple[float, float, float, float]:
    if len(box) != 4 or not all(math.isfinite(float(c)) for c in box):
        raise ValueError(f"{label} bbox_xyxy must have 4 finite coordinates, got {box}")
    coords = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
    if coords[2] <= coords[0] or coords[3] <= coords[1]:
        raise ValueError(f"{label} bbox_xyxy must have positive area, got {coords}")
    return coords


@dataclass(frozen=True)
class IgnoreRegion:
    region_id: str
    bbox_xyxy: tuple[float, float, float, float]
    reason: str

    def __post_init__(self) -> None:
        if not isinstance(self.region_id, str) or not self.region_id.strip():
            raise ValueError("IgnoreRegion.region_id must be a non-empty string")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("IgnoreRegion.reason must be a non-empty string")
        object.__setattr__(self, "bbox_xyxy", _validate_positive_box(self.bbox_xyxy, f"IgnoreRegion({self.region_id})"))


@dataclass(frozen=True)
class GroundTruthObject:
    object_id: str
    canonical_label: str
    bbox_xyxy: tuple[float, float, float, float]
    visibility: Literal["clear", "partial", "occluded"] = "clear"
    ambiguous: bool = False
    mask: np.ndarray | None = None
    mask_ref: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.object_id, str) or not self.object_id.strip():
            raise ValueError("GroundTruthObject.object_id must be a non-empty string")
        if not isinstance(self.canonical_label, str) or not self.canonical_label.strip():
            raise ValueError("GroundTruthObject.canonical_label must be a non-empty string")
        if self.visibility not in ("clear", "partial", "occluded"):
            raise ValueError(f"Invalid visibility '{self.visibility}'")
        object.__setattr__(self, "bbox_xyxy", _validate_positive_box(self.bbox_xyxy, f"GT({self.object_id})"))


@dataclass(frozen=True)
class PhotoGroundTruth:
    photo_id: str
    sha256: str
    width: int
    height: int
    objects: list[GroundTruthObject] = field(default_factory=list)
    ignore_regions: list[IgnoreRegion] = field(default_factory=list)
    annotator_id: str | None = None
    verified_by_human: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.photo_id, str) or not self.photo_id.strip():
            raise ValueError("PhotoGroundTruth.photo_id must be a non-empty string")
        if not isinstance(self.sha256, str) or len(self.sha256) != 64 or not all(
            c in "0123456789abcdefABCDEF" for c in self.sha256
        ):
            raise ValueError(f"PhotoGroundTruth.sha256 must be a 64-char hex string, got '{self.sha256}'")
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"PhotoGroundTruth dimensions must be positive, got {self.width}x{self.height}")
        for obj in self.objects:
            x1, y1, x2, y2 = obj.bbox_xyxy
            if x1 < 0.0 or y1 < 0.0 or x2 > float(self.width) or y2 > float(self.height):
                raise ValueError(
                    f"GT object '{obj.object_id}' bbox {obj.bbox_xyxy} exceeds image bounds {self.width}x{self.height}"
                )


@dataclass(frozen=True)
class EvalPrediction:
    pred_id: str
    photo_id: str
    canonical_label: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    mask: np.ndarray | None = None
    photo_sha256: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.pred_id, str) or not self.pred_id.strip():
            raise ValueError("EvalPrediction.pred_id must be a non-empty string")
        if not isinstance(self.photo_id, str) or not self.photo_id.strip():
            raise ValueError("EvalPrediction.photo_id must be a non-empty string")
        if not isinstance(self.canonical_label, str) or not self.canonical_label.strip():
            raise ValueError("EvalPrediction.canonical_label must be a non-empty string")
        if not math.isfinite(self.confidence) or not (0.0 <= self.confidence <= 1.0):
            raise ValueError(f"EvalPrediction.confidence must be in [0.0, 1.0], got {self.confidence}")
        object.__setattr__(self, "bbox_xyxy", _validate_positive_box(self.bbox_xyxy, f"Pred({self.pred_id})"))


@dataclass(frozen=True)
class PhotoMatchResult:
    photo_id: str
    tp: int
    fp: int
    fn: int
    duplicate_count: int
    ignored_predictions: int
    evaluated_predictions: int
    ambiguous_matches: int
    ambiguous_unmatched: int
    matched_box_ious: list[float]
    matched_mask_ious: list[float]
    per_class_counts: dict[str, dict[str, int]]


def _safe_div(num: float, den: float) -> float | None:
    if den <= 0.0:
        return None
    return num / den


def _prf(tp: int, fp: int, fn: int) -> tuple[float | None, float | None, float | None]:
    prec = _safe_div(float(tp), float(tp + fp))
    rec = _safe_div(float(tp), float(tp + fn))
    if prec is None or rec is None or (prec + rec) == 0.0:
        f1 = 0.0 if (prec is not None and rec is not None) else None
    else:
        f1 = (2.0 * prec * rec) / (prec + rec)
    return prec, rec, f1


def match_photo_predictions(
    gt: PhotoGroundTruth,
    predictions: list[EvalPrediction],
    *,
    iou_threshold: float = 0.50,
    ignore_overlap_threshold: float = 0.50,
) -> PhotoMatchResult:
    """Deterministic 1-to-1 greedy matching for a single photograph."""
    if not (0.0 < iou_threshold <= 1.0):
        raise ValueError(f"iou_threshold must be in (0.0, 1.0], got {iou_threshold}")

    evaluated: list[EvalPrediction] = []
    ignored_count = 0

    for pred in predictions:
        if pred.photo_sha256 is not None and pred.photo_sha256.lower() != gt.sha256.lower():
            raise IntegrityError(
                f"SHA-256 mismatch on photo '{gt.photo_id}' for prediction '{pred.pred_id}': "
                f"expected {gt.sha256}, got {pred.photo_sha256}"
            )
        in_ignore = any(
            compute_box_overlap_fraction(pred.bbox_xyxy, reg.bbox_xyxy) >= ignore_overlap_threshold
            for reg in gt.ignore_regions
        )
        if in_ignore:
            ignored_count += 1
        else:
            evaluated.append(pred)

    evaluated.sort(key=lambda p: (-p.confidence, p.pred_id))

    matched_gt_ids: set[str] = set()
    tp = 0
    fp = 0
    duplicate_count = 0
    ambiguous_matches = 0
    matched_box_ious: list[float] = []
    matched_mask_ious: list[float] = []
    per_class: dict[str, dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "duplicates": 0})

    for pred in evaluated:
        best_gt: GroundTruthObject | None = None
        best_iou = -1.0

        for gt_obj in gt.objects:
            if gt_obj.object_id in matched_gt_ids:
                continue
            if gt_obj.canonical_label != pred.canonical_label:
                continue
            iou = compute_box_iou(pred.bbox_xyxy, gt_obj.bbox_xyxy)
            if iou >= iou_threshold:
                if iou > best_iou or (iou == best_iou and best_gt is not None and gt_obj.object_id < best_gt.object_id):
                    best_iou = iou
                    best_gt = gt_obj

        if best_gt is not None:
            matched_gt_ids.add(best_gt.object_id)
            tp += 1
            per_class[pred.canonical_label]["tp"] += 1
            matched_box_ious.append(best_iou)
            if best_gt.ambiguous:
                ambiguous_matches += 1
            if pred.mask is not None and best_gt.mask is not None:
                matched_mask_ious.append(compute_mask_iou(pred.mask, best_gt.mask))
        else:
            fp += 1
            per_class[pred.canonical_label]["fp"] += 1
            # Check if this FP overlaps an already-matched GT object of the same class
            is_dup = any(
                gt_obj.object_id in matched_gt_ids
                and gt_obj.canonical_label == pred.canonical_label
                and compute_box_iou(pred.bbox_xyxy, gt_obj.bbox_xyxy) >= iou_threshold
                for gt_obj in gt.objects
            )
            if is_dup:
                duplicate_count += 1
                per_class[pred.canonical_label]["duplicates"] += 1

    fn = 0
    ambiguous_unmatched = 0
    for gt_obj in gt.objects:
        if gt_obj.object_id not in matched_gt_ids:
            if gt_obj.ambiguous:
                ambiguous_unmatched += 1
            else:
                fn += 1
                per_class[gt_obj.canonical_label]["fn"] += 1

    return PhotoMatchResult(
        photo_id=gt.photo_id,
        tp=tp,
        fp=fp,
        fn=fn,
        duplicate_count=duplicate_count,
        ignored_predictions=ignored_count,
        evaluated_predictions=len(evaluated),
        ambiguous_matches=ambiguous_matches,
        ambiguous_unmatched=ambiguous_unmatched,
        matched_box_ious=matched_box_ious,
        matched_mask_ious=matched_mask_ious,
        per_class_counts={k: dict(v) for k, v in sorted(per_class.items())},
    )


def evaluate_predictions(
    ground_truths: list[PhotoGroundTruth],
    predictions: list[EvalPrediction],
    *,
    iou_threshold: float = 0.50,
    min_class_support: int = 3,
    inference_latency_ms: float | None = None,
    peak_gpu_memory_mb: float | None = None,
) -> dict[str, Any]:
    """Compute micro, macro (support-gated), per-class, and workload metrics."""
    preds_by_photo: dict[str, list[EvalPrediction]] = defaultdict(list)
    for pred in predictions:
        preds_by_photo[pred.photo_id].append(pred)

    gt_ids = {gt.photo_id for gt in ground_truths}
    unknown_photo_ids = sorted(pid for pid in preds_by_photo if pid not in gt_ids)
    if unknown_photo_ids:
        raise ValueError(f"Predictions reference unknown photo_ids not in ground truth: {unknown_photo_ids}")

    total_tp = total_fp = total_fn = 0
    total_dups = total_ignored = total_eval_preds = 0
    total_ambig_matches = total_ambig_unmatched = 0
    all_box_ious: list[float] = []
    all_mask_ious: list[float] = []
    class_totals: dict[str, dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "duplicates": 0})

    for gt in ground_truths:
        res = match_photo_predictions(gt, preds_by_photo.get(gt.photo_id, []), iou_threshold=iou_threshold)
        total_tp += res.tp
        total_fp += res.fp
        total_fn += res.fn
        total_dups += res.duplicate_count
        total_ignored += res.ignored_predictions
        total_eval_preds += res.evaluated_predictions
        total_ambig_matches += res.ambiguous_matches
        total_ambig_unmatched += res.ambiguous_unmatched
        all_box_ious.extend(res.matched_box_ious)
        all_mask_ious.extend(res.matched_mask_ious)
        for cls_name, counts in res.per_class_counts.items():
            class_totals[cls_name]["tp"] += counts["tp"]
            class_totals[cls_name]["fp"] += counts["fp"]
            class_totals[cls_name]["fn"] += counts["fn"]
            class_totals[cls_name]["duplicates"] += counts["duplicates"]

    micro_p, micro_r, micro_f1 = _prf(total_tp, total_fp, total_fn)

    per_class_metrics: dict[str, dict[str, Any]] = {}
    macro_ps: list[float] = []
    macro_rs: list[float] = []
    macro_f1s: list[float] = []

    for cls_name in sorted(class_totals.keys()):
        c = class_totals[cls_name]
        support = c["tp"] + c["fn"]
        p, r, f1 = _prf(c["tp"], c["fp"], c["fn"])
        status = "evaluated" if support >= min_class_support else "insufficiently_evaluated"
        if status == "evaluated" and p is not None and r is not None and f1 is not None:
            macro_ps.append(p)
            macro_rs.append(r)
            macro_f1s.append(f1)
        per_class_metrics[cls_name] = {
            "tp": c["tp"],
            "fp": c["fp"],
            "fn": c["fn"],
            "support": support,
            "duplicates": c["duplicates"],
            "precision": round(p, 4) if p is not None else None,
            "recall": round(r, 4) if r is not None else None,
            "f1": round(f1, 4) if f1 is not None else None,
            "status": status,
        }

    num_photos = len(ground_truths)
    unverified_ids = [gt.photo_id for gt in ground_truths if not gt.verified_by_human]
    verified_ratio = _safe_div(float(num_photos - len(unverified_ids)), float(num_photos))

    return {
        "iou_threshold": iou_threshold,
        "min_class_support": min_class_support,
        "photo_count": num_photos,
        "human_verified_ratio": round(verified_ratio, 4) if verified_ratio is not None else None,
        "unverified_photo_ids": unverified_ids,
        "micro": {
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
            "precision": round(micro_p, 4) if micro_p is not None else None,
            "recall": round(micro_r, 4) if micro_r is not None else None,
            "f1": round(micro_f1, 4) if micro_f1 is not None else None,
            "mean_matched_box_iou": round(statistics.mean(all_box_ious), 4) if all_box_ious else None,
            "mean_matched_mask_iou": round(statistics.mean(all_mask_ious), 4) if all_mask_ious else None,
        },
        "macro": {
            "evaluated_class_count": len(macro_f1s),
            "precision": round(statistics.mean(macro_ps), 4) if macro_ps else None,
            "recall": round(statistics.mean(macro_rs), 4) if macro_rs else None,
            "f1": round(statistics.mean(macro_f1s), 4) if macro_f1s else None,
        },
        "workload": {
            "total_predictions_received": len(predictions),
            "evaluated_predictions": total_eval_preds,
            "ignored_predictions": total_ignored,
            "candidates_per_photo": round(total_eval_preds / float(num_photos), 4) if num_photos else None,
            "fp_per_photo": round(total_fp / float(num_photos), 4) if num_photos else None,
            "duplicate_count": total_dups,
            "duplicate_rate": round(total_dups / float(max(1, total_eval_preds)), 4),
            "ambiguous_matches": total_ambig_matches,
            "ambiguous_unmatched": total_ambig_unmatched,
        },
        "runtime": {
            "inference_latency_ms": inference_latency_ms,
            "peak_gpu_memory_mb": peak_gpu_memory_mb,
        },
        "per_class": per_class_metrics,
    }


def compare_configurations(
    ground_truths: list[PhotoGroundTruth],
    configs: dict[str, list[EvalPrediction]],
    *,
    iou_threshold: float = 0.50,
    min_class_support: int = 3,
    metadata: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate and compare multiple configurations (e.g., Config A/B/C) on the same GT set."""
    results: dict[str, Any] = {}
    meta = metadata or {}
    for cfg_name, preds in configs.items():
        cfg_meta = meta.get(cfg_name, {})
        results[cfg_name] = evaluate_predictions(
            ground_truths,
            preds,
            iou_threshold=iou_threshold,
            min_class_support=min_class_support,
            inference_latency_ms=cfg_meta.get("inference_latency_ms"),
            peak_gpu_memory_mb=cfg_meta.get("peak_gpu_memory_mb"),
        )
    return {
        "iou_threshold": iou_threshold,
        "min_class_support": min_class_support,
        "photo_count": len(ground_truths),
        "configurations": results,
    }


def _fmt_num(val: float | None) -> str:
    return "N/A" if val is None else f"{val:.4f}"


def format_evaluation_markdown(comparison: dict[str, Any]) -> str:
    """Render a structured Markdown evaluation comparison report."""
    lines = [
        "# SAM 3 Stage V5 Ground-Truth Evaluation Report",
        "",
        f"- IoU threshold: `{comparison['iou_threshold']}`",
        f"- Min class support for macro averages: `{comparison['min_class_support']}`",
        f"- Photos evaluated: `{comparison['photo_count']}`",
        "",
        "## Configuration Comparison",
        "",
        "| Config | Verified Ratio | Precision | Recall | F1 | Macro F1 | Cand/Photo | FP/Photo | Dup Rate | Box IoU | Mask IoU |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    warnings: list[str] = []
    for cfg_name, m in comparison["configurations"].items():
        micro = m["micro"]
        macro = m["macro"]
        wl = m["workload"]
        lines.append(
            f"| {cfg_name} | {_fmt_num(m['human_verified_ratio'])} | "
            f"{_fmt_num(micro['precision'])} | {_fmt_num(micro['recall'])} | {_fmt_num(micro['f1'])} | "
            f"{_fmt_num(macro['f1'])} | {_fmt_num(wl['candidates_per_photo'])} | "
            f"{_fmt_num(wl['fp_per_photo'])} | {_fmt_num(wl['duplicate_rate'])} | "
            f"{_fmt_num(micro['mean_matched_box_iou'])} | {_fmt_num(micro['mean_matched_mask_iou'])} |"
        )
        if m["unverified_photo_ids"]:
            warnings.append(
                f"- **{cfg_name}**: {len(m['unverified_photo_ids'])} photo(s) have `verified_by_human=False`."
            )
        if wl["ambiguous_unmatched"] > 0 or wl["ambiguous_matches"] > 0:
            warnings.append(
                f"- **{cfg_name}**: ambiguous GT objects — matched={wl['ambiguous_matches']}, "
                f"unmatched (excluded from hard FN)={wl['ambiguous_unmatched']}."
            )

    if warnings:
        lines.extend(["", "## Disclosures & Verification Warnings", *warnings])
    return "\n".join(lines) + "\n"


def build_gt_template_from_manifest(
    manifest_path: Path,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Build the blank SHA-256-verified 20-photo eval GT annotation template (zero fabricated GT)."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    eval_entries = [p for p in manifest.get("photos", []) if p.get("split") == "eval"]

    template: dict[str, Any] = {
        "template_version": "1.0.0",
        "split": "eval",
        "photo_count": len(eval_entries),
        "instructions": (
            "Human annotators: populate `objects` and optional `ignore_regions` for each eval photo, "
            "set `annotator_id`, and set `verified_by_human: true` before Stage V5-B scoring."
        ),
        "photos": [
            {
                "photo_id": e["photo_id"],
                "filename": e["filename"],
                "source_folder": e["source_folder"],
                "relative_path": e["relative_path"],
                "sha256": e["sha256"],
                "width": e["width"],
                "height": e["height"],
                "annotator_id": None,
                "verified_by_human": False,
                "objects": [],
                "ignore_regions": [],
            }
            for e in eval_entries
        ],
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(template, indent=2), encoding="utf-8")
    return template


def load_ground_truth(path: Path) -> list[PhotoGroundTruth]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    photos: list[PhotoGroundTruth] = []
    for p in raw.get("photos", []):
        objs = [
            GroundTruthObject(
                object_id=str(o["object_id"]),
                canonical_label=str(o["canonical_label"]),
                bbox_xyxy=tuple(float(v) for v in o["bbox_xyxy"]),  # type: ignore[arg-type]
                visibility=o.get("visibility", "clear"),
                ambiguous=bool(o.get("ambiguous", False)),
                mask_ref=o.get("mask_ref"),
            )
            for o in p.get("objects", [])
        ]
        ignores = [
            IgnoreRegion(
                region_id=str(r["region_id"]),
                bbox_xyxy=tuple(float(v) for v in r["bbox_xyxy"]),  # type: ignore[arg-type]
                reason=str(r["reason"]),
            )
            for r in p.get("ignore_regions", [])
        ]
        photos.append(
            PhotoGroundTruth(
                photo_id=str(p["photo_id"]),
                sha256=str(p["sha256"]),
                width=int(p["width"]),
                height=int(p["height"]),
                objects=objs,
                ignore_regions=ignores,
                annotator_id=p.get("annotator_id"),
                verified_by_human=bool(p.get("verified_by_human", False)),
            )
        )
    return photos


def load_predictions(path: Path) -> tuple[list[EvalPrediction], dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else raw.get("predictions", [])
    meta = {} if isinstance(raw, list) else {
        k: raw[k] for k in ("inference_latency_ms", "peak_gpu_memory_mb") if k in raw
    }
    preds = [
        EvalPrediction(
            pred_id=str(item["pred_id"]),
            photo_id=str(item["photo_id"]),
            canonical_label=str(item["canonical_label"]),
            confidence=float(item["confidence"]),
            bbox_xyxy=tuple(float(v) for v in item["bbox_xyxy"]),  # type: ignore[arg-type]
            photo_sha256=item.get("photo_sha256"),
        )
        for item in items
    ]
    return preds, meta
