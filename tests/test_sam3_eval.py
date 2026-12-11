"""Offline unit tests for Stage V5 deterministic SAM 3 ground-truth evaluation."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.yolo import (
    EvalPrediction,
    GroundTruthObject,
    IgnoreRegion,
    IntegrityError,
    PhotoGroundTruth,
    RawSAM3Prediction,
    compare_configurations,
    evaluate_predictions,
    format_evaluation_markdown,
    load_vocabulary,
    match_photo_predictions,
    postprocess_predictions,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "src" / "yolo" / "vocab" / "dataset_split_manifest_v1.json"
TEMPLATE_PATH = REPO_ROOT / "src" / "yolo" / "vocab" / "gt_template_eval_20_v1.json"


def _rect_mask(h: int, w: int, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    m = np.zeros((h, w), dtype=bool)
    m[y1:y2, x1:x2] = True
    return m


def test_gt_template_eval_20_v1_matches_manifest_and_is_blank() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    template = json.loads(TEMPLATE_PATH.read_text(encoding="utf-8"))

    assert template["template_version"] == "1.0.0"
    assert template["split"] == "eval"
    assert template["photo_count"] == 20

    eval_manifest_shas = {
        p["photo_id"]: p["sha256"] for p in manifest["photos"] if p["split"] == "eval"
    }
    dev_ids = {p["photo_id"] for p in manifest["photos"] if p["split"] == "dev"}
    assert len(eval_manifest_shas) == 20

    tpl_photos = template["photos"]
    assert len(tpl_photos) == 20
    for p in tpl_photos:
        assert p["photo_id"] in eval_manifest_shas
        assert p["photo_id"] not in dev_ids
        assert p["sha256"] == eval_manifest_shas[p["photo_id"]]
        assert p["objects"] == []
        assert p["ignore_regions"] == []
        assert p["verified_by_human"] is False


def test_1to1_matching_duplicates_and_stricter_iou() -> None:
    sha = "a" * 64
    gt = PhotoGroundTruth(
        photo_id="IMG_001",
        sha256=sha,
        width=200,
        height=200,
        verified_by_human=True,
        objects=[
            GroundTruthObject("gt1", "knife", (10, 10, 50, 50)),
            GroundTruthObject("gt2", "handgun", (100, 100, 150, 150)),
        ],
    )
    preds = [
        # Matches gt1 with IoU = 0.64 (< 0.75, >= 0.50)
        EvalPrediction("p1", "IMG_001", "knife", 0.90, (10, 10, 42, 42), photo_sha256=sha),
        # Duplicate overlapping gt1 (IoU = 0.64) -> counts as FP + duplicate, never second TP
        EvalPrediction("p2", "IMG_001", "knife", 0.80, (14, 14, 46, 46), photo_sha256=sha),
        # Unmatched FP of another class
        EvalPrediction("p3", "IMG_001", "chair", 0.70, (160, 160, 190, 190), photo_sha256=sha),
    ]

    res_50 = match_photo_predictions(gt, preds, iou_threshold=0.50)
    assert (res_50.tp, res_50.fp, res_50.fn) == (1, 2, 1)
    assert res_50.duplicate_count == 1

    res_75 = match_photo_predictions(gt, preds, iou_threshold=0.75)
    assert (res_75.tp, res_75.fp, res_75.fn) == (0, 3, 2)
    assert res_75.duplicate_count == 0


def test_mask_iou_present_vs_absent() -> None:
    sha = "b" * 64
    gt_with_mask = PhotoGroundTruth(
        photo_id="P1",
        sha256=sha,
        width=100,
        height=100,
        verified_by_human=True,
        objects=[GroundTruthObject("g1", "bloodstain", (10, 10, 30, 30), mask=_rect_mask(100, 100, 10, 10, 30, 30))],
    )
    pred_with_mask = [EvalPrediction("p1", "P1", "bloodstain", 0.8, (10, 10, 30, 30), mask=_rect_mask(100, 100, 10, 10, 25, 30))]
    pred_no_mask = [EvalPrediction("p1", "P1", "bloodstain", 0.8, (10, 10, 30, 30))]

    ev_with = evaluate_predictions([gt_with_mask], pred_with_mask)
    assert ev_with["micro"]["mean_matched_mask_iou"] == pytest.approx(0.75, abs=1e-4)

    ev_without = evaluate_predictions([gt_with_mask], pred_no_mask)
    assert ev_without["micro"]["mean_matched_mask_iou"] is None


def test_ignore_region_and_ambiguous_gt_handling() -> None:
    sha = "c" * 64
    gt = PhotoGroundTruth(
        photo_id="P1",
        sha256=sha,
        width=200,
        height=200,
        verified_by_human=True,
        objects=[
            GroundTruthObject("g1", "knife", (20, 20, 60, 60), ambiguous=False),
            GroundTruthObject("g_amb", "bloodstain", (100, 100, 130, 130), ambiguous=True),
        ],
        ignore_regions=[IgnoreRegion("hud", (0, 0, 200, 20), "Screenshot UI bar")],
    )
    preds = [
        EvalPrediction("p1", "P1", "knife", 0.85, (20, 20, 60, 60)),
        EvalPrediction("p_hud", "P1", "person", 0.90, (5, 0, 40, 18)),  # inside ignore region
    ]
    ev = evaluate_predictions([gt], preds, min_class_support=1)
    assert ev["micro"]["tp"] == 1
    assert ev["micro"]["fp"] == 0
    assert ev["micro"]["fn"] == 0  # ambiguous unmatched GT is NOT penalized as hard FN
    assert ev["workload"]["ignored_predictions"] == 1
    assert ev["workload"]["ambiguous_unmatched"] == 1


def test_micro_macro_and_insufficient_support_gating() -> None:
    sha = "d" * 64
    gt = PhotoGroundTruth(
        photo_id="P1",
        sha256=sha,
        width=300,
        height=300,
        verified_by_human=False,
        objects=[
            GroundTruthObject("k1", "knife", (10, 10, 40, 40)),
            GroundTruthObject("k2", "knife", (50, 10, 80, 40)),
            GroundTruthObject("k3", "knife", (90, 10, 120, 40)),
            GroundTruthObject("h1", "handgun", (10, 100, 40, 130)),  # support=1 < 3
        ],
    )
    preds = [
        EvalPrediction("pk1", "P1", "knife", 0.9, (10, 10, 40, 40)),
        EvalPrediction("pk2", "P1", "knife", 0.9, (50, 10, 80, 40)),
        EvalPrediction("pk3", "P1", "knife", 0.9, (90, 10, 120, 40)),
    ]
    ev = evaluate_predictions([gt], preds, min_class_support=3)
    assert ev["human_verified_ratio"] == 0.0
    assert ev["per_class"]["knife"]["status"] == "evaluated"
    assert ev["per_class"]["knife"]["f1"] == 1.0
    assert ev["per_class"]["handgun"]["status"] == "insufficiently_evaluated"
    assert ev["macro"]["evaluated_class_count"] == 1
    assert ev["macro"]["f1"] == 1.0  # handgun excluded from macro average
    assert ev["micro"]["recall"] == 0.75


def test_sha256_mismatch_raises_integrity_error() -> None:
    gt = PhotoGroundTruth("P1", "a" * 64, 100, 100, objects=[])
    bad_pred = EvalPrediction("p1", "P1", "knife", 0.8, (10, 10, 40, 40), photo_sha256="b" * 64)
    with pytest.raises(IntegrityError, match="SHA-256 mismatch"):
        match_photo_predictions(gt, [bad_pred])


def test_compare_configurations_baseline_vs_postprocessed_and_markdown() -> None:
    vocab = load_vocabulary()
    sha = "e" * 64
    gt = PhotoGroundTruth(
        photo_id="P1",
        sha256=sha,
        width=200,
        height=200,
        verified_by_human=True,
        objects=[
            GroundTruthObject("g1", "knife", (10, 10, 50, 50)),
            GroundTruthObject("g2", "handgun", (100, 100, 150, 150)),
        ],
    )
    raws = [
        RawSAM3Prediction("r1", "P1", "knife", 0.88, (10, 10, 50, 50), 200, 200),
        RawSAM3Prediction("r2", "P1", "kitchen knife", 0.65, (11, 11, 49, 49), 200, 200),
        RawSAM3Prediction("r3", "P1", "handgun", 0.84, (100, 100, 150, 150), 200, 200),
        RawSAM3Prediction("r4", "P1", "pistol", 0.60, (102, 102, 148, 148), 200, 200),
    ]
    cfg_a_preds = [
        EvalPrediction(r.raw_id, r.photo_id, vocab.resolve_canonical_label(r.source_prompt)[0], r.confidence, r.bbox_xyxy, photo_sha256=sha)
        for r in raws
    ]
    pp = postprocess_predictions(raws, vocab)
    cfg_c_preds = [
        EvalPrediction(p.raw_id, p.photo_id, p.canonical_label, p.confidence, p.bbox_xyxy, photo_sha256=sha)
        for p in pp.retained
    ]

    cmp_res = compare_configurations([gt], {"baseline": cfg_a_preds, "final_postprocessed": cfg_c_preds})
    assert cmp_res["configurations"]["baseline"]["workload"]["duplicate_count"] == 2
    assert cmp_res["configurations"]["baseline"]["micro"]["precision"] == 0.5
    assert cmp_res["configurations"]["final_postprocessed"]["workload"]["duplicate_count"] == 0
    assert cmp_res["configurations"]["final_postprocessed"]["micro"]["f1"] == 1.0

    md = format_evaluation_markdown(cmp_res)
    assert "SAM 3 Stage V5 Ground-Truth Evaluation Report" in md
    assert "final_postprocessed" in md


def test_evaluate_sam3_cli_help() -> None:
    proc = subprocess.run(
        [sys.executable, "-B", "scripts/evaluate_sam3.py", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--ground-truth" in proc.stdout
    assert "--build-template" in proc.stdout
