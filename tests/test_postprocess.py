"""Offline unit tests for Stage V4 deterministic SAM 3 post-processing (V4-01–V4-10)."""

from __future__ import annotations

import random

import numpy as np
import pytest

from src.yolo import (
    ExclusionRegion,
    PostProcessConfig,
    RawSAM3Prediction,
    compute_box_iou,
    compute_mask_iou,
    count_connected_components,
    load_vocabulary,
    postprocess_predictions,
)


def _rect_mask(h: int, w: int, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    m = np.zeros((h, w), dtype=bool)
    m[y1:y2, x1:x2] = True
    return m


def test_v4_01_structural_and_numerical_validation() -> None:
    vocab = load_vocabulary()
    w, h = 100, 100

    full_mask = np.ones((h, w), dtype=bool)
    empty_mask = np.zeros((h, w), dtype=bool)
    wrong_shape = np.ones((50, 50), dtype=bool)
    detached_mask = _rect_mask(h, w, 80, 80, 95, 95)

    raws = [
        RawSAM3Prediction("r1", "P1", "knife", float("nan"), (10, 10, 40, 40), w, h),
        RawSAM3Prediction("r2", "P1", "knife", float("inf"), (10, 10, 40, 40), w, h),
        RawSAM3Prediction("r3", "P1", "knife", 1.2, (10, 10, 40, 40), w, h),
        RawSAM3Prediction("r4", "P1", "knife", 0.8, (40, 10, 10, 40), w, h),
        RawSAM3Prediction("r5", "P1", "knife", 0.8, (120, 120, 150, 150), w, h),
        RawSAM3Prediction("r6", "P1", "knife", 0.8, (10, 10, 40, 40), w, h, mask=wrong_shape),
        RawSAM3Prediction("r7", "P1", "knife", 0.8, (10, 10, 40, 40), w, h, mask=empty_mask),
        RawSAM3Prediction("r8", "P1", "knife", 0.8, (0, 0, 100, 100), w, h, mask=full_mask),
        RawSAM3Prediction("r9", "P1", "knife", 0.8, (5, 5, 25, 25), w, h, mask=detached_mask),
        # Valid overlapping box that gets clipped to [0, W] x [0, H]
        RawSAM3Prediction("r10", "P1", "knife", 0.8, (-10, 10, 50, 50), w, h),
    ]

    res = postprocess_predictions(raws, vocab)
    assert res.raw_count == 10
    assert res.retained_count == 1
    assert res.suppressed_count == 9
    assert res.retained[0].raw_id == "r10"
    assert res.retained[0].bbox_xyxy == (0.0, 10.0, 50.0, 50.0)

    reasons = {p.raw_id: p.suppression_reason for p in res.suppressed}
    assert reasons["r1"] == "invalid_confidence"
    assert reasons["r2"] == "invalid_confidence"
    assert reasons["r3"] == "invalid_confidence"
    assert reasons["r4"] == "invalid_bbox"
    assert reasons["r5"] == "out_of_bounds_bbox"
    assert reasons["r6"] == "wrong_shape_mask"
    assert reasons["r7"] == "empty_mask"
    assert reasons["r8"] == "excessive_full_frame_mask"
    assert reasons["r9"] == "mask_bbox_mismatch"


def test_v4_02_03_class_thresholds_preserve_exact_confidence() -> None:
    vocab = load_vocabulary()
    cfg = PostProcessConfig(class_confidence_thresholds={"bloodstain": 0.40, "knife": 0.30})
    raws = [
        RawSAM3Prediction("r1", "P1", "bloodstain", 0.381234, (10, 10, 40, 40), 100, 100),
        RawSAM3Prediction("r2", "P1", "bloodstain", 0.412345, (50, 50, 80, 80), 100, 100),
        RawSAM3Prediction("r3", "P1", "knife", 0.314159, (10, 60, 40, 90), 100, 100),
    ]

    res = postprocess_predictions(raws, vocab, cfg)
    assert [p.raw_id for p in res.retained] == ["r2", "r3"]
    assert res.retained[0].confidence == 0.412345
    assert res.retained[0].display_label == "Suspected bloodstain"
    assert res.retained[1].confidence == 0.314159
    assert res.suppressed[0].raw_id == "r1"
    assert res.suppressed[0].suppression_reason == "below_confidence_threshold"
    assert res.suppressed[0].confidence == 0.381234


def test_v4_04_same_class_synonym_dedup_box_and_mask_iou() -> None:
    vocab = load_vocabulary()
    w, h = 100, 100

    # Box IoU dedup: "pistol" vs "handgun"
    # Mask IoU dedup: "reddish stain" vs "bloodstain" (boxes have low IoU < 0.50, masks overlap >= 0.50)
    m_blood_a = _rect_mask(h, w, 20, 20, 40, 40)
    m_blood_b = _rect_mask(h, w, 22, 20, 40, 40)  # mask IoU = 360/400 = 0.90 >= 0.50

    raws = [
        RawSAM3Prediction("g1", "P1", "handgun", 0.85, (10, 10, 50, 50), w, h),
        RawSAM3Prediction("g2", "P1", "pistol", 0.70, (12, 12, 48, 48), w, h),
        RawSAM3Prediction("b1", "P1", "bloodstain", 0.80, (10, 10, 50, 50), w, h, mask=m_blood_a),
        RawSAM3Prediction("b2", "P1", "reddish stain", 0.65, (20, 20, 80, 80), w, h, mask=m_blood_b),
    ]
    assert compute_box_iou((10, 10, 50, 50), (20, 20, 80, 80)) < 0.50
    assert compute_mask_iou(m_blood_a, m_blood_b) >= 0.50

    res = postprocess_predictions(raws, vocab)
    assert {p.raw_id for p in res.retained} == {"b1", "g1"}
    sup_by_id = {p.raw_id: p for p in res.suppressed}
    assert sup_by_id["g2"].suppression_reason == "duplicate_same_class"
    assert sup_by_id["g2"].suppressed_by_raw_id == "g1"
    assert sup_by_id["b2"].suppression_reason == "duplicate_same_class"
    assert sup_by_id["b2"].suppressed_by_raw_id == "b1"
    assert sup_by_id["b2"].display_label == "Suspected bloodstain"


def test_v4_05_different_class_overlap_preserved() -> None:
    vocab = load_vocabulary()
    raws = [
        RawSAM3Prediction("k1", "P1", "knife", 0.82, (20, 20, 60, 60), 100, 100),
        RawSAM3Prediction("t1", "P1", "table", 0.90, (15, 15, 65, 65), 100, 100),
        RawSAM3Prediction("h1", "P1", "handgun", 0.78, (30, 30, 70, 70), 100, 100),
        RawSAM3Prediction("p1", "P1", "person", 0.95, (25, 25, 75, 75), 100, 100),
    ]
    res = postprocess_predictions(raws, vocab)
    assert res.retained_count == 4
    assert res.suppressed_count == 0


def test_v4_06_small_mask_retained_and_connected_components_counted() -> None:
    vocab = load_vocabulary()
    w, h = 100, 100

    casing_mask = _rect_mask(h, w, 10, 10, 12, 12)  # 4 pixels
    # Two separate bloodstain components inside one mask (not auto-merged)
    two_stain_mask = _rect_mask(h, w, 30, 30, 35, 35) | _rect_mask(h, w, 45, 45, 50, 50)
    assert count_connected_components(two_stain_mask) == 2

    raws = [
        RawSAM3Prediction("c1", "P1", "bullet casing", 0.60, (9, 9, 13, 13), w, h, mask=casing_mask),
        RawSAM3Prediction("b1", "P1", "bloodstain", 0.75, (29, 29, 51, 51), w, h, mask=two_stain_mask),
    ]
    res = postprocess_predictions(raws, vocab)
    assert res.retained_count == 2
    by_id = {p.raw_id: p for p in res.retained}
    assert by_id["c1"].mask_area_pixels == 4
    assert by_id["c1"].connected_components == 1
    assert by_id["b1"].connected_components == 2


def test_v4_08_optional_exclusion_region_and_no_border_auto_suppression() -> None:
    vocab = load_vocabulary()
    w, h = 200, 200

    # Border detections must NOT be suppressed when exclusion_regions is empty
    border_raws = [
        RawSAM3Prediction("edge1", "P1", "knife", 0.70, (0, 0, 20, 20), w, h),
        RawSAM3Prediction("edge2", "P1", "handgun", 0.72, (180, 180, 200, 200), w, h),
    ]
    res_no_excl = postprocess_predictions(border_raws, vocab)
    assert res_no_excl.retained_count == 2
    assert res_no_excl.suppressed_count == 0

    # Configured ExclusionRegion suppresses screenshot overlay detection explicitly
    excl = ExclusionRegion(region_id="hud_banner", bbox_xyxy=(0, 0, 200, 30), reason="Screenshot UI bar")
    cfg = PostProcessConfig(exclusion_regions=(excl,))
    res_with_excl = postprocess_predictions(border_raws, vocab, cfg)
    assert [p.raw_id for p in res_with_excl.retained] == ["edge2"]
    assert res_with_excl.suppressed[0].raw_id == "edge1"
    assert res_with_excl.suppressed[0].suppression_reason == "exclusion_region:hud_banner"


def test_v4_09_determinism_across_shuffled_inputs() -> None:
    vocab = load_vocabulary()
    raws = [
        RawSAM3Prediction("r1", "P1", "bloodstain", 0.85, (10, 10, 40, 40), 100, 100),
        RawSAM3Prediction("r2", "P1", "reddish stain", 0.65, (11, 11, 39, 39), 100, 100),
        RawSAM3Prediction("r3", "P1", "knife", 0.75, (50, 50, 90, 90), 100, 100),
        RawSAM3Prediction("r4", "P1", "chair", 0.50, (20, 20, 70, 70), 100, 100),
    ]
    baseline = postprocess_predictions(raws, vocab)

    rng = random.Random(42)
    for _ in range(5):
        shuffled = list(raws)
        rng.shuffle(shuffled)
        run = postprocess_predictions(shuffled, vocab)
        assert [(p.raw_id, p.canonical_label, p.confidence) for p in run.retained] == [
            (p.raw_id, p.canonical_label, p.confidence) for p in baseline.retained
        ]
        assert [(p.raw_id, p.suppression_reason, p.suppressed_by_raw_id) for p in run.suppressed] == [
            (p.raw_id, p.suppression_reason, p.suppressed_by_raw_id) for p in baseline.suppressed
        ]
        assert run.config_sha256 == baseline.config_sha256


def test_v4_06_10_workload_reduction_and_traceability() -> None:
    vocab = load_vocabulary()
    cfg = PostProcessConfig(class_confidence_thresholds={"bloodstain": 0.35, "numbered_evidence_marker": 0.35})

    raws: list[RawSAM3Prediction] = [
        RawSAM3Prediction("k_valid", "P1", "knife", 0.88, (10, 10, 45, 45), 200, 200),
        RawSAM3Prediction("h_valid", "P1", "handgun", 0.84, (120, 120, 160, 160), 200, 200),
        RawSAM3Prediction("b_valid", "P1", "bloodstain", 0.78, (60, 60, 90, 90), 200, 200),
        RawSAM3Prediction("m_valid", "P1", "numbered_evidence_marker", 0.81, (95, 60, 115, 85), 200, 200),
    ]
    # Add 20 noisy duplicate/low-confidence candidates
    for i in range(10):
        raws.append(RawSAM3Prediction(f"b_dup_{i}", "P1", "reddish stain", 0.50 + i * 0.01, (61, 61, 89, 89), 200, 200))
        raws.append(RawSAM3Prediction(f"m_low_{i}", "P1", "numbered evidence marker", 0.26, (95, 60, 115, 85), 200, 200))

    res = postprocess_predictions(raws, vocab, cfg)
    assert res.raw_count == 24
    assert res.retained_count == 4
    assert res.suppressed_count == 20
    assert res.suppression_summary == {
        "below_confidence_threshold": 10,
        "duplicate_same_class": 10,
    }
    # P0 items appear before P1 items
    assert [p.priority for p in res.retained] == ["P0", "P0", "P1", "P1"]
