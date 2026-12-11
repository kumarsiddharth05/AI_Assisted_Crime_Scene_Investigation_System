"""Deterministic SAM 3 detection post-processing for Module 2 (Stage V4).

Pure Python stdlib + NumPy (zero torch/transformers/network dependencies).
Machine suppression is strictly separated from investigator dismissal.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from src.yolo.vocabulary import ForensicVocabulary

PRIORITY_RANK: dict[str, int] = {"P0": 0, "P1": 1, "P2": 2, "P3": 3}


def _box_area(box: tuple[float, float, float, float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def compute_box_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Compute standard bounding-box IoU in [0.0, 1.0] (0.0 if disjoint or zero area)."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])

    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0

    area_a = _box_area(box_a)
    area_b = _box_area(box_b)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def compute_box_overlap_fraction(
    box: tuple[float, float, float, float],
    region_box: tuple[float, float, float, float],
) -> float:
    """Compute fraction of `box` area intersecting `region_box`."""
    area = _box_area(box)
    if area <= 0.0:
        return 0.0

    ix1 = max(box[0], region_box[0])
    iy1 = max(box[1], region_box[1])
    ix2 = min(box[2], region_box[2])
    iy2 = min(box[3], region_box[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return inter / area


def compute_mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Compute foreground pixel IoU over boolean 2D masks (raises ValueError if shapes differ)."""
    if mask_a.shape != mask_b.shape:
        raise ValueError(f"Mask shapes must match for IoU, got {mask_a.shape} vs {mask_b.shape}")
    if mask_a.ndim != 2:
        raise ValueError(f"Masks must be 2D, got ndim={mask_a.ndim}")

    ma = np.asarray(mask_a, dtype=bool)
    mb = np.asarray(mask_b, dtype=bool)
    union = int(np.count_nonzero(ma | mb))
    if union == 0:
        return 0.0
    inter = int(np.count_nonzero(ma & mb))
    return inter / float(union)


def count_connected_components(mask: np.ndarray) -> int:
    """Deterministic 4-connected foreground component counter using iterative row-run union-find."""
    if mask.ndim != 2:
        raise ValueError(f"Mask must be 2D, got ndim={mask.ndim}")
    mb = np.asarray(mask, dtype=bool)
    height, width = mb.shape
    if height == 0 or width == 0 or not np.any(mb):
        return 0

    parent: list[int] = []

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    prev_runs: list[tuple[int, int, int]] = []
    for y in range(height):
        row = mb[y]
        if not np.any(row):
            prev_runs = []
            continue

        padded = np.empty(width + 2, dtype=np.int8)
        padded[0] = 0
        padded[1:-1] = row.view(np.int8)
        padded[-1] = 0
        diffs = np.diff(padded)
        starts = np.flatnonzero(diffs == 1)
        ends = np.flatnonzero(diffs == -1)

        cur_runs: list[tuple[int, int, int]] = []
        p_idx = 0
        n_prev = len(prev_runs)

        for s_np, e_np in zip(starts, ends):
            s = int(s_np)
            e = int(e_np)
            cid = len(parent)
            parent.append(cid)
            cur_runs.append((s, e, cid))

            while p_idx < n_prev and prev_runs[p_idx][1] <= s:
                p_idx += 1
            scan = p_idx
            while scan < n_prev and prev_runs[scan][0] < e:
                _union(cid, prev_runs[scan][2])
                scan += 1

        prev_runs = cur_runs

    roots = {_find(i) for i in range(len(parent))}
    return len(roots)


@dataclass(frozen=True)
class ExclusionRegion:
    """Optional user-configured spatial exclusion region (never auto-created)."""

    region_id: str
    bbox_xyxy: tuple[float, float, float, float]
    reason: str
    overlap_threshold: float = 0.50

    def __post_init__(self) -> None:
        if not isinstance(self.region_id, str) or not self.region_id.strip():
            raise ValueError("region_id must be a non-empty string")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("reason must be a non-empty string")
        if len(self.bbox_xyxy) != 4 or not all(math.isfinite(float(c)) for c in self.bbox_xyxy):
            raise ValueError(f"bbox_xyxy must have 4 finite coordinates, got {self.bbox_xyxy}")
        coords = (
            float(self.bbox_xyxy[0]),
            float(self.bbox_xyxy[1]),
            float(self.bbox_xyxy[2]),
            float(self.bbox_xyxy[3]),
        )
        if coords[2] <= coords[0] or coords[3] <= coords[1]:
            raise ValueError(f"ExclusionRegion bbox_xyxy must have positive area, got {coords}")
        object.__setattr__(self, "bbox_xyxy", coords)

        if not math.isfinite(self.overlap_threshold) or not (0.0 < self.overlap_threshold <= 1.0):
            raise ValueError(f"overlap_threshold must be in (0.0, 1.0], got {self.overlap_threshold}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "region_id": self.region_id,
            "bbox_xyxy": list(self.bbox_xyxy),
            "reason": self.reason,
            "overlap_threshold": self.overlap_threshold,
        }


@dataclass(frozen=True)
class PostProcessConfig:
    """Versioned configuration for deterministic SAM 3 post-processing."""

    configuration_version: str = "1.0.0"
    default_confidence_threshold: float = 0.25
    class_confidence_thresholds: dict[str, float] = field(default_factory=dict)
    box_iou_threshold: float = 0.50
    mask_iou_threshold: float = 0.50
    min_mask_area_pixels: int = 1
    max_mask_area_ratio: float = 0.95
    min_mask_bbox_overlap: float = 0.05
    exclusion_regions: tuple[ExclusionRegion, ...] = ()

    def __post_init__(self) -> None:
        if not self.configuration_version.strip():
            raise ValueError("configuration_version must be non-empty")
        for name, val in (
            ("default_confidence_threshold", self.default_confidence_threshold),
            ("box_iou_threshold", self.box_iou_threshold),
            ("mask_iou_threshold", self.mask_iou_threshold),
            ("max_mask_area_ratio", self.max_mask_area_ratio),
        ):
            if not math.isfinite(val) or not (0.0 < val <= 1.0):
                raise ValueError(f"{name} must be in (0.0, 1.0], got {val}")
        if not math.isfinite(self.min_mask_bbox_overlap) or not (0.0 <= self.min_mask_bbox_overlap <= 1.0):
            raise ValueError(f"min_mask_bbox_overlap must be in [0.0, 1.0], got {self.min_mask_bbox_overlap}")
        if self.min_mask_area_pixels < 1:
            raise ValueError(f"min_mask_area_pixels must be >= 1, got {self.min_mask_area_pixels}")
        for label, thresh in self.class_confidence_thresholds.items():
            if not math.isfinite(thresh) or not (0.0 < thresh <= 1.0):
                raise ValueError(f"class threshold for '{label}' must be in (0.0, 1.0], got {thresh}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "configuration_version": self.configuration_version,
            "default_confidence_threshold": self.default_confidence_threshold,
            "class_confidence_thresholds": dict(sorted(self.class_confidence_thresholds.items())),
            "box_iou_threshold": self.box_iou_threshold,
            "mask_iou_threshold": self.mask_iou_threshold,
            "min_mask_area_pixels": self.min_mask_area_pixels,
            "max_mask_area_ratio": self.max_mask_area_ratio,
            "min_mask_bbox_overlap": self.min_mask_bbox_overlap,
            "exclusion_regions": [r.to_dict() for r in self.exclusion_regions],
        }

    def config_sha256(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RawSAM3Prediction:
    raw_id: str
    photo_id: str
    source_prompt: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    image_width: int
    image_height: int
    mask: np.ndarray | None = None
    mask_ref: str | None = None


@dataclass(frozen=True)
class ProcessedPrediction:
    raw_id: str
    photo_id: str
    canonical_label: str
    display_label: str
    source_prompt: str
    priority: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    image_width: int
    image_height: int
    mask_ref: str | None
    mask_area_pixels: int | None
    mask_area_ratio: float | None
    connected_components: int | None
    processing_status: Literal["retained", "suppressed"]
    suppression_reason: str | None = None
    suppressed_by_raw_id: str | None = None


@dataclass(frozen=True)
class PostProcessResult:
    retained: list[ProcessedPrediction]
    suppressed: list[ProcessedPrediction]
    raw_count: int
    retained_count: int
    suppressed_count: int
    suppression_summary: dict[str, int]
    exclusion_regions_applied: list[dict[str, Any]]
    config_version: str
    config_sha256: str


@dataclass
class _CandidateWorkItem:
    raw: RawSAM3Prediction
    canonical_label: str
    display_label: str
    priority: str
    clipped_bbox: tuple[float, float, float, float]
    mask_bool: np.ndarray | None
    mask_area_pixels: int | None
    mask_area_ratio: float | None
    connected_components: int | None


def _make_suppressed(
    raw: RawSAM3Prediction,
    canonical_label: str,
    display_label: str,
    priority: str,
    bbox_xyxy: tuple[float, float, float, float],
    reason: str,
    *,
    suppressed_by_raw_id: str | None = None,
    mask_area_pixels: int | None = None,
    mask_area_ratio: float | None = None,
    connected_components: int | None = None,
) -> ProcessedPrediction:
    return ProcessedPrediction(
        raw_id=raw.raw_id,
        photo_id=raw.photo_id,
        canonical_label=canonical_label,
        display_label=display_label,
        source_prompt=raw.source_prompt,
        priority=priority,
        confidence=raw.confidence,
        bbox_xyxy=bbox_xyxy,
        image_width=raw.image_width,
        image_height=raw.image_height,
        mask_ref=raw.mask_ref,
        mask_area_pixels=mask_area_pixels,
        mask_area_ratio=mask_area_ratio,
        connected_components=connected_components,
        processing_status="suppressed",
        suppression_reason=reason,
        suppressed_by_raw_id=suppressed_by_raw_id,
    )


def postprocess_predictions(
    raw_predictions: list[RawSAM3Prediction],
    vocabulary: ForensicVocabulary,
    config: PostProcessConfig | None = None,
) -> PostProcessResult:
    """Execute the deterministic 8-step SAM 3 post-processing pipeline."""
    cfg = config or PostProcessConfig()
    concept_by_label = {c.canonical_label: c for c in vocabulary.concepts}

    suppressed: list[ProcessedPrediction] = []
    survivors: list[_CandidateWorkItem] = []

    for raw in raw_predictions:
        # Step 2 (early label lookup for consistent reporting on suppressed items)
        canonical_label, display_label = vocabulary.resolve_canonical_label(raw.source_prompt)
        concept = concept_by_label.get(canonical_label)
        priority = concept.priority if concept is not None else "P3"

        raw_box = (
            float(raw.bbox_xyxy[0]),
            float(raw.bbox_xyxy[1]),
            float(raw.bbox_xyxy[2]),
            float(raw.bbox_xyxy[3]),
        )

        # Step 1: Structural & Numerical Validation (V4-01)
        if not math.isfinite(raw.confidence) or not (0.0 <= raw.confidence <= 1.0):
            suppressed.append(
                _make_suppressed(raw, canonical_label, display_label, priority, raw_box, "invalid_confidence")
            )
            continue

        if raw.image_width <= 0 or raw.image_height <= 0:
            suppressed.append(
                _make_suppressed(raw, canonical_label, display_label, priority, raw_box, "invalid_image_dimensions")
            )
            continue

        if not all(math.isfinite(c) for c in raw_box) or raw_box[2] <= raw_box[0] or raw_box[3] <= raw_box[1]:
            suppressed.append(
                _make_suppressed(raw, canonical_label, display_label, priority, raw_box, "invalid_bbox")
            )
            continue

        cx1 = max(0.0, min(float(raw.image_width), raw_box[0]))
        cy1 = max(0.0, min(float(raw.image_height), raw_box[1]))
        cx2 = max(0.0, min(float(raw.image_width), raw_box[2]))
        cy2 = max(0.0, min(float(raw.image_height), raw_box[3]))
        clipped_box = (cx1, cy1, cx2, cy2)

        if cx2 <= cx1 or cy2 <= cy1:
            suppressed.append(
                _make_suppressed(raw, canonical_label, display_label, priority, clipped_box, "out_of_bounds_bbox")
            )
            continue

        mask_bool: np.ndarray | None = None
        area_px: int | None = None
        area_ratio: float | None = None
        components: int | None = None

        if raw.mask is not None:
            if raw.mask.ndim != 2 or raw.mask.shape != (raw.image_height, raw.image_width):
                suppressed.append(
                    _make_suppressed(raw, canonical_label, display_label, priority, clipped_box, "wrong_shape_mask")
                )
                continue

            mask_bool = np.asarray(raw.mask, dtype=bool)
            area_px = int(np.count_nonzero(mask_bool))
            area_ratio = area_px / float(raw.image_width * raw.image_height)

            if area_px < cfg.min_mask_area_pixels:
                suppressed.append(
                    _make_suppressed(
                        raw, canonical_label, display_label, priority, clipped_box, "empty_mask",
                        mask_area_pixels=area_px, mask_area_ratio=area_ratio,
                    )
                )
                continue

            if area_ratio > cfg.max_mask_area_ratio:
                suppressed.append(
                    _make_suppressed(
                        raw, canonical_label, display_label, priority, clipped_box, "excessive_full_frame_mask",
                        mask_area_pixels=area_px, mask_area_ratio=area_ratio,
                    )
                )
                continue

            bx1 = max(0, int(math.floor(cx1)))
            by1 = max(0, int(math.floor(cy1)))
            bx2 = min(raw.image_width, int(math.ceil(cx2)))
            by2 = min(raw.image_height, int(math.ceil(cy2)))
            inside_px = int(np.count_nonzero(mask_bool[by1:by2, bx1:bx2])) if (bx2 > bx1 and by2 > by1) else 0
            bbox_overlap = inside_px / float(area_px)
            if bbox_overlap < cfg.min_mask_bbox_overlap:
                suppressed.append(
                    _make_suppressed(
                        raw, canonical_label, display_label, priority, clipped_box, "mask_bbox_mismatch",
                        mask_area_pixels=area_px, mask_area_ratio=area_ratio,
                    )
                )
                continue

        # Step 3: Class-Specific Confidence Filtering (V4-02, V4-03)
        if canonical_label in cfg.class_confidence_thresholds:
            threshold = cfg.class_confidence_thresholds[canonical_label]
        elif concept is not None:
            threshold = concept.confidence_threshold
        else:
            threshold = cfg.default_confidence_threshold

        if raw.confidence < threshold:
            suppressed.append(
                _make_suppressed(
                    raw, canonical_label, display_label, priority, clipped_box, "below_confidence_threshold",
                    mask_area_pixels=area_px, mask_area_ratio=area_ratio,
                )
            )
            continue

        # Step 4: Optional Exclusion Regions (V4-08)
        excluded_by: str | None = None
        for region in cfg.exclusion_regions:
            if compute_box_overlap_fraction(clipped_box, region.bbox_xyxy) >= region.overlap_threshold:
                excluded_by = f"exclusion_region:{region.region_id}"
                break
        if excluded_by is not None:
            suppressed.append(
                _make_suppressed(
                    raw, canonical_label, display_label, priority, clipped_box, excluded_by,
                    mask_area_pixels=area_px, mask_area_ratio=area_ratio,
                )
            )
            continue

        # Step 5: Mask Diagnostics (V4.6)
        if mask_bool is not None:
            components = count_connected_components(mask_bool)

        survivors.append(
            _CandidateWorkItem(
                raw=raw,
                canonical_label=canonical_label,
                display_label=display_label,
                priority=priority,
                clipped_bbox=clipped_box,
                mask_bool=mask_bool,
                mask_area_pixels=area_px,
                mask_area_ratio=area_ratio,
                connected_components=components,
            )
        )

    # Step 6: Deterministic Same-Class Duplicate Suppression (V4-04, V4-05, V4-09)
    survivors.sort(
        key=lambda item: (-item.raw.confidence, -_box_area(item.clipped_bbox), item.raw.raw_id)
    )

    retained_by_class: dict[str, list[_CandidateWorkItem]] = {}
    retained_items: list[_CandidateWorkItem] = []

    for cand in survivors:
        same_class_retained = retained_by_class.get(cand.canonical_label, [])
        dup_parent_id: str | None = None

        for existing in same_class_retained:
            b_iou = compute_box_iou(cand.clipped_bbox, existing.clipped_bbox)
            m_iou = 0.0
            if cand.mask_bool is not None and existing.mask_bool is not None:
                m_iou = compute_mask_iou(cand.mask_bool, existing.mask_bool)

            if b_iou >= cfg.box_iou_threshold or (
                cand.mask_bool is not None and existing.mask_bool is not None and m_iou >= cfg.mask_iou_threshold
            ):
                dup_parent_id = existing.raw.raw_id
                break

        if dup_parent_id is not None:
            suppressed.append(
                _make_suppressed(
                    cand.raw,
                    cand.canonical_label,
                    cand.display_label,
                    cand.priority,
                    cand.clipped_bbox,
                    "duplicate_same_class",
                    suppressed_by_raw_id=dup_parent_id,
                    mask_area_pixels=cand.mask_area_pixels,
                    mask_area_ratio=cand.mask_area_ratio,
                    connected_components=cand.connected_components,
                )
            )
        else:
            retained_by_class.setdefault(cand.canonical_label, []).append(cand)
            retained_items.append(cand)

    # Step 7: Prioritization & Persistence Output
    retained: list[ProcessedPrediction] = [
        ProcessedPrediction(
            raw_id=item.raw.raw_id,
            photo_id=item.raw.photo_id,
            canonical_label=item.canonical_label,
            display_label=item.display_label,
            source_prompt=item.raw.source_prompt,
            priority=item.priority,
            confidence=item.raw.confidence,
            bbox_xyxy=item.clipped_bbox,
            image_width=item.raw.image_width,
            image_height=item.raw.image_height,
            mask_ref=item.raw.mask_ref,
            mask_area_pixels=item.mask_area_pixels,
            mask_area_ratio=item.mask_area_ratio,
            connected_components=item.connected_components,
            processing_status="retained",
            suppression_reason=None,
            suppressed_by_raw_id=None,
        )
        for item in retained_items
    ]
    retained.sort(key=lambda p: (PRIORITY_RANK.get(p.priority, 3), -p.confidence, p.raw_id))
    suppressed.sort(key=lambda p: p.raw_id)

    summary = dict(sorted(Counter(p.suppression_reason or "unknown" for p in suppressed).items()))
    return PostProcessResult(
        retained=retained,
        suppressed=suppressed,
        raw_count=len(raw_predictions),
        retained_count=len(retained),
        suppressed_count=len(suppressed),
        suppression_summary=summary,
        exclusion_regions_applied=[r.to_dict() for r in cfg.exclusion_regions],
        config_version=cfg.configuration_version,
        config_sha256=cfg.config_sha256(),
    )
