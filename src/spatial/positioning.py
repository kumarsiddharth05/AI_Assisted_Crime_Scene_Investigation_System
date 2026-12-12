"""Pure deterministic evidence positioning suggestions for Module 3 Phase S4."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from src.spatial.coordinates import CanonicalImagePoint, PlanePoint
from src.spatial.exceptions import CoordinateError

_CENTROID_DISCLAIMER = (
    "Image-space mask centroid suggestion only; under projective distortion or object height "
    "this is not a physical 3D object centroid. Investigator verification required."
)

_CONTACT_DISCLAIMER = (
    "Heuristic lowest-band contact-point suggestion only; camera tilt, occlusion, and object "
    "geometry can invalidate lowest-row contact assumptions. Investigator must verify actual "
    "surface contact or mark the object off-plane / unmapped."
)

_MANUAL_DISCLAIMER = (
    "Manual canonical image coordinate; investigator must verify surface membership on the target plane."
)


@dataclass(frozen=True)
class PositionSuggestion:
    """Deterministic canonical image-space positioning suggestion."""

    image_point: CanonicalImagePoint
    method: str
    source_det_ref: str | None
    mask_used: bool
    mask_pixel_count: int | None
    disclaimer: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_point": asdict(self.image_point),
            "method": self.method,
            "source_det_ref": self.source_det_ref,
            "mask_used": self.mask_used,
            "mask_pixel_count": self.mask_pixel_count,
            "disclaimer": self.disclaimer,
        }


@dataclass(frozen=True)
class PhotoVisualContext:
    """Read-only visual summary for a photo partitioned by detection disposition."""

    case_id: str
    photo_id: str
    canonical_width: int
    canonical_height: int
    exif_orientation: int | None
    photo_sha256: str
    confirmed_detections: tuple[dict[str, Any], ...]
    unreviewed_detections: tuple[dict[str, Any], ...]
    dismissed_detections: tuple[dict[str, Any], ...]
    eligible_evidence: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "photo_id": self.photo_id,
            "canonical_width": self.canonical_width,
            "canonical_height": self.canonical_height,
            "exif_orientation": self.exif_orientation,
            "photo_sha256": self.photo_sha256,
            "confirmed_detections": list(self.confirmed_detections),
            "unreviewed_detections": list(self.unreviewed_detections),
            "dismissed_detections": list(self.dismissed_detections),
            "eligible_evidence": list(self.eligible_evidence),
        }


@dataclass(frozen=True)
class SuggestedEvidencePosition:
    """Read-only planar suggestion with authority and supported-region diagnostics."""

    suggestion: PositionSuggestion
    plane_point: PlanePoint
    in_supported_region: bool
    eligible_for_confirmation: bool
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "suggestion": self.suggestion.to_dict(),
            "plane_point": asdict(self.plane_point),
            "in_supported_region": self.in_supported_region,
            "eligible_for_confirmation": self.eligible_for_confirmation,
            "warnings": list(self.warnings),
        }


def validate_mask_dimensions(
    mask: np.ndarray,
    canonical_width: int,
    canonical_height: int,
) -> np.ndarray:
    """Validate 2D boolean mask matching exact (canonical_height, canonical_width) without resizing."""
    if canonical_width <= 0 or canonical_height <= 0:
        raise CoordinateError(f"Canonical dimensions must be positive, got {canonical_width}x{canonical_height}")
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise CoordinateError(f"Mask must be 2D, got shape {arr.shape}")
    if arr.shape != (canonical_height, canonical_width):
        raise CoordinateError(
            f"Mask shape {arr.shape} does not match canonical dimensions {(canonical_height, canonical_width)}"
        )
    return np.asarray(arr, dtype=bool)


def suggest_mask_centroid(
    mask: np.ndarray,
    canonical_width: int,
    canonical_height: int,
    *,
    source_det_ref: str | None = None,
) -> PositionSuggestion:
    """Compute image-space mask centroid using pixel centers (col + 0.5, row + 0.5)."""
    mask_bool = validate_mask_dimensions(mask, canonical_width, canonical_height)
    ys, xs = np.nonzero(mask_bool)
    count = int(xs.size)
    if count == 0:
        raise CoordinateError("Cannot compute mask centroid from an empty mask (0 foreground pixels).")

    u = float(np.mean(xs, dtype=np.float64) + 0.5)
    v = float(np.mean(ys, dtype=np.float64) + 0.5)
    return PositionSuggestion(
        image_point=CanonicalImagePoint(u=u, v=v),
        method="mask_centroid",
        source_det_ref=source_det_ref,
        mask_used=True,
        mask_pixel_count=count,
        disclaimer=_CENTROID_DISCLAIMER,
    )


def suggest_contact_point(
    *,
    mask: np.ndarray | None,
    bbox_xyxy: tuple[float, float, float, float] | None,
    canonical_width: int,
    canonical_height: int,
    source_det_ref: str | None = None,
    bottom_band_fraction: float = 0.05,
) -> PositionSuggestion:
    """Suggest a surface contact point from mask lowest band or bbox bottom-center fallback."""
    if bottom_band_fraction <= 0.0 or bottom_band_fraction > 1.0 or not math.isfinite(bottom_band_fraction):
        raise CoordinateError(f"bottom_band_fraction must be in (0, 1], got {bottom_band_fraction}")

    if mask is not None:
        mask_bool = validate_mask_dimensions(mask, canonical_width, canonical_height)
        ys, xs = np.nonzero(mask_bool)
        count = int(xs.size)
        if count == 0:
            raise CoordinateError("Cannot compute contact point from an empty mask (0 foreground pixels).")
        max_y = int(np.max(ys))
        band_px = int(math.floor(float(canonical_height) * bottom_band_fraction))
        min_band_y = max(0, max_y - band_px)
        band_xs = xs[ys >= min_band_y]
        u = float(np.median(band_xs) + 0.5)
        v = float(max_y + 0.5)
        return PositionSuggestion(
            image_point=CanonicalImagePoint(u=u, v=v),
            method="contact_point",
            source_det_ref=source_det_ref,
            mask_used=True,
            mask_pixel_count=count,
            disclaimer=_CONTACT_DISCLAIMER,
        )

    if bbox_xyxy is None or len(bbox_xyxy) != 4:
        raise CoordinateError("Either non-empty mask or valid 4-element bbox_xyxy is required for contact_point.")
    x1, y1, x2, y2 = (float(c) for c in bbox_xyxy)
    if not all(math.isfinite(c) for c in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
        raise CoordinateError(f"Invalid bbox_xyxy for contact_point fallback: {bbox_xyxy}")
    if x1 < 0.0 or y1 < 0.0 or x2 > float(canonical_width) or y2 > float(canonical_height):
        raise CoordinateError(
            f"bbox_xyxy {bbox_xyxy} exceeds canonical bounds [0, {canonical_width}] x [0, {canonical_height}]"
        )
    return PositionSuggestion(
        image_point=CanonicalImagePoint(u=(x1 + x2) / 2.0, v=y2),
        method="contact_point",
        source_det_ref=source_det_ref,
        mask_used=False,
        mask_pixel_count=None,
        disclaimer=_CONTACT_DISCLAIMER,
    )


def build_manual_point(
    u: float,
    v: float,
    canonical_width: int,
    canonical_height: int,
) -> PositionSuggestion:
    """Validate manual canonical image coordinate within [0, W] x [0, H]."""
    if canonical_width <= 0 or canonical_height <= 0:
        raise CoordinateError(f"Canonical dimensions must be positive, got {canonical_width}x{canonical_height}")
    pt = CanonicalImagePoint(u=u, v=v)
    if pt.u < 0.0 or pt.u > float(canonical_width) or pt.v < 0.0 or pt.v > float(canonical_height):
        raise CoordinateError(
            f"Manual point ({pt.u}, {pt.v}) is outside canonical bounds [0, {canonical_width}] x [0, {canonical_height}]"
        )
    return PositionSuggestion(
        image_point=pt,
        method="manual",
        source_det_ref=None,
        mask_used=False,
        mask_pixel_count=None,
        disclaimer=_MANUAL_DISCLAIMER,
    )
