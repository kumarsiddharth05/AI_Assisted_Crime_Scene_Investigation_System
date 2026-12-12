"""Deterministic planar perspective rectification and PNG raster export."""

from __future__ import annotations

import hashlib
import io
import math
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from src.spatial.config import (
    DEFAULT_RENDER_PX_PER_UNIT,
    MAX_RECTIFIED_PIXELS,
    MAX_RECTIFIED_SIDE_PX,
)
from src.spatial.coordinates import CanonicalImage
from src.spatial.exceptions import RectificationError


@dataclass(frozen=True)
class RectificationResult:
    """Rectified planar raster, binary validity mask, deterministic PNG bytes, and metadata."""

    rectified_rgb: np.ndarray
    valid_mask: np.ndarray
    png_bytes: bytes
    source_sha256: str
    derived_sha256: str
    plane_width: float
    plane_length: float
    unit: str
    output_width: int
    output_height: int
    requested_pixels_per_unit: float
    effective_pixels_per_unit: float
    resolution_clamped: bool
    valid_pixel_fraction: float


def rectify_planar_image(
    canonical_image: CanonicalImage,
    H_img_to_plane: np.ndarray,
    *,
    plane_width: float,
    plane_length: float,
    unit: str = "meters",
    pixels_per_unit: float = DEFAULT_RENDER_PX_PER_UNIT,
    auto_clamp_resolution: bool = False,
    max_side_px: int = MAX_RECTIFIED_SIDE_PX,
    max_pixels: int = MAX_RECTIFIED_PIXELS,
) -> RectificationResult:
    """Warp canonical RGB image into rectified planar coordinates with explicit scale & safety bounds."""
    if not math.isfinite(plane_width) or plane_width <= 0.0:
        raise RectificationError(f"plane_width must be finite positive, got {plane_width}")
    if not math.isfinite(plane_length) or plane_length <= 0.0:
        raise RectificationError(f"plane_length must be finite positive, got {plane_length}")
    if not math.isfinite(pixels_per_unit) or pixels_per_unit <= 0.0:
        raise RectificationError(f"pixels_per_unit must be finite positive, got {pixels_per_unit}")

    H_f64 = np.asarray(H_img_to_plane, dtype=np.float64)
    if H_f64.shape != (3, 3) or not np.all(np.isfinite(H_f64)):
        raise RectificationError("H_img_to_plane must be a finite 3x3 float64 matrix.")

    req_s = float(pixels_per_unit)
    eff_s = req_s
    out_w = max(1, int(round(plane_width * eff_s)))
    out_h = max(1, int(round(plane_length * eff_s)))
    clamped = False

    if out_w > max_side_px or out_h > max_side_px or (out_w * out_h) > max_pixels:
        if not auto_clamp_resolution:
            raise RectificationError(
                f"Requested rectified output {out_w}x{out_h} ({out_w * out_h} px) exceeds safe limits "
                f"(max_side_px={max_side_px}, max_pixels={max_pixels})."
            )
        scale_side = min(max_side_px / float(out_w), max_side_px / float(out_h), 1.0)
        scale_area = math.sqrt(max_pixels / float(out_w * out_h)) if (out_w * out_h) > max_pixels else 1.0
        factor = min(scale_side, scale_area)
        eff_s = req_s * factor
        out_w = max(1, min(max_side_px, int(math.floor(plane_width * eff_s))))
        out_h = max(1, min(max_side_px, int(math.floor(plane_length * eff_s))))
        clamped = True

    scale_mat = np.array(
        [
            [eff_s, 0.0, 0.0],
            [0.0, eff_s, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    H_img_to_raster = scale_mat @ H_f64

    warped_rgb = cv2.warpPerspective(
        canonical_image.rgb,
        H_img_to_raster,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )

    src_mask = np.full((canonical_image.height, canonical_image.width), 255, dtype=np.uint8)
    warped_mask_u8 = cv2.warpPerspective(
        src_mask,
        H_img_to_raster,
        (out_w, out_h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    valid_mask = warped_mask_u8 > 0
    valid_fraction = float(np.count_nonzero(valid_mask)) / float(out_w * out_h)

    buf = io.BytesIO()
    Image.fromarray(warped_rgb, mode="RGB").save(buf, format="PNG", compress_level=6)
    png_bytes = buf.getvalue()
    derived_sha256 = hashlib.sha256(png_bytes).hexdigest()

    return RectificationResult(
        rectified_rgb=warped_rgb,
        valid_mask=valid_mask,
        png_bytes=png_bytes,
        source_sha256=canonical_image.source_sha256,
        derived_sha256=derived_sha256,
        plane_width=float(plane_width),
        plane_length=float(plane_length),
        unit=unit,
        output_width=out_w,
        output_height=out_h,
        requested_pixels_per_unit=req_s,
        effective_pixels_per_unit=eff_s,
        resolution_clamped=clamped,
        valid_pixel_fraction=valid_fraction,
    )
