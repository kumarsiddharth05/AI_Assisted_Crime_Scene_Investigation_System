"""Pure Pillow + NumPy in-memory image/overlay/spatial-map figure preparation for Module 6.

Strictly read-only with respect to original photographs, .npz masks, and rectified PNGs:
never modifies files on disk and never invokes SAM 3 or YOLO re-inference.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


def _load_label_font(size: int = 13) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _draw_label_pill(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    text: str,
    *,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    img_w: int,
    img_h: int,
    bg_color: tuple[int, ...] = (15, 23, 42, 225),
    text_color: tuple[int, ...] = (255, 255, 255, 255),
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    pad_x, pad_y = 5.0, 3.0
    box_w = tw + pad_x * 2
    box_h = th + pad_y * 2
    px = max(2.0, min(float(img_w) - box_w - 2.0, x))
    py = max(2.0, min(float(img_h) - box_h - 2.0, y))
    draw.rectangle([px, py, px + box_w, py + box_h], fill=bg_color)
    draw.text((px + pad_x - bbox[0], py + pad_y - bbox[1]), text, fill=text_color, font=font)

_OVERLAY_COLORS: tuple[tuple[int, int, int], ...] = (
    (220, 38, 38),
    (37, 99, 235),
    (5, 150, 105),
    (217, 119, 6),
    (124, 58, 237),
)


@dataclass(frozen=True)
class PreparedImage:
    """EXIF-safe, aspect-preserved image bytes ready for ReportLab embedding."""

    image_bytes: bytes
    display_width: int
    display_height: int
    canonical_width: int
    canonical_height: int
    downscaled: bool


def _encode_png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _downscale_if_needed(img: Image.Image, max_w: int, max_h: int) -> tuple[Image.Image, bool]:
    w, h = img.size
    if w <= max_w and h <= max_h:
        return img, False
    scale = min(max_w / max(w, 1), max_h / max(h, 1))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
    return resized, True


def _load_canonical_rgb(image_path: Path) -> tuple[Image.Image, int, int]:
    with Image.open(image_path) as raw:
        transposed = ImageOps.exif_transpose(raw)
        rgb = transposed.convert("RGB")
        return rgb, rgb.width, rgb.height


def prepare_report_image_bytes(
    image_path: Path,
    *,
    max_width_px: int = 1200,
    max_height_px: int = 1200,
) -> PreparedImage:
    """Load an image EXIF-safely in memory, preserve aspect ratio, and downscale cleanly if oversized."""
    rgb, cw, ch = _load_canonical_rgb(image_path)
    scaled, downscaled = _downscale_if_needed(rgb, max_width_px, max_height_px)
    return PreparedImage(
        image_bytes=_encode_png(scaled),
        display_width=scaled.width,
        display_height=scaled.height,
        canonical_width=cw,
        canonical_height=ch,
        downscaled=downscaled,
    )


def render_confirmed_evidence_overlay(
    photo_path: Path,
    confirmed_items: Sequence[dict[str, Any]],
    masks_by_det_ref: dict[str, np.ndarray],
    *,
    max_width_px: int = 1200,
    max_height_px: int = 1200,
) -> PreparedImage:
    """Composite stored masks and bounding boxes ONLY for confirmed evidence onto an EXIF-safe copy."""
    rgb, cw, ch = _load_canonical_rgb(photo_path)
    rgba = rgb.convert("RGBA")

    for idx, item in enumerate(confirmed_items):
        color = _OVERLAY_COLORS[idx % len(_OVERLAY_COLORS)]
        det_ref = item.get("det_ref")
        mask = masks_by_det_ref.get(det_ref) if det_ref else None
        if mask is not None and mask.shape == (ch, cw):
            overlay = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
            alpha_arr = np.where(mask.astype(bool), 55, 0).astype(np.uint8)
            color_arr = np.zeros((ch, cw, 4), dtype=np.uint8)
            color_arr[..., 0] = color[0]
            color_arr[..., 1] = color[1]
            color_arr[..., 2] = color[2]
            color_arr[..., 3] = alpha_arr
            overlay = Image.fromarray(color_arr, mode="RGBA")
            rgba = Image.alpha_composite(rgba, overlay)

    draw = ImageDraw.Draw(rgba)
    font = _load_label_font(size=13)
    for idx, item in enumerate(confirmed_items):
        color = _OVERLAY_COLORS[idx % len(_OVERLAY_COLORS)]
        bbox = item.get("bbox_xyxy")
        label = str(item.get("label") or item.get("ref") or "")
        if bbox is not None and len(bbox) == 4:
            x1, y1, x2, y2 = [float(v) for v in bbox]
            x1 = max(0.0, min(float(cw - 1), x1))
            y1 = max(0.0, min(float(ch - 1), y1))
            x2 = max(0.0, min(float(cw - 1), x2))
            y2 = max(0.0, min(float(ch - 1), y2))
            draw.rectangle([x1, y1, x2, y2], outline=color + (255,), width=max(2, int(round(min(cw, ch) / 220))))
            tx, ty = x1, max(2.0, y1 - 22.0)
            _draw_label_pill(draw, tx, ty, label, font=font, img_w=cw, img_h=ch)

    final_rgb = rgba.convert("RGB")
    scaled, downscaled = _downscale_if_needed(final_rgb, max_width_px, max_height_px)
    return PreparedImage(
        image_bytes=_encode_png(scaled),
        display_width=scaled.width,
        display_height=scaled.height,
        canonical_width=cw,
        canonical_height=ch,
        downscaled=downscaled,
    )


def extract_evidence_crop(
    photo_path: Path,
    bbox_xyxy: tuple[float, float, float, float],
    *,
    padding_frac: float = 0.12,
    max_side_px: int = 320,
) -> PreparedImage:
    """Extract an aspect-preserved evidence crop from an EXIF-transposed in-memory copy."""
    rgb, cw, ch = _load_canonical_rgb(photo_path)
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    bw = max(4.0, x2 - x1)
    bh = max(4.0, y2 - y1)
    pad_x = bw * padding_frac
    pad_y = bh * padding_frac
    cx1 = max(0, int(round(x1 - pad_x)))
    cy1 = max(0, int(round(y1 - pad_y)))
    cx2 = min(cw, int(round(x2 + pad_x)))
    cy2 = min(ch, int(round(y2 + pad_y)))
    if cx2 <= cx1 or cy2 <= cy1:
        cx1, cy1, cx2, cy2 = 0, 0, cw, ch

    crop = rgb.crop((cx1, cy1, cx2, cy2))
    scaled, downscaled = _downscale_if_needed(crop, max_side_px, max_side_px)
    return PreparedImage(
        image_bytes=_encode_png(scaled),
        display_width=scaled.width,
        display_height=scaled.height,
        canonical_width=crop.width,
        canonical_height=crop.height,
        downscaled=downscaled,
    )


def _choose_metric_bar_length(plane_width_m: float) -> float:
    for cand in (2.0, 1.0, 0.5, 0.25, 0.1):
        if cand <= plane_width_m * 0.45:
            return cand
    return max(0.05, round(plane_width_m * 0.25, 2))


def render_annotated_spatial_map(
    rectified_path: Path,
    *,
    plane_width: float,
    plane_length: float,
    unit: str,
    calibration_state: str,
    positions: Sequence[dict[str, Any]],
    measurements: Sequence[dict[str, Any]],
    max_width_px: int = 1200,
    max_height_px: int = 1200,
) -> PreparedImage:
    """Render confirmed positions, axes, measurement lines, and proportional metric scale bar onto rectified PNG."""
    rgb, cw, ch = _load_canonical_rgb(rectified_path)
    canvas = rgb.copy()
    draw = ImageDraw.Draw(canvas)
    font = _load_label_font(size=13)

    def _to_px(px: float, py: float) -> tuple[float, float]:
        u = (px / max(plane_width, 1e-9)) * cw
        v = (py / max(plane_length, 1e-9)) * ch
        return u, v

    # Origin & +X / +Y directional axes near top-left corner
    axis_len_x = max(24.0, cw * 0.12)
    axis_len_y = max(24.0, ch * 0.12)
    ox, oy = 14.0, 14.0
    draw.line([(ox, oy), (ox + axis_len_x, oy)], fill=(37, 99, 235), width=3)
    draw.line([(ox, oy), (ox, oy + axis_len_y)], fill=(5, 150, 105), width=3)
    draw.text((ox + axis_len_x + 4, oy - 7), "+X", fill=(37, 99, 235), font=font)
    draw.text((ox - 6, oy + axis_len_y + 2), "+Y", fill=(5, 150, 105), font=font)

    pos_by_rev = {str(p["position_revision_id"]): p for p in positions if p.get("position_revision_id")}

    # Measurement connector lines (current measurements only)
    for m in measurements:
        revs = m.get("source_position_revisions") or ()
        if len(revs) >= 2 and revs[0] in pos_by_rev and revs[1] in pos_by_rev:
            pa = pos_by_rev[revs[0]]
            pb = pos_by_rev[revs[1]]
            ax, ay = _to_px(float(pa["plane_x"]), float(pa["plane_y"]))
            bx, by = _to_px(float(pb["plane_x"]), float(pb["plane_y"]))
            draw.line([(ax, ay), (bx, by)], fill=(217, 119, 6), width=3)
            mx, my = (ax + bx) / 2.0, (ay + by) / 2.0
            lbl = (
                f"{m['measurement_id']}: {float(m['nominal_value']):.3f} m"
                if calibration_state == "metric_calibrated" and unit == "meters"
                else f"{m['measurement_id']}"
            )
            _draw_label_pill(draw, mx + 4.0, my - 12.0, lbl, font=font, img_w=cw, img_h=ch, bg_color=(15, 23, 42), text_color=(255, 255, 255))

    # Confirmed evidence position markers
    r = max(5, int(round(min(cw, ch) / 70)))
    for p in positions:
        ux, uy = _to_px(float(p["plane_x"]), float(p["plane_y"]))
        draw.ellipse([ux - r, uy - r, ux + r, uy + r], fill=(220, 38, 38), outline=(255, 255, 255), width=2)
        lbl = str(p.get("evidence_id") or p.get("position_revision_id") or "")
        _draw_label_pill(draw, ux + r + 4.0, uy - 9.0, lbl, font=font, img_w=cw, img_h=ch, bg_color=(15, 23, 42), text_color=(255, 255, 255))

    # Proportional metric scale bar ONLY when calibration_state == 'metric_calibrated'
    if calibration_state == "metric_calibrated" and unit == "meters" and plane_width > 0:
        bar_m = _choose_metric_bar_length(plane_width)
        bar_px = bar_m * (cw / plane_width)
        bx1 = 18.0
        by = float(ch) - 18.0
        bx2 = min(float(cw) - 18.0, bx1 + bar_px)
        draw.rectangle([bx1 - 6, by - 22, max(bx2 + 12, bx1 + 58), by + 10], fill=(255, 255, 255))
        draw.line([(bx1, by), (bx2, by)], fill=(15, 23, 42), width=4)
        draw.line([(bx1, by - 5), (bx1, by + 5)], fill=(15, 23, 42), width=2)
        draw.line([(bx2, by - 5), (bx2, by + 5)], fill=(15, 23, 42), width=2)
        draw.text((bx1, by - 19), f"{bar_m:g} m", fill=(15, 23, 42), font=font)

    scaled, downscaled = _downscale_if_needed(canvas, max_width_px, max_height_px)
    return PreparedImage(
        image_bytes=_encode_png(scaled),
        display_width=scaled.width,
        display_height=scaled.height,
        canonical_width=cw,
        canonical_height=ch,
        downscaled=downscaled,
    )
