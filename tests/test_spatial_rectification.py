"""Offline unit tests for Module 3 Phase S1 perspective rectification and PNG export."""

from __future__ import annotations

import hashlib
import io

import cv2
import numpy as np
import pytest
from PIL import Image

from src.spatial.coordinates import (
    CanonicalImagePoint,
    Correspondence,
    build_rectangular_plane_corners,
    load_canonical_image,
)
from src.spatial.exceptions import RectificationError
from src.spatial.geometry import estimate_homography
from src.spatial.rectification import rectify_planar_image


def _make_perspective_card_scene() -> tuple[bytes, list[Correspondence], float, float]:
    # Synthetic 4.0m x 3.0m card with distinct TL=Red, TR=Green, BR=Blue, BL=Yellow corners
    card = np.full((300, 400, 3), 200, dtype=np.uint8)
    card[0:80, 0:80] = [255, 0, 0]      # TL Red
    card[0:80, 320:400] = [0, 255, 0]   # TR Green
    card[220:300, 320:400] = [0, 0, 255]  # BR Blue
    card[220:300, 0:80] = [255, 255, 0]   # BL Yellow

    card_corners = np.array([[0.0, 0.0], [400.0, 0.0], [400.0, 300.0], [0.0, 300.0]], dtype=np.float64)
    img_corners = np.array([[180.0, 120.0], [640.0, 150.0], [720.0, 520.0], [110.0, 470.0]], dtype=np.float64)
    H_card_to_img, _ = cv2.findHomography(card_corners, img_corners, method=0)
    scene = cv2.warpPerspective(card, H_card_to_img, (800, 600), flags=cv2.INTER_NEAREST)

    buf = io.BytesIO()
    Image.fromarray(scene, mode="RGB").save(buf, format="PNG")
    plane_corners = build_rectangular_plane_corners(4.0, 3.0, unit="meters")
    corrs = [
        Correspondence(CanonicalImagePoint(float(u), float(v)), p)
        for (u, v), p in zip(img_corners, plane_corners)
    ]
    return buf.getvalue(), corrs, 4.0, 3.0


def test_s1_rectification_recovers_corners_aspect_mask_and_reproducibility() -> None:
    orig_png, corrs, pw, pl = _make_perspective_card_scene()
    orig_sha = hashlib.sha256(orig_png).hexdigest()
    canon = load_canonical_image(orig_png)

    sol = estimate_homography(
        corrs, canon.width, canon.height, method="four_point", calibration_state="metric_calibrated", plane_width=pw, plane_length=pl
    )
    res1 = rectify_planar_image(canon, sol.H, plane_width=pw, plane_length=pl, pixels_per_unit=100.0)
    res2 = rectify_planar_image(canon, sol.H, plane_width=pw, plane_length=pl, pixels_per_unit=100.0)

    assert (res1.output_width, res1.output_height) == (400, 300)
    assert res1.resolution_clamped is False
    assert res1.source_sha256 == orig_sha
    assert res1.derived_sha256 == res2.derived_sha256
    assert res1.png_bytes == res2.png_bytes
    assert res1.valid_mask.shape == (300, 400)
    assert res1.valid_pixel_fraction > 0.95

    # Check recovered corner colors near TL, TR, BR, BL
    rgb = res1.rectified_rgb
    assert rgb[15, 15, 0] > 200 and rgb[15, 15, 1] < 50      # Red TL
    assert rgb[15, 385, 1] > 200 and rgb[15, 385, 0] < 50    # Green TR
    assert rgb[285, 385, 2] > 200 and rgb[285, 385, 0] < 50  # Blue BR
    assert rgb[285, 15, 0] > 200 and rgb[285, 15, 1] > 200   # Yellow BL


def test_s1_rectification_dimension_limits_and_clamping() -> None:
    orig_png, corrs, pw, pl = _make_perspective_card_scene()
    canon = load_canonical_image(orig_png)
    sol = estimate_homography(corrs, canon.width, canon.height, plane_width=pw, plane_length=pl)

    # Exceeds MAX_RECTIFIED_SIDE_PX with auto_clamp_resolution=False -> raises RectificationError
    with pytest.raises(RectificationError):
        rectify_planar_image(canon, sol.H, plane_width=pw, plane_length=pl, pixels_per_unit=2000.0, auto_clamp_resolution=False)

    # auto_clamp_resolution=True clamps cleanly and discloses effective scale
    clamped = rectify_planar_image(
        canon,
        sol.H,
        plane_width=pw,
        plane_length=pl,
        pixels_per_unit=2000.0,
        auto_clamp_resolution=True,
        max_side_px=1000,
        max_pixels=1_000_000,
    )
    assert clamped.resolution_clamped is True
    assert clamped.requested_pixels_per_unit == 2000.0
    assert clamped.effective_pixels_per_unit < 2000.0
    assert clamped.output_width <= 1000 and clamped.output_height <= 1000
