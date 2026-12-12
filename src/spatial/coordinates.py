"""Canonical coordinate types, pixel-edge/center conversions, and EXIF-safe image loading."""

from __future__ import annotations

import hashlib
import io
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from src.spatial.config import PLANE_UNITS
from src.spatial.exceptions import CoordinateError


def _require_finite(value: float, name: str) -> float:
    val = float(value)
    if not math.isfinite(val):
        raise CoordinateError(f"{name} must be finite, got {value!r}")
    return val


@dataclass(frozen=True)
class CanonicalImagePoint:
    """Continuous 0-based edge coordinate in display-oriented canonical image space: [0, W] x [0, H]."""

    u: float
    v: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "u", _require_finite(self.u, "u"))
        object.__setattr__(self, "v", _require_finite(self.v, "v"))


@dataclass(frozen=True)
class PlanePoint:
    """2D planar coordinate on the calibrated floor/wall surface."""

    x: float
    y: float
    unit: str = "meters"

    def __post_init__(self) -> None:
        object.__setattr__(self, "x", _require_finite(self.x, "x"))
        object.__setattr__(self, "y", _require_finite(self.y, "y"))
        if self.unit not in PLANE_UNITS:
            raise CoordinateError(f"unit must be one of {PLANE_UNITS}, got {self.unit!r}")


@dataclass(frozen=True)
class RasterPoint:
    """Continuous coordinate in a rectified output raster image."""

    col: float
    row: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "col", _require_finite(self.col, "col"))
        object.__setattr__(self, "row", _require_finite(self.row, "row"))


@dataclass(frozen=True)
class Correspondence:
    """Explicit image-to-plane calibration correspondence or independent checkpoint."""

    image_point: CanonicalImagePoint
    plane_point: PlanePoint
    label: str = ""


@dataclass(frozen=True)
class CanonicalImage:
    """EXIF-transposed RGB uint8 image in canonical display orientation."""

    rgb: np.ndarray
    width: int
    height: int
    raw_width: int
    raw_height: int
    exif_orientation: int
    source_sha256: str


def pixel_index_to_canonical_center(col: int, row: int) -> CanonicalImagePoint:
    """Convert 0-based integer pixel indices (col, row) to pixel-center canonical coordinates (col+0.5, row+0.5)."""
    if isinstance(col, bool) or not isinstance(col, int) or isinstance(row, bool) or not isinstance(row, int):
        raise CoordinateError(f"Pixel indices must be integers, got ({col!r}, {row!r})")
    if col < 0 or row < 0:
        raise CoordinateError(f"Pixel indices must be non-negative, got ({col}, {row})")
    return CanonicalImagePoint(u=float(col) + 0.5, v=float(row) + 0.5)


def canonical_to_pixel_index(pt: CanonicalImagePoint, width: int, height: int) -> tuple[int, int]:
    """Convert a canonical image point to 0-based integer pixel indices (floor(u), floor(v)) with bounds check."""
    if width <= 0 or height <= 0:
        raise CoordinateError(f"Image dimensions must be positive, got {width}x{height}")
    if pt.u < 0.0 or pt.v < 0.0 or pt.u >= float(width) or pt.v >= float(height):
        raise CoordinateError(
            f"Canonical point ({pt.u}, {pt.v}) is outside pixel-index bounds [0, {width}) x [0, {height})"
        )
    return int(math.floor(pt.u)), int(math.floor(pt.v))


def build_rectangular_plane_corners(
    width: float,
    length: float,
    *,
    unit: str = "meters",
) -> tuple[PlanePoint, PlanePoint, PlanePoint, PlanePoint]:
    """Return ordered rectangular plane corners: TL=(0,0), TR=(W,0), BR=(W,L), BL=(0,L)."""
    w = _require_finite(width, "width")
    l = _require_finite(length, "length")
    if w <= 0.0 or l <= 0.0:
        raise CoordinateError(f"Rectangular plane dimensions must be positive, got {w}x{l}")
    if unit not in PLANE_UNITS:
        raise CoordinateError(f"unit must be one of {PLANE_UNITS}, got {unit!r}")
    return (
        PlanePoint(0.0, 0.0, unit=unit),
        PlanePoint(w, 0.0, unit=unit),
        PlanePoint(w, l, unit=unit),
        PlanePoint(0.0, l, unit=unit),
    )


def load_canonical_image(source: Path | str | bytes) -> CanonicalImage:
    """Decode image bytes/path via PIL + ImageOps.exif_transpose into RGB uint8 without double-rotating."""
    if isinstance(source, (Path, str)):
        p = Path(source)
        if not p.is_file():
            raise CoordinateError(f"Image file not found: {source}")
        raw_bytes = p.read_bytes()
    elif isinstance(source, (bytes, bytearray)):
        raw_bytes = bytes(source)
    else:
        raise CoordinateError(f"Unsupported image source type: {type(source).__name__}")

    if not raw_bytes:
        raise CoordinateError("Image payload is empty (0 bytes)")

    source_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            raw_width, raw_height = img.size
            exif = img.getexif()
            tag = exif.get(0x0112)
            exif_orientation = int(tag) if isinstance(tag, int) and 1 <= tag <= 8 else 1
            transposed = ImageOps.exif_transpose(img)
            if transposed.mode != "RGB":
                transposed = transposed.convert("RGB")
            rgb = np.asarray(transposed, dtype=np.uint8).copy()
    except CoordinateError:
        raise
    except Exception as exc:
        raise CoordinateError(f"Failed to decode canonical image: {exc}") from exc

    height, width = int(rgb.shape[0]), int(rgb.shape[1])
    if width <= 0 or height <= 0:
        raise CoordinateError(f"Decoded image has invalid dimensions: {width}x{height}")

    return CanonicalImage(
        rgb=rgb,
        width=width,
        height=height,
        raw_width=int(raw_width),
        raw_height=int(raw_height),
        exif_orientation=exif_orientation,
        source_sha256=source_sha256,
    )
