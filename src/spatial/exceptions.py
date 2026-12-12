"""Structured domain exceptions for Module 3 (OpenCV Planar Spatial Mapping)."""

from __future__ import annotations


class SpatialError(Exception):
    """Base exception for all Module 3 spatial mapping errors."""


class CoordinateError(SpatialError):
    """Raised when image, raster, or planar coordinates are invalid or out of bounds."""


class CalibrationValidationError(SpatialError):
    """Raised when planar calibration correspondences or dimensions fail validation."""


class HomographyStabilityError(SpatialError):
    """Raised when a homography is singular, ill-conditioned, or crosses a projective horizon."""


class RectificationError(SpatialError):
    """Raised when perspective rectification parameters or output dimensions are unsafe/invalid."""


class SpatialPersistenceError(SpatialError):
    """Raised when spatial database persistence or lookup fails."""


class SpatialIntegrityError(SpatialError):
    """Raised when spatial asset or source photo integrity verification fails."""


class RevisionConflictError(SpatialError):
    """Raised when attempting to mutate an immutable confirmed revision or invalid state transition."""
