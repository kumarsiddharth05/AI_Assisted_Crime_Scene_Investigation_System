"""Exception hierarchy for Phase C5 Deterministic Timeline module."""

from __future__ import annotations


class TimelineError(Exception):
    """Base exception for all Timeline operations."""


class TemporalParseError(TimelineError):
    """Raised when a temporal expression is explicitly malformed."""


class TimelineValidationError(TimelineError):
    """Raised on invalid timeline event or status validation."""
