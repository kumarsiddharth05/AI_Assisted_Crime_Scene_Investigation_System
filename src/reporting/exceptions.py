"""Custom exception hierarchy for Module 6 (Forensic PDF Report Generation)."""

from __future__ import annotations


class ReportingError(Exception):
    """Base exception for all Module 6 reporting errors."""


class ReportConfigurationError(ReportingError):
    """Raised when report generation configuration is invalid."""


class ReportCollectionError(ReportingError):
    """Raised when read-only collection from upstream SQLite/assets fails."""


class ReportRenderError(ReportingError):
    """Raised when ReportLab PDF rendering fails."""


class ReportPersistenceError(ReportingError):
    """Raised when report artifact metadata persistence fails."""


class ReportIntegrityError(ReportingError):
    """Raised when generated or persisted report SHA-256 integrity checks fail."""
