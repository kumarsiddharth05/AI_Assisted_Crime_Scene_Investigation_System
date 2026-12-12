"""Exception hierarchy for the shared persistence layer."""

from __future__ import annotations


class PersistenceError(Exception):
    """Base exception for all shared persistence and workspace errors."""


class DatabaseError(PersistenceError):
    """Raised on SQLite connection, query, or transaction failures."""


class MigrationError(PersistenceError):
    """Raised when schema migration fails or applied migration checksums mismatch."""


class IntegrityViolationError(PersistenceError):
    """Raised when SQLite foreign key, CHECK, or UNIQUE constraints are violated."""


class CrossCaseReferenceError(IntegrityViolationError):
    """Raised when an operation attempts to link records across different cases."""


class RecordNotFoundError(PersistenceError):
    """Raised when a requested case or entity record does not exist."""


class DuplicateIdentifierError(IntegrityViolationError):
    """Raised when attempting to create a record with an already-existing identifier."""


class AssetIntegrityError(PersistenceError):
    """Raised on missing, corrupted, hash-mismatched, or immutable-overwrite asset errors."""


class PathSecurityError(PersistenceError):
    """Raised on path traversal, absolute paths, drive prefixes, or null-byte violations."""


class BackupError(PersistenceError):
    """Raised when backup creation, manifest verification, or restoration fails."""
