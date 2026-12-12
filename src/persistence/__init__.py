"""Shared SQLite + managed-filesystem persistence layer (Phase C1)."""

from src.persistence.assets import (
    CASE_ASSET_SUBDIRS,
    AssetWriteResult,
    WorkspaceAssetManager,
    compute_sha256_bytes,
    compute_sha256_file,
)
from src.persistence.database import DatabaseManager, utc_now_iso
from src.persistence.exceptions import (
    AssetIntegrityError,
    BackupError,
    CrossCaseReferenceError,
    DatabaseError,
    DuplicateIdentifierError,
    IntegrityViolationError,
    MigrationError,
    PathSecurityError,
    PersistenceError,
    RecordNotFoundError,
)
from src.persistence.migrations import (
    CORE_MIGRATIONS,
    Migration,
    compute_migration_checksum,
)
from src.persistence.workspace import InvestigationWorkspace

__all__ = [
    "CASE_ASSET_SUBDIRS",
    "AssetWriteResult",
    "WorkspaceAssetManager",
    "compute_sha256_bytes",
    "compute_sha256_file",
    "DatabaseManager",
    "utc_now_iso",
    "PersistenceError",
    "DatabaseError",
    "MigrationError",
    "IntegrityViolationError",
    "CrossCaseReferenceError",
    "RecordNotFoundError",
    "DuplicateIdentifierError",
    "AssetIntegrityError",
    "PathSecurityError",
    "BackupError",
    "CORE_MIGRATIONS",
    "Migration",
    "compute_migration_checksum",
    "InvestigationWorkspace",
]
