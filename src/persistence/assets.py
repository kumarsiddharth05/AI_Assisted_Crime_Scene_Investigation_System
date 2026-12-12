"""Managed filesystem asset storage with SHA-256 integrity and path-traversal guards."""

from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from src.persistence.exceptions import AssetIntegrityError, PathSecurityError

CASE_ASSET_SUBDIRS: tuple[str, ...] = (
    "photos/originals",
    "masks",
    "previews",
    "inference",
    "spatial",
    "spatial/rectified",
    "spatial/overlays",
    "spatial/exports",
    "reports",
)


@dataclass(frozen=True)
class AssetWriteResult:
    """Metadata returned after atomically writing an asset to the managed workspace."""

    relpath: str
    full_path: Path
    sha256: str
    size_bytes: int


def compute_sha256_bytes(data: bytes) -> str:
    """Compute hex SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def compute_sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file on disk."""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


class WorkspaceAssetManager:
    """Manages case-scoped binary assets under workspace/cases/<case_id>/."""

    def __init__(self, workspace_root: Path | str) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.cases_root = (self.workspace_root / "cases").resolve()

    def _validate_identifier(self, value: str, field_name: str = "case_id") -> str:
        if not isinstance(value, str) or not value.strip():
            raise PathSecurityError(f"{field_name} must be a non-empty string.")
        cleaned = value.strip()
        if "\x00" in cleaned or "/" in cleaned or "\\" in cleaned or ":" in cleaned or ".." in cleaned:
            raise PathSecurityError(f"Unsafe characters in {field_name}: {value!r}")
        return cleaned

    def _validate_relpath(self, relpath: str) -> str:
        if not isinstance(relpath, str) or not relpath.strip():
            raise PathSecurityError("Relative asset path must be a non-empty string.")
        if "\x00" in relpath:
            raise PathSecurityError("Null byte detected in asset path.")
        norm = relpath.strip().replace("\\", "/")
        if norm.startswith("/") or ":" in norm:
            raise PathSecurityError(f"Absolute paths or drive prefixes are forbidden: {relpath!r}")
        parts = [p for p in norm.split("/") if p]
        if not parts or any(p in (".", "..") for p in parts):
            raise PathSecurityError(f"Path traversal segment detected in asset path: {relpath!r}")
        return "/".join(parts)

    def get_case_dir(self, case_id: str) -> Path:
        """Resolve and validate the managed directory for a case."""
        safe_case = self._validate_identifier(case_id, "case_id")
        case_dir = (self.cases_root / safe_case).resolve()
        try:
            case_dir.relative_to(self.cases_root)
        except ValueError as exc:
            raise PathSecurityError(f"Case path escaped workspace cases root: {case_id!r}") from exc
        return case_dir

    def ensure_case_dirs(self, case_id: str) -> Path:
        """Create standard asset subdirectories for a case."""
        case_dir = self.get_case_dir(case_id)
        for sub in CASE_ASSET_SUBDIRS:
            (case_dir / sub).mkdir(parents=True, exist_ok=True)
        return case_dir

    def resolve_asset_path(self, case_id: str, relpath: str) -> Path:
        """Resolve a case-relative path strictly within the case directory."""
        case_dir = self.get_case_dir(case_id)
        safe_rel = self._validate_relpath(relpath)
        target = (case_dir / safe_rel).resolve()
        try:
            target.relative_to(case_dir)
        except ValueError as exc:
            raise PathSecurityError(
                f"Resolved asset path '{target}' escapes case directory '{case_dir}'."
            ) from exc
        return target

    def write_asset(
        self,
        case_id: str,
        subdir: str,
        filename: str,
        data: bytes,
        *,
        immutable: bool = False,
    ) -> AssetWriteResult:
        """Atomically write binary data under a case subdirectory."""
        safe_subdir = self._validate_relpath(subdir)
        safe_name = self._validate_identifier(filename, "filename")
        relpath = f"{safe_subdir}/{safe_name}"
        target = self.resolve_asset_path(case_id, relpath)

        if immutable and target.exists():
            raise AssetIntegrityError(
                f"Refusing to overwrite immutable asset '{relpath}' in case '{case_id}'."
            )

        target.parent.mkdir(parents=True, exist_ok=True)
        digest = compute_sha256_bytes(data)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=target.parent,
                delete=False,
            ) as tmp:
                tmp_path = Path(tmp.name)
                tmp.write(data)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp_path, target)
        except Exception as exc:
            if tmp_path is not None and tmp_path.is_file():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise AssetIntegrityError(f"Failed atomic write for '{relpath}': {exc}") from exc

        return AssetWriteResult(
            relpath=relpath,
            full_path=target,
            sha256=digest,
            size_bytes=len(data),
        )

    def verify_asset(self, case_id: str, relpath: str, expected_sha256: str) -> bool:
        """Verify an asset exists on disk and matches expected SHA-256."""
        target = self.resolve_asset_path(case_id, relpath)
        if not target.is_file():
            raise AssetIntegrityError(
                f"Missing asset '{relpath}' in case '{case_id}'."
            )
        actual = compute_sha256_file(target)
        if actual != expected_sha256:
            raise AssetIntegrityError(
                f"SHA-256 mismatch for asset '{relpath}' in case '{case_id}': "
                f"expected {expected_sha256}, actual {actual}."
            )
        return True

    def delete_asset_if_exists(
        self,
        case_id: str,
        relpath: str,
        *,
        allow_original_rollback: bool = False,
    ) -> bool:
        """Delete an asset if present, protecting photos/originals unless rolling back."""
        safe_rel = self._validate_relpath(relpath)
        if safe_rel.startswith("photos/originals/") and not allow_original_rollback:
            raise AssetIntegrityError(
                f"Refusing to delete immutable original photograph '{safe_rel}'."
            )
        target = self.resolve_asset_path(case_id, safe_rel)
        if target.is_file():
            target.unlink()
            return True
        return False
