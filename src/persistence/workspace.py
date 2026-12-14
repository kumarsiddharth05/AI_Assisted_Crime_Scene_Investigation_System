"""High-level investigation workspace coordinating SQLite, assets, integrity, and backups."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from src.persistence.assets import (
    AssetWriteResult,
    WorkspaceAssetManager,
    compute_sha256_file,
)
from src.persistence.database import DatabaseManager, utc_now_iso
from src.persistence.exceptions import (
    AssetIntegrityError,
    BackupError,
    DuplicateIdentifierError,
    RecordNotFoundError,
)


class InvestigationWorkspace:
    """Unified SQLite + managed-filesystem workspace for an investigation environment."""

    def __init__(self, workspace_root: Path | str) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        self.db = DatabaseManager(self.workspace_root / "investigation.db")
        self.assets = WorkspaceAssetManager(self.workspace_root)

    def __enter__(self) -> InvestigationWorkspace:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Deterministically close open database connections."""
        self.db.close()

    def create_case(
        self,
        case_id: str,
        title: str,
        *,
        case_type: str | None = None,
        description: str | None = None,
        location: str | None = None,
        investigator: str | None = None,
        incident_start: str | None = None,
        incident_end: str | None = None,
        rooms_covered: list[str] | None = None,
    ) -> dict[str, Any]:
        """Create a new isolated case record and initialize its managed directories."""
        self.assets.get_case_dir(case_id)
        now = utc_now_iso()
        rooms_json = json.dumps(list(rooms_covered or []), ensure_ascii=False)

        conn = self.db.connect()
        try:
            existing = conn.execute(
                "SELECT case_id FROM cases WHERE case_id = ?",
                (case_id,),
            ).fetchone()
            if existing is not None:
                raise DuplicateIdentifierError(f"Case '{case_id}' already exists.")

            with self.db.transaction(conn):
                conn.execute(
                    """
                    INSERT INTO cases (
                        case_id, title, case_type, description, location, investigator,
                        incident_start, incident_end, rooms_covered_json, status,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?)
                    """,
                    (
                        case_id,
                        title,
                        case_type,
                        description,
                        location,
                        investigator,
                        incident_start,
                        incident_end,
                        rooms_json,
                        now,
                        now,
                    ),
                )
        finally:
            self.db._release_connection(conn)

        self.assets.ensure_case_dirs(case_id)
        return self.get_case(case_id)

    def get_case(self, case_id: str) -> dict[str, Any]:
        """Retrieve a case record by case_id."""
        conn = self.db.connect()
        try:
            row = conn.execute("SELECT * FROM cases WHERE case_id = ?", (case_id,)).fetchone()
            if row is None:
                raise RecordNotFoundError(f"Case '{case_id}' not found.")
            return _row_to_case_dict(row)
        finally:
            self.db._release_connection(conn)

    def list_cases(self, include_archived: bool = True) -> list[dict[str, Any]]:
        """List all cases ordered by creation timestamp."""
        conn = self.db.connect()
        try:
            if include_archived:
                rows = conn.execute("SELECT * FROM cases ORDER BY created_at ASC, case_id ASC").fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM cases WHERE status != 'archived' ORDER BY created_at ASC, case_id ASC"
                ).fetchall()
            return [_row_to_case_dict(r) for r in rows]
        finally:
            self.db._release_connection(conn)

    def allocate_ref(self, case_id: str, counter_key: str, prefix: str, pad: int = 0) -> str:
        """Allocate a monotonic, never-reused ref inside a case transaction."""
        with self.db.transaction() as conn:
            return self.db.allocate_ref(conn, case_id, counter_key, prefix, pad=pad)

    def transactional_asset_write(
        self,
        case_id: str,
        subdir: str,
        filename: str,
        data: bytes,
        db_callback: Callable[[sqlite3.Connection, AssetWriteResult], Any],
        *,
        immutable: bool = False,
    ) -> tuple[AssetWriteResult, Any]:
        """Atomically write an asset and commit its DB metadata, rolling back both on failure."""
        asset_result = self.assets.write_asset(
            case_id,
            subdir,
            filename,
            data,
            immutable=immutable,
        )
        try:
            with self.db.transaction() as conn:
                callback_result = db_callback(conn, asset_result)
            return asset_result, callback_result
        except Exception:
            self.assets.delete_asset_if_exists(
                case_id,
                asset_result.relpath,
                allow_original_rollback=True,
            )
            raise

    def verify_workspace_integrity(self, *, raise_on_error: bool = False) -> dict[str, Any]:
        """Verify SQLite integrity, foreign keys, and every tracked photo/mask/preview asset."""
        db_report = self.db.verify_integrity()
        asset_failures: list[dict[str, str]] = []
        checked_assets = 0

        conn = self.db.connect()
        try:
            photo_rows = conn.execute(
                "SELECT case_id, photo_id, original_relpath, sha256 FROM photos"
            ).fetchall()
            for row in photo_rows:
                checked_assets += 1
                try:
                    self.assets.verify_asset(row["case_id"], row["original_relpath"], row["sha256"])
                except AssetIntegrityError as exc:
                    asset_failures.append(
                        {"type": "photo", "id": row["photo_id"], "case_id": row["case_id"], "error": str(exc)}
                    )

            mask_rows = conn.execute(
                "SELECT case_id, detection_id, mask_relpath, mask_sha256 FROM detections WHERE mask_relpath IS NOT NULL"
            ).fetchall()
            for row in mask_rows:
                checked_assets += 1
                rel = row["mask_relpath"]
                expected = row["mask_sha256"]
                try:
                    if not expected:
                        raise AssetIntegrityError(f"Missing mask_sha256 for detection '{row['detection_id']}'.")
                    self.assets.verify_asset(row["case_id"], rel, expected)
                except AssetIntegrityError as exc:
                    asset_failures.append(
                        {"type": "mask", "id": row["detection_id"], "case_id": row["case_id"], "error": str(exc)}
                    )

            preview_rows = conn.execute(
                "SELECT case_id, run_id, preview_relpath FROM detection_runs WHERE preview_relpath IS NOT NULL"
            ).fetchall()
            for row in preview_rows:
                checked_assets += 1
                target = self.assets.resolve_asset_path(row["case_id"], row["preview_relpath"])
                if not target.is_file():
                    asset_failures.append(
                        {
                            "type": "preview",
                            "id": row["run_id"],
                            "case_id": row["case_id"],
                            "error": f"Missing preview asset '{row['preview_relpath']}'",
                        }
                    )

            has_spatial_assets = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'spatial_assets'"
            ).fetchone()
            if has_spatial_assets is not None:
                spatial_rows = conn.execute(
                    "SELECT case_id, asset_id, relpath, sha256 FROM spatial_assets"
                ).fetchall()
                for row in spatial_rows:
                    checked_assets += 1
                    try:
                        self.assets.verify_asset(row["case_id"], row["relpath"], row["sha256"])
                    except AssetIntegrityError as exc:
                        asset_failures.append(
                            {
                                "type": "spatial_asset",
                                "id": row["asset_id"],
                                "case_id": row["case_id"],
                                "error": str(exc),
                            }
                        )

            has_report_revisions = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'report_revisions'"
            ).fetchone()
            if has_report_revisions is not None:
                report_rows = conn.execute(
                    "SELECT case_id, report_revision_id, pdf_relpath, pdf_sha256 FROM report_revisions WHERE status = 'completed'"
                ).fetchall()
                for row in report_rows:
                    checked_assets += 1
                    try:
                        self.assets.verify_asset(row["case_id"], row["pdf_relpath"], row["pdf_sha256"])
                    except AssetIntegrityError as exc:
                        asset_failures.append(
                            {
                                "type": "report_pdf",
                                "id": row["report_revision_id"],
                                "case_id": row["case_id"],
                                "error": str(exc),
                            }
                        )
        finally:
            self.db._release_connection(conn)

        ok = bool(db_report["ok"]) and len(asset_failures) == 0
        report = {
            "ok": ok,
            "database": db_report,
            "checked_assets": checked_assets,
            "asset_failures": asset_failures,
        }
        if raise_on_error and not ok:
            raise AssetIntegrityError(
                f"Workspace integrity verification failed: {len(asset_failures)} asset failure(s), "
                f"db_ok={db_report['ok']}."
            )
        return report

    def create_backup(self, backup_dir: Path | str) -> Path:
        """Create a consistent hot SQLite backup + asset copy with SHA-256 manifest."""
        target_dir = Path(backup_dir).resolve()
        target_dir.mkdir(parents=True, exist_ok=True)
        db_backup_path = target_dir / "investigation.db"

        src_conn = self.db.connect()
        dst_conn: sqlite3.Connection | None = None
        try:
            dst_conn = sqlite3.connect(str(db_backup_path))
            src_conn.backup(dst_conn)
        except sqlite3.Error as exc:
            raise BackupError(f"Failed to create SQLite hot backup: {exc}") from exc
        finally:
            if dst_conn is not None:
                dst_conn.close()
            self.db._release_connection(src_conn)

        cases_src = self.assets.cases_root
        cases_dst = target_dir / "cases"
        if cases_dst.exists():
            shutil.rmtree(cases_dst)
        if cases_src.is_dir():
            shutil.copytree(cases_src, cases_dst)
        else:
            cases_dst.mkdir(parents=True, exist_ok=True)

        files_manifest: dict[str, str] = {
            "investigation.db": compute_sha256_file(db_backup_path),
        }
        for file_path in sorted(cases_dst.rglob("*")):
            if file_path.is_file():
                rel = file_path.relative_to(target_dir).as_posix()
                files_manifest[rel] = compute_sha256_file(file_path)

        manifest = {
            "manifest_version": "1.0",
            "created_at": utc_now_iso(),
            "schema_version": self.db.schema_version(),
            "files": files_manifest,
        }
        manifest_path = target_dir / "backup_manifest.json"
        _atomic_write_text(manifest_path, json.dumps(manifest, indent=2, sort_keys=True))
        return target_dir

    @classmethod
    def restore_backup(
        cls,
        backup_dir: Path | str,
        target_workspace_root: Path | str,
    ) -> InvestigationWorkspace:
        """Validate backup_manifest.json SHA-256 hashes and restore a workspace."""
        src_dir = Path(backup_dir).resolve()
        manifest_path = src_dir / "backup_manifest.json"
        if not manifest_path.is_file():
            raise BackupError(f"Missing backup_manifest.json in '{src_dir}'.")

        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise BackupError(f"Invalid backup_manifest.json: {exc}") from exc

        files = manifest.get("files")
        if not isinstance(files, dict) or "investigation.db" not in files:
            raise BackupError("backup_manifest.json missing required 'files' or 'investigation.db' entry.")

        for rel, expected_sha in files.items():
            candidate = (src_dir / rel).resolve()
            try:
                candidate.relative_to(src_dir)
            except ValueError as exc:
                raise BackupError(f"Unsafe path in backup manifest: {rel!r}") from exc
            if not candidate.is_file():
                raise BackupError(f"Missing backed-up file: '{rel}'.")
            actual_sha = compute_sha256_file(candidate)
            if actual_sha != expected_sha:
                raise BackupError(
                    f"Backup integrity mismatch for '{rel}': expected {expected_sha}, actual {actual_sha}."
                )

        dst_root = Path(target_workspace_root).resolve()
        dst_root.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_dir / "investigation.db", dst_root / "investigation.db")

        dst_cases = dst_root / "cases"
        if dst_cases.exists():
            shutil.rmtree(dst_cases)
        src_cases = src_dir / "cases"
        if src_cases.is_dir():
            shutil.copytree(src_cases, dst_cases)
        else:
            dst_cases.mkdir(parents=True, exist_ok=True)

        ws = cls(dst_root)
        ws.verify_workspace_integrity(raise_on_error=True)
        return ws


def _row_to_case_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "case_id": row["case_id"],
        "title": row["title"],
        "case_type": row["case_type"],
        "description": row["description"],
        "location": row["location"],
        "investigator": row["investigator"],
        "incident_start": row["incident_start"],
        "incident_end": row["incident_end"],
        "rooms_covered": json.loads(row["rooms_covered_json"]),
        "status": row["status"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def _atomic_write_text(target: Path, content: str) -> None:
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            delete=False,
        ) as f:
            tmp_path = Path(f.name)
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target)
    except Exception as exc:
        if tmp_path is not None and tmp_path.is_file():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise BackupError(f"Failed to write '{target}': {exc}") from exc
