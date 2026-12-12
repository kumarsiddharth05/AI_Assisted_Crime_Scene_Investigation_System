"""SQLite + managed-filesystem drop-in store for frozen YoloDetectionService (Phase C4)."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from src.persistence.database import utc_now_iso
from src.persistence.exceptions import (
    AssetIntegrityError,
    PathSecurityError,
    RecordNotFoundError as PersistenceRecordNotFoundError,
)
from src.persistence.workspace import InvestigationWorkspace
from src.yolo.exceptions import (
    IntegrityError,
    InvalidPhotoError,
    InvalidTransitionError,
    RecordNotFoundError,
    StorageError,
)
from src.yolo.models import (
    DetectionCandidate,
    DetectionRun,
    EvidenceEvent,
    EvidenceRecord,
    PhotoRecord,
    ReviewEvent,
)
from src.yolo.store import YoloCaseStore


def _scoped_pk(case_id: str, local_id: str) -> str:
    return f"{case_id}::{local_id}"


def _unscope_pk(scoped_id: str) -> str:
    return scoped_id.split("::", 1)[1] if "::" in scoped_id else scoped_id


class SQLiteYoloStore:
    """Drop-in SQLite + WorkspaceAssetManager store compatible with frozen YoloDetectionService."""

    def __init__(
        self,
        workspace: InvestigationWorkspace,
        max_file_size_bytes: int = 50 * 1024 * 1024,
    ) -> None:
        self.workspace = workspace
        self.max_file_size_bytes = max_file_size_bytes
        self._header_inspector = YoloCaseStore(base_dir=workspace.assets.cases_root)
        self._staged_run_artifacts: dict[tuple[str, str], list[str]] = {}

    def _cleanup_new_relpaths(self, case_id: str, relpaths: list[str]) -> None:
        """Delete only newly created asset files in reverse order; never touch pre-existing files."""
        for rel in reversed(relpaths):
            try:
                target = self.workspace.assets.resolve_asset_path(case_id, rel)
                target.unlink(missing_ok=True)
            except Exception:
                pass

    def _write_tracked_asset(
        self,
        case_id: str,
        subdir: str,
        filename: str,
        data: bytes,
        tracked_new: list[str],
        *,
        immutable: bool = False,
    ) -> Any:
        rel_candidate = f"{subdir.strip('/')}/{filename}" if subdir.strip("/") else filename
        target = self.workspace.assets.resolve_asset_path(case_id, rel_candidate)
        existed = target.exists()
        res = self.workspace.assets.write_asset(
            case_id, subdir, filename, data, immutable=immutable
        )
        if not existed:
            tracked_new.append(res.relpath)
        return res

    # ------------------------------------------------------------------
    # Validation & Case Directory Helpers
    # ------------------------------------------------------------------

    def _validate_safe_name(self, name: str, field_name: str = "identifier") -> str:
        if not name or not isinstance(name, str) or not name.strip():
            raise IntegrityError(f"{field_name} must be a non-empty string")
        cleaned = name.strip()
        if any(c in cleaned for c in ("/", "\\", "\0", ":")) or ".." in cleaned:
            raise IntegrityError(
                f"Path traversal or invalid characters detected in {field_name}: '{name}'"
            )
        return cleaned

    def _require_case(self, case_id: str) -> None:
        self._validate_safe_name(case_id, "case_id")
        try:
            self.workspace.get_case(case_id)
        except PersistenceRecordNotFoundError as exc:
            raise RecordNotFoundError(f"Case '{case_id}' not found in workspace.") from exc

    def _get_case_dir(self, case_id: str) -> Path:
        self._require_case(case_id)
        try:
            return self.workspace.assets.ensure_case_dirs(case_id)
        except PathSecurityError as exc:
            raise IntegrityError(str(exc)) from exc

    # ------------------------------------------------------------------
    # Internal Compatibility Shims (Zero Competing JSON State Files)
    # ------------------------------------------------------------------

    def _load_module_state(self, case_id: str) -> dict[str, Any]:
        self._require_case(case_id)
        return {"case_id": case_id}

    def _save_module_state(self, case_id: str, state: dict[str, Any]) -> None:
        self._require_case(case_id)

    def _allocate_review_event_id(self, state: dict[str, Any]) -> str:
        case_id = str(state["case_id"])
        return self.workspace.allocate_ref(case_id, "review_event", "REV", pad=3)

    def _allocate_evidence_event_id(self, state: dict[str, Any]) -> str:
        case_id = str(state["case_id"])
        return self.workspace.allocate_ref(case_id, "evidence_event", "EVD", pad=3)

    def _read_json(self, file_path: Path, default: Any = None) -> Any:
        if file_path.name == "records.json" and file_path.parent.name == "evidence":
            case_id = file_path.parent.parent.name
            return [e.to_dict() for e in self.list_evidence(case_id)]
        if not file_path.is_file():
            return default
        try:
            return json.loads(file_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise StorageError(f"Failed to read JSON '{file_path}': {exc}") from exc

    def _atomic_write_json(self, file_path: Path, data: Any) -> None:
        if file_path.name == "records.json" and file_path.parent.name == "evidence":
            case_id = file_path.parent.parent.name
            self._require_case(case_id)
            if isinstance(data, list):
                with self.workspace.db.transaction() as conn:
                    for item in data:
                        ev = EvidenceRecord.from_dict(item)
                        self._upsert_evidence_conn(conn, case_id, ev)
            return

        file_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_file: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=file_path.parent, delete=False
            ) as f:
                tmp_file = Path(f.name)
                json.dump(data, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_file, file_path)
        except Exception as exc:
            if tmp_file and tmp_file.is_file():
                try:
                    tmp_file.unlink()
                except OSError:
                    pass
            raise StorageError(f"Failed atomic JSON write '{file_path}': {exc}") from exc

    # ------------------------------------------------------------------
    # Monotonic SQLite ID Counters
    # ------------------------------------------------------------------

    def allocate_photo_id(self, case_id: str) -> str:
        self._require_case(case_id)
        return self.workspace.allocate_ref(case_id, "photo", "P")

    def allocate_detection_ref(self, case_id: str, photo_id: str) -> tuple[str, str]:
        self._require_case(case_id)
        safe_photo = self._validate_safe_name(photo_id, "photo_id")
        det_id = self.workspace.allocate_ref(case_id, f"det:{safe_photo}", "d")
        return det_id, f"photos.{safe_photo}.{det_id}"

    def allocate_run_id(self, case_id: str) -> str:
        self._require_case(case_id)
        return self.workspace.allocate_ref(case_id, "detection_run", "RUN", pad=3)

    def allocate_evidence_id(self, case_id: str) -> tuple[str, str]:
        self._require_case(case_id)
        ev_id = self.workspace.allocate_ref(case_id, "evidence", "E")
        return ev_id, f"evidence.{ev_id}"

    # ------------------------------------------------------------------
    # Photos
    # ------------------------------------------------------------------

    def ingest_photo(
        self,
        case_id: str,
        image_bytes: bytes | None = None,
        source_path: Path | str | None = None,
        source_filename: str | None = None,
        ingested_by: str = "investigator",
        room: str | None = None,
        allow_duplicate_bytes: bool = False,
    ) -> PhotoRecord:
        self._require_case(case_id)
        self.workspace.assets.ensure_case_dirs(case_id)

        if image_bytes is None:
            if source_path is None:
                raise InvalidPhotoError("Either image_bytes or source_path must be provided")
            src_p = Path(source_path)
            if not src_p.is_file():
                raise InvalidPhotoError(f"Source photo file not found: {source_path}")
            try:
                raw_bytes = src_p.read_bytes()
            except Exception as exc:
                raise InvalidPhotoError(f"Failed to read source photo: {exc}") from exc
            if source_filename is None:
                source_filename = src_p.name
        else:
            raw_bytes = image_bytes

        if not raw_bytes:
            raise InvalidPhotoError("Photo data is empty (0 bytes)")
        if len(raw_bytes) > self.max_file_size_bytes:
            raise InvalidPhotoError(
                f"Photo size {len(raw_bytes)} bytes exceeds maximum {self.max_file_size_bytes} bytes"
            )

        img_format, width, height = self._header_inspector._inspect_image_header(raw_bytes)
        sha256_hash = hashlib.sha256(raw_bytes).hexdigest()

        conn = self.workspace.db.connect()
        try:
            dup = conn.execute(
                "SELECT ref FROM photos WHERE case_id = ? AND sha256 = ?",
                (case_id, sha256_hash),
            ).fetchone()
        finally:
            self.workspace.db._release_connection(conn)

        if dup is not None and not allow_duplicate_bytes:
            raise IntegrityError(
                f"Photo with identical SHA-256 already exists in case '{case_id}': {dup['ref']}"
            )

        photo_id = self.allocate_photo_id(case_id)
        ext = ".jpg" if img_format == "jpeg" else f".{img_format}"
        target_filename = f"{photo_id}_original{ext}"
        clean_filename = self._validate_safe_name(source_filename or target_filename, "source_filename")

        from src.yolo.preview import read_exif_orientation

        exif_orientation = read_exif_orientation(raw_bytes)
        now_iso = datetime.now(timezone.utc).isoformat()
        view_meta = json.dumps(
            {
                "file_size_bytes": len(raw_bytes),
                "image_format": img_format,
                "source_filename": clean_filename,
                "ingested_by": ingested_by,
            },
            ensure_ascii=False,
        )

        def _insert_photo(db_conn: sqlite3.Connection, asset_res: Any) -> PhotoRecord:
            db_conn.execute(
                """
                INSERT INTO photos (
                    photo_id, case_id, ref, original_relpath, sha256,
                    width, height, exif_orientation, room, view, captured_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
                """,
                (
                    _scoped_pk(case_id, photo_id),
                    case_id,
                    f"photos.{photo_id}",
                    asset_res.relpath,
                    sha256_hash,
                    width,
                    height,
                    exif_orientation,
                    room,
                    view_meta,
                    now_iso,
                ),
            )
            return PhotoRecord(
                photo_id=photo_id,
                ref=f"photos.{photo_id}",
                case_id=case_id,
                original_path=asset_res.relpath,
                sha256=sha256_hash,
                width=width,
                height=height,
                file_size_bytes=len(raw_bytes),
                image_format=img_format,
                source_filename=clean_filename,
                ingested_at=now_iso,
                ingested_by=ingested_by,
                room=room,
                exif_orientation=exif_orientation,
            )

        try:
            _, record = self.workspace.transactional_asset_write(
                case_id,
                "photos/originals",
                target_filename,
                raw_bytes,
                _insert_photo,
                immutable=True,
            )
            return record
        except AssetIntegrityError as exc:
            raise IntegrityError(str(exc)) from exc

    def verify_photo_integrity(self, case_id: str, photo_id: str) -> bool:
        photo = self.get_photo(case_id, photo_id)
        try:
            return self.workspace.assets.verify_asset(case_id, photo.original_path, photo.sha256)
        except (AssetIntegrityError, PathSecurityError, OSError):
            return False

    def get_photo(self, case_id: str, photo_id: str) -> PhotoRecord:
        self._require_case(case_id)
        safe_photo = self._validate_safe_name(photo_id, "photo_id")
        conn = self.workspace.db.connect()
        try:
            row = conn.execute(
                "SELECT * FROM photos WHERE case_id = ? AND (photo_id = ? OR ref = ?)",
                (case_id, _scoped_pk(case_id, safe_photo), safe_photo),
            ).fetchone()
            if row is None:
                raise RecordNotFoundError(f"Photo '{photo_id}' not found in case '{case_id}'")
            return self._row_to_photo(row)
        finally:
            self.workspace.db._release_connection(conn)

    def list_photos(self, case_id: str) -> list[PhotoRecord]:
        self._require_case(case_id)
        conn = self.workspace.db.connect()
        try:
            rows = conn.execute(
                "SELECT * FROM photos WHERE case_id = ? ORDER BY created_at ASC, ref ASC",
                (case_id,),
            ).fetchall()
            return [self._row_to_photo(r) for r in rows]
        finally:
            self.workspace.db._release_connection(conn)

    # ------------------------------------------------------------------
    # Detection Runs & SAM 3 Artifacts
    # ------------------------------------------------------------------

    def save_detection_run(self, case_id: str, run: DetectionRun) -> None:
        self._require_case(case_id)
        case_dir = self._get_case_dir(case_id)
        preview_relpath: str | None = None
        if run.preview_path:
            p = Path(run.preview_path)
            if p.is_absolute():
                try:
                    preview_relpath = p.resolve().relative_to(case_dir.resolve()).as_posix()
                except ValueError:
                    preview_relpath = run.preview_path
            else:
                preview_relpath = run.preview_path.replace("\\", "/")

        config_json = json.dumps(run.to_dict(), ensure_ascii=False)
        scoped_run = _scoped_pk(case_id, run.run_id)
        scoped_photo = _scoped_pk(case_id, run.photo_id)

        try:
            with self.workspace.db.transaction(immediate=True) as conn:
                conn.execute(
                    """
                    INSERT INTO detection_runs (
                        run_id, case_id, photo_id, backend_type, model_name, status,
                        preview_relpath, request_id, config_json, created_at, completed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(run_id) DO UPDATE SET
                        status = excluded.status,
                        preview_relpath = excluded.preview_relpath,
                        request_id = excluded.request_id,
                        config_json = excluded.config_json,
                        completed_at = excluded.completed_at
                    """,
                    (
                        scoped_run,
                        case_id,
                        scoped_photo,
                        run.backend_type,
                        run.model_name,
                        run.status,
                        preview_relpath,
                        run.request_id,
                        config_json,
                        run.executed_at,
                        run.executed_at,
                    ),
                )
        except Exception:
            staged = self._staged_run_artifacts.pop((case_id, run.run_id), [])
            if staged:
                self._cleanup_new_relpaths(case_id, staged)
                try:
                    with self.workspace.db.transaction(immediate=True) as cleanup_conn:
                        cleanup_conn.execute(
                            "DELETE FROM detections WHERE case_id = ? AND run_id = ?",
                            (case_id, scoped_run),
                        )
                        cleanup_conn.execute(
                            "DELETE FROM detection_runs WHERE case_id = ? AND run_id = ? AND status = 'running'",
                            (case_id, scoped_run),
                        )
                except Exception:
                    pass
            raise
        else:
            self._staged_run_artifacts.pop((case_id, run.run_id), None)

    def list_detection_runs(self, case_id: str) -> list[DetectionRun]:
        self._require_case(case_id)
        conn = self.workspace.db.connect()
        try:
            rows = conn.execute(
                "SELECT config_json FROM detection_runs WHERE case_id = ? ORDER BY rowid ASC",
                (case_id,),
            ).fetchall()
            return [DetectionRun.from_dict(json.loads(r["config_json"])) for r in rows]
        finally:
            self.workspace.db._release_connection(conn)

    def find_run_by_request_id(
        self,
        case_id: str,
        photo_id: str,
        request_id: str,
    ) -> DetectionRun | None:
        self._require_case(case_id)
        conn = self.workspace.db.connect()
        try:
            row = conn.execute(
                """
                SELECT config_json FROM detection_runs
                WHERE case_id = ? AND photo_id = ? AND request_id = ? AND status = 'completed'
                ORDER BY rowid DESC LIMIT 1
                """,
                (case_id, _scoped_pk(case_id, photo_id), request_id),
            ).fetchone()
            return DetectionRun.from_dict(json.loads(row["config_json"])) if row is not None else None
        finally:
            self.workspace.db._release_connection(conn)

    def save_sam3_inference_artifacts(
        self,
        case_id: str,
        run_id: str,
        configuration: dict[str, Any],
        raw_predictions: list[dict[str, Any]],
        processed_predictions: dict[str, Any],
        mask_sources: dict[str, tuple[Path, str, int]],
    ) -> tuple[str, dict[str, dict[str, Any]]]:
        self._require_case(case_id)
        safe_run = self._validate_safe_name(run_id, "run_id")
        rel_inf_dir = f"inference/{safe_run}"
        rel_masks_dir = f"{rel_inf_dir}/masks"

        newly_written: list[str] = []
        stored_masks: dict[str, dict[str, Any]] = {}
        try:
            self._write_tracked_asset(
                case_id,
                rel_inf_dir,
                "configuration.json",
                json.dumps(configuration, indent=2).encode("utf-8"),
                newly_written,
            )
            self._write_tracked_asset(
                case_id,
                rel_inf_dir,
                "raw_predictions.json",
                json.dumps(raw_predictions, indent=2).encode("utf-8"),
                newly_written,
            )
            self._write_tracked_asset(
                case_id,
                rel_inf_dir,
                "processed_predictions.json",
                json.dumps(processed_predictions, indent=2).encode("utf-8"),
                newly_written,
            )

            for raw_id, (src_mask_path, expected_sha, area_pixels) in mask_sources.items():
                safe_raw = self._validate_safe_name(raw_id, "raw_id")
                if not src_mask_path.is_file():
                    raise IntegrityError(f"Source mask artifact missing: {src_mask_path}")
                src_bytes = src_mask_path.read_bytes()
                actual_sha = hashlib.sha256(src_bytes).hexdigest()
                if actual_sha != expected_sha.lower():
                    raise IntegrityError(
                        f"Mask SHA-256 mismatch during import for '{raw_id}': expected {expected_sha}, got {actual_sha}"
                    )
                res = self._write_tracked_asset(
                    case_id,
                    rel_masks_dir,
                    f"{safe_raw}.npz",
                    src_bytes,
                    newly_written,
                )
                stored_masks[raw_id] = {
                    "mask_ref": res.relpath,
                    "mask_sha256": actual_sha,
                    "mask_area_pixels": area_pixels,
                    "mask_format": "npz",
                }
        except Exception:
            self._cleanup_new_relpaths(case_id, newly_written)
            raise

        self._staged_run_artifacts.setdefault((case_id, run_id), []).extend(newly_written)
        return rel_inf_dir, stored_masks

    def load_candidate_mask(
        self,
        case_id: str,
        detection_ref: str,
        *,
        verify_sha256: bool = True,
    ) -> np.ndarray | None:
        cand = self.get_candidate(case_id, detection_ref)
        if cand.mask_ref is None:
            return None

        if "\0" in cand.mask_ref or "\\" in cand.mask_ref or ":" in cand.mask_ref or cand.mask_ref.startswith("/"):
            raise IntegrityError(f"Unsafe mask_ref '{cand.mask_ref}' on '{cand.ref}'")
        rel = Path(cand.mask_ref)
        if rel.is_absolute() or ".." in rel.parts:
            raise IntegrityError(f"Path traversal in mask_ref '{cand.mask_ref}' on '{cand.ref}'")

        try:
            mask_path = self.workspace.assets.resolve_asset_path(case_id, cand.mask_ref)
        except PathSecurityError as exc:
            raise IntegrityError(str(exc)) from exc

        if not mask_path.is_file():
            raise IntegrityError(f"Missing mask artifact for '{cand.ref}': {mask_path}")

        if verify_sha256 and cand.mask_sha256:
            actual_sha = hashlib.sha256(mask_path.read_bytes()).hexdigest()
            if actual_sha != cand.mask_sha256.lower():
                raise IntegrityError(
                    f"Mask SHA-256 mismatch for '{cand.ref}': expected {cand.mask_sha256}, got {actual_sha}"
                )

        try:
            with np.load(mask_path) as npz:
                arr = np.asarray(npz["mask"], dtype=bool)
        except Exception as exc:
            raise IntegrityError(f"Corrupted mask archive for '{cand.ref}': {exc}") from exc

        if arr.shape != (cand.image_height, cand.image_width):
            raise IntegrityError(
                f"Mask shape mismatch for '{cand.ref}': expected {(cand.image_height, cand.image_width)}, got {arr.shape}"
            )
        return arr

    def verify_candidate_mask_integrity(self, case_id: str, detection_ref: str) -> bool | None:
        cand = self.get_candidate(case_id, detection_ref)
        if cand.mask_ref is None:
            return None
        try:
            self.load_candidate_mask(case_id, cand.ref, verify_sha256=True)
            return True
        except (IntegrityError, OSError):
            return False

    # ------------------------------------------------------------------
    # Candidates & Reviews
    # ------------------------------------------------------------------

    def _upsert_candidates_conn(
        self, conn: sqlite3.Connection, case_id: str, candidates: list[DetectionCandidate], now: str
    ) -> None:
        for cand in candidates:
            scoped_det = _scoped_pk(case_id, cand.ref)
            scoped_run = _scoped_pk(case_id, cand.run_id)
            scoped_photo = _scoped_pk(case_id, cand.photo_id)
            # YoloDetectionService calls save_candidates before save_detection_run;
            # ensure parent detection_runs row exists so FK integrity holds.
            conn.execute(
                """
                INSERT OR IGNORE INTO detection_runs (
                    run_id, case_id, photo_id, backend_type, model_name, status,
                    config_json, created_at
                ) VALUES (?, ?, ?, ?, ?, 'running', '{}', ?)
                """,
                (
                    scoped_run,
                    case_id,
                    scoped_photo,
                    "sam3" if cand.mask_ref else "yolov8",
                    "pending",
                    now,
                ),
            )
            bbox_payload = json.dumps(cand.to_dict(), ensure_ascii=False)
            conn.execute(
                """
                INSERT INTO detections (
                    detection_id, case_id, run_id, photo_id, ref, class_name,
                    canonical_label, confidence, bbox_json, disposition,
                    dismissal_reason, mask_relpath, mask_sha256, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(detection_id) DO UPDATE SET
                    bbox_json = excluded.bbox_json,
                    disposition = excluded.disposition,
                    dismissal_reason = excluded.dismissal_reason,
                    mask_relpath = excluded.mask_relpath,
                    mask_sha256 = excluded.mask_sha256,
                    updated_at = excluded.updated_at
                """,
                (
                    scoped_det,
                    case_id,
                    scoped_run,
                    scoped_photo,
                    cand.ref,
                    cand.class_name,
                    cand.canonical_label,
                    float(cand.confidence),
                    bbox_payload,
                    cand.disposition,
                    cand.dismissal_reason,
                    cand.mask_ref,
                    cand.mask_sha256,
                    now,
                    now,
                ),
            )

    def save_candidates(self, case_id: str, candidates: list[DetectionCandidate]) -> None:
        self._require_case(case_id)
        now = utc_now_iso()
        run_ids = sorted({c.run_id for c in candidates})
        try:
            with self.workspace.db.transaction(immediate=True) as conn:
                self._upsert_candidates_conn(conn, case_id, candidates, now)
        except Exception:
            for rid in run_ids:
                staged = self._staged_run_artifacts.pop((case_id, rid), [])
                if staged:
                    self._cleanup_new_relpaths(case_id, staged)
            raise

    def get_candidate(self, case_id: str, det_ref: str) -> DetectionCandidate:
        self._require_case(case_id)
        conn = self.workspace.db.connect()
        try:
            row = conn.execute(
                "SELECT bbox_json FROM detections WHERE case_id = ? AND (ref = ? OR detection_id = ?)",
                (case_id, det_ref, _scoped_pk(case_id, det_ref)),
            ).fetchone()
            if row is None:
                # Fallback match on det_id suffix
                rows = conn.execute(
                    "SELECT bbox_json FROM detections WHERE case_id = ?",
                    (case_id,),
                ).fetchall()
                for r in rows:
                    cand = DetectionCandidate.from_dict(json.loads(r["bbox_json"]))
                    if cand.det_id == det_ref or cand.ref == det_ref:
                        return cand
                raise RecordNotFoundError(f"Candidate '{det_ref}' not found in case '{case_id}'")
            return DetectionCandidate.from_dict(json.loads(row["bbox_json"]))
        finally:
            self.workspace.db._release_connection(conn)

    def list_candidates(
        self,
        case_id: str,
        photo_id: str | None = None,
        run_id: str | None = None,
    ) -> list[DetectionCandidate]:
        self._require_case(case_id)
        conn = self.workspace.db.connect()
        try:
            sql = "SELECT bbox_json FROM detections WHERE case_id = ?"
            params: list[Any] = [case_id]
            if photo_id is not None:
                sql += " AND photo_id = ?"
                params.append(_scoped_pk(case_id, photo_id))
            if run_id is not None:
                sql += " AND run_id = ?"
                params.append(_scoped_pk(case_id, run_id))
            sql += " ORDER BY rowid ASC"
            rows = conn.execute(sql, tuple(params)).fetchall()
            return [DetectionCandidate.from_dict(json.loads(r["bbox_json"])) for r in rows]
        finally:
            self.workspace.db._release_connection(conn)

    def update_candidate_disposition(
        self,
        case_id: str,
        det_ref: str,
        disposition: str,
        dismissal_reason: str | None = None,
        reviewer_id: str = "investigator",
    ) -> DetectionCandidate:
        candidate = self.get_candidate(case_id, det_ref)
        if disposition not in ("unreviewed", "confirmed", "dismissed"):
            raise InvalidTransitionError(f"Invalid disposition: '{disposition}'")
        if disposition == "dismissed":
            if not dismissal_reason or not isinstance(dismissal_reason, str) or not dismissal_reason.strip():
                raise InvalidTransitionError("dismissal_reason is required when disposition is 'dismissed'")

        prev_disp = candidate.disposition
        action_name = (
            "confirmed"
            if disposition == "confirmed"
            else "dismissed"
            if disposition == "dismissed"
            else "corrected"
        )

        updated = DetectionCandidate(
            det_id=candidate.det_id,
            ref=candidate.ref,
            photo_id=candidate.photo_id,
            run_id=candidate.run_id,
            class_id=candidate.class_id,
            class_name=candidate.class_name,
            confidence=candidate.confidence,
            bbox_xyxy=candidate.bbox_xyxy,
            image_width=candidate.image_width,
            image_height=candidate.image_height,
            normalized_bbox_xyxy=candidate.normalized_bbox_xyxy,
            disposition=disposition,  # type: ignore[arg-type]
            dismissal_reason=dismissal_reason if disposition == "dismissed" else None,
            canonical_label=candidate.canonical_label,
            display_label=candidate.display_label,
            source_prompt=candidate.source_prompt,
            mask_ref=candidate.mask_ref,
            mask_sha256=candidate.mask_sha256,
            mask_area_pixels=candidate.mask_area_pixels,
            mask_format=candidate.mask_format,
            processing_status=candidate.processing_status,
            suppression_reason=candidate.suppression_reason,
        )
        now = utc_now_iso()
        with self.workspace.db.transaction(immediate=True) as conn:
            self._upsert_candidates_conn(conn, case_id, [updated], now)
            event_id = self.workspace.db.allocate_ref(conn, case_id, "review_event", "REV", pad=3)
            rev_event = ReviewEvent(
                event_id=event_id,
                case_id=case_id,
                detection_ref=candidate.ref,
                action=action_name,  # type: ignore[arg-type]
                previous_disposition=prev_disp,
                resulting_disposition=disposition,  # type: ignore[arg-type]
                reviewer_id=reviewer_id,
                timestamp=now,
                reason=dismissal_reason if disposition == "dismissed" else None,
            )
            self._insert_review_event_conn(conn, case_id, rev_event)
        return updated

    def _insert_review_event_conn(self, conn: sqlite3.Connection, case_id: str, event: ReviewEvent) -> None:
        reason_payload = json.dumps(event.to_dict(), ensure_ascii=False)
        conn.execute(
            """
            INSERT INTO detection_reviews (
                review_id, case_id, detection_id, action, reason, actor, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                _scoped_pk(case_id, event.event_id),
                case_id,
                _scoped_pk(case_id, event.detection_ref),
                event.action,
                reason_payload,
                event.reviewer_id,
                event.timestamp,
            ),
        )

    def append_review_event(self, case_id: str, event: ReviewEvent) -> None:
        self._require_case(case_id)
        with self.workspace.db.transaction(immediate=True) as conn:
            self._insert_review_event_conn(conn, case_id, event)

    def list_review_events(self, case_id: str, detection_ref: str | None = None) -> list[ReviewEvent]:
        self._require_case(case_id)
        conn = self.workspace.db.connect()
        try:
            sql = "SELECT reason FROM detection_reviews WHERE case_id = ?"
            params: list[Any] = [case_id]
            if detection_ref is not None:
                sql += " AND detection_id = ?"
                params.append(_scoped_pk(case_id, detection_ref))
            sql += " ORDER BY rowid ASC"
            rows = conn.execute(sql, tuple(params)).fetchall()
            return [ReviewEvent.from_dict(json.loads(r["reason"])) for r in rows]
        finally:
            self.workspace.db._release_connection(conn)

    # ------------------------------------------------------------------
    # Evidence & Evidence Events
    # ------------------------------------------------------------------

    def save_evidence(self, case_id: str, evidence: EvidenceRecord, actor_id: str = "investigator") -> None:
        self._require_case(case_id)
        with self.workspace.db.transaction(immediate=True) as conn:
            is_new = self._upsert_evidence_conn(conn, case_id, evidence)
            evd_id = self.workspace.db.allocate_ref(conn, case_id, "evidence_event", "EVD", pad=3)
            action = "created" if is_new else "updated"
            event = EvidenceEvent(
                event_id=evd_id,
                case_id=case_id,
                evidence_ref=evidence.ref,
                action=action,  # type: ignore[arg-type]
                actor_id=actor_id,
                timestamp=datetime.now(timezone.utc).isoformat(),
                details={"label": evidence.label, "source": evidence.creation_source},
            )
            self._insert_evidence_event_conn(conn, case_id, event)

    def _upsert_evidence_conn(
        self, conn: sqlite3.Connection, case_id: str, evidence: EvidenceRecord
    ) -> bool:
        scoped_ev = _scoped_pk(case_id, evidence.evidence_id)
        existing = conn.execute(
            "SELECT 1 FROM evidence WHERE case_id = ? AND evidence_id = ?",
            (case_id, scoped_ev),
        ).fetchone()
        primary_photo = evidence.photo_refs[0] if evidence.photo_refs else None
        primary_det = evidence.det_refs[0] if evidence.det_refs else None
        details_meta = json.dumps(evidence.to_dict(), ensure_ascii=False)
        conn.execute(
            """
            INSERT INTO evidence (
                evidence_id, case_id, ref, label, description, creation_source,
                primary_photo_ref, primary_det_ref, photo_refs_json, det_refs_json,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(evidence_id) DO UPDATE SET
                label = excluded.label,
                description = excluded.description,
                primary_photo_ref = excluded.primary_photo_ref,
                primary_det_ref = excluded.primary_det_ref,
                photo_refs_json = excluded.photo_refs_json,
                det_refs_json = excluded.det_refs_json,
                updated_at = excluded.updated_at
            """,
            (
                scoped_ev,
                case_id,
                evidence.ref,
                evidence.label,
                details_meta,
                evidence.creation_source,
                primary_photo,
                primary_det,
                json.dumps(evidence.photo_refs, ensure_ascii=False),
                json.dumps(evidence.det_refs, ensure_ascii=False),
                evidence.created_at,
                evidence.updated_at,
            ),
        )
        return existing is None

    def get_evidence(self, case_id: str, evidence_id_or_ref: str) -> EvidenceRecord:
        self._require_case(case_id)
        conn = self.workspace.db.connect()
        try:
            row = conn.execute(
                "SELECT * FROM evidence WHERE case_id = ? AND (evidence_id = ? OR ref = ?)",
                (case_id, _scoped_pk(case_id, evidence_id_or_ref), evidence_id_or_ref),
            ).fetchone()
            if row is None:
                raise RecordNotFoundError(
                    f"Evidence '{evidence_id_or_ref}' not found in case '{case_id}'"
                )
            return self._row_to_evidence(row)
        finally:
            self.workspace.db._release_connection(conn)

    def list_evidence(self, case_id: str) -> list[EvidenceRecord]:
        self._require_case(case_id)
        conn = self.workspace.db.connect()
        try:
            rows = conn.execute(
                "SELECT * FROM evidence WHERE case_id = ? ORDER BY rowid ASC",
                (case_id,),
            ).fetchall()
            return [self._row_to_evidence(r) for r in rows]
        finally:
            self.workspace.db._release_connection(conn)

    def _insert_evidence_event_conn(self, conn: sqlite3.Connection, case_id: str, event: EvidenceEvent) -> None:
        ev_id = event.evidence_ref.split(".", 1)[1] if "." in event.evidence_ref else event.evidence_ref
        conn.execute(
            """
            INSERT INTO evidence_events (
                event_id, case_id, evidence_id, action, actor, reason, details_json, created_at
            ) VALUES (?, ?, ?, ?, ?, NULL, ?, ?)
            """,
            (
                _scoped_pk(case_id, event.event_id),
                case_id,
                _scoped_pk(case_id, ev_id),
                event.action,
                event.actor_id,
                json.dumps(event.to_dict(), ensure_ascii=False),
                event.timestamp,
            ),
        )

    def append_evidence_event(self, case_id: str, event: EvidenceEvent) -> None:
        self._require_case(case_id)
        with self.workspace.db.transaction(immediate=True) as conn:
            self._insert_evidence_event_conn(conn, case_id, event)

    def list_evidence_events(self, case_id: str, evidence_ref: str | None = None) -> list[EvidenceEvent]:
        self._require_case(case_id)
        conn = self.workspace.db.connect()
        try:
            sql = "SELECT details_json FROM evidence_events WHERE case_id = ?"
            params: list[Any] = [case_id]
            if evidence_ref is not None:
                ev_id = evidence_ref.split(".", 1)[1] if "." in evidence_ref else evidence_ref
                sql += " AND evidence_id = ?"
                params.append(_scoped_pk(case_id, ev_id))
            sql += " ORDER BY rowid ASC"
            rows = conn.execute(sql, tuple(params)).fetchall()
            return [EvidenceEvent.from_dict(json.loads(r["details_json"])) for r in rows]
        finally:
            self.workspace.db._release_connection(conn)

    # ------------------------------------------------------------------
    # Row Converters
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_photo(row: sqlite3.Row) -> PhotoRecord:
        meta = json.loads(row["view"] or "{}")
        local_id = _unscope_pk(str(row["photo_id"]))
        return PhotoRecord(
            photo_id=local_id,
            ref=str(row["ref"]),
            case_id=str(row["case_id"]),
            original_path=str(row["original_relpath"]),
            sha256=str(row["sha256"]),
            width=int(row["width"]),
            height=int(row["height"]),
            file_size_bytes=int(meta["file_size_bytes"]),
            image_format=str(meta["image_format"]),
            source_filename=str(meta["source_filename"]),
            ingested_at=str(row["created_at"]),
            ingested_by=str(meta.get("ingested_by", "investigator")),
            room=row["room"],
            exif_orientation=row["exif_orientation"],
        )

    @staticmethod
    def _row_to_evidence(row: sqlite3.Row) -> EvidenceRecord:
        desc = row["description"]
        if isinstance(desc, str) and desc.startswith("{"):
            try:
                return EvidenceRecord.from_dict(json.loads(desc))
            except Exception:
                pass
        return EvidenceRecord(
            evidence_id=_unscope_pk(str(row["evidence_id"])),
            ref=str(row["ref"]),
            case_id=str(row["case_id"]),
            label=str(row["label"]),
            description=str(desc or ""),
            creation_source=str(row["creation_source"]),  # type: ignore[arg-type]
            photo_refs=json.loads(row["photo_refs_json"] or "[]"),
            det_refs=json.loads(row["det_refs_json"] or "[]"),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )
