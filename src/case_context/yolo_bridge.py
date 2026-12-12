"""Visual persistence bridge connecting Module 2 (YOLO/SAM3) with Phase C1/C2 SQLite."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.case_context.exceptions import ReferenceResolutionError, ValidationError
from src.case_context.models import ContextReference
from src.case_context.service import CaseContextService
from src.case_context.yolo_store import SQLiteYoloStore, _scoped_pk
from src.persistence.exceptions import DuplicateIdentifierError, RecordNotFoundError
from src.persistence.workspace import InvestigationWorkspace
from src.yolo.detector import DetectorBackend, DetectorConfig
from src.yolo.exceptions import IntegrityError
from src.yolo.service import YoloDetectionService
from src.yolo.store import YoloCaseStore

_NUM_RE = re.compile(r"(\d+)$")


def _extract_trailing_int(value: str) -> int:
    m = _NUM_RE.search(value)
    return int(m.group(1)) if m else 0


@dataclass(frozen=True)
class LegacyImportResult:
    """Summary returned after migrating a legacy JSON YoloCaseStore case into SQLite."""

    case_id: str
    photos_imported: int
    runs_imported: int
    candidates_imported: int
    reviews_imported: int
    evidence_imported: int
    evidence_events_imported: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class VisualAssociationResult:
    """Result returned when linking a ContextRecord to a visual photo/detection/evidence ref."""

    reference: ContextReference
    target_disposition: str | None
    is_unreviewed_candidate: bool
    forensic_notice: str | None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["reference"] = self.reference.to_dict()
        return data


class VisualPersistenceBridge:
    """Coordinates SQLiteYoloStore, frozen YoloDetectionService, legacy import, and C2 linking."""

    def __init__(
        self,
        workspace: InvestigationWorkspace,
        context_service: CaseContextService,
    ) -> None:
        self.workspace = workspace
        self.context_service = context_service
        self.yolo_store = SQLiteYoloStore(workspace)

    def create_detection_service(
        self,
        detector: DetectorBackend,
        *,
        default_config: DetectorConfig | None = None,
    ) -> YoloDetectionService:
        """Instantiate frozen YoloDetectionService backed by SQLiteYoloStore."""
        return YoloDetectionService(
            store=self.yolo_store,  # type: ignore[arg-type]
            detector=detector,
            default_config=default_config,
        )

    def import_legacy_yolo_case(
        self,
        legacy_store: YoloCaseStore,
        case_id: str,
        *,
        create_case_if_missing: bool = False,
        title: str | None = None,
    ) -> LegacyImportResult:
        """Controlled one-way migration from legacy JSON YoloCaseStore into SQLite."""
        case_exists = True
        try:
            self.workspace.get_case(case_id)
        except RecordNotFoundError:
            if not create_case_if_missing:
                raise
            case_exists = False

        # Reject duplicate import if visual records already exist in SQLite
        if case_exists and (
            self.yolo_store.list_photos(case_id)
            or self.yolo_store.list_detection_runs(case_id)
            or self.yolo_store.list_evidence(case_id)
        ):
            raise DuplicateIdentifierError(
                f"Case '{case_id}' already contains visual records in SQLite; refusing duplicate legacy import."
            )

        legacy_dir = legacy_store._get_case_dir(case_id)
        photos = legacy_store.list_photos(case_id)
        runs = legacy_store.list_detection_runs(case_id)
        candidates = legacy_store.list_candidates(case_id)
        reviews = legacy_store.list_review_events(case_id)
        evidence_list = legacy_store.list_evidence(case_id)
        ev_events = legacy_store.list_evidence_events(case_id)

        # Pre-validate ALL originals, previews, and masks BEFORE writing any file or DB row
        photo_bytes_map: dict[str, tuple[str, bytes]] = {}
        for photo in photos:
            if not legacy_store.verify_photo_integrity(case_id, photo.photo_id):
                raise IntegrityError(
                    f"Legacy photo '{photo.photo_id}' failed SHA-256 verification before import."
                )
            src_orig = legacy_dir / photo.original_path
            if not src_orig.is_file():
                raise IntegrityError(f"Legacy photo file missing: {src_orig}")
            photo_bytes_map[photo.photo_id] = (Path(photo.original_path).name, src_orig.read_bytes())

        preview_bytes_map: dict[str, tuple[str, bytes] | None] = {}
        for run in runs:
            if run.preview_path:
                src_prev = Path(run.preview_path)
                if not src_prev.is_absolute():
                    src_prev = legacy_dir / run.preview_path
                if src_prev.is_file():
                    preview_bytes_map[run.run_id] = (src_prev.name, src_prev.read_bytes())
                else:
                    preview_bytes_map[run.run_id] = None
            else:
                preview_bytes_map[run.run_id] = None

        mask_bytes_map: dict[str, tuple[str, str, bytes]] = {}
        for cand in candidates:
            if cand.mask_ref is not None:
                if legacy_store.verify_candidate_mask_integrity(case_id, cand.ref) is False:
                    raise IntegrityError(
                        f"Legacy mask for '{cand.ref}' failed SHA-256 verification before import."
                    )
                src_mask = legacy_dir / cand.mask_ref
                if not src_mask.is_file():
                    raise IntegrityError(f"Legacy mask file missing: {src_mask}")
                mask_bytes = src_mask.read_bytes()
                if cand.mask_sha256:
                    actual_sha = hashlib.sha256(mask_bytes).hexdigest()
                    if actual_sha != cand.mask_sha256.lower():
                        raise IntegrityError(f"Mask SHA mismatch for '{cand.ref}'")
                rel_dir = Path(cand.mask_ref).parent.as_posix()
                mask_bytes_map[cand.ref] = (rel_dir, Path(cand.mask_ref).name, mask_bytes)

        case_dir = self.workspace.assets.get_case_dir(case_id)
        case_dir_existed = case_dir.exists()
        self.workspace.assets.ensure_case_dirs(case_id)

        newly_written_relpaths: list[str] = []

        def _write_tracked(subdir: str, filename: str, data: bytes, *, immutable: bool = False) -> str:
            rel_candidate = f"{subdir.strip('/')}/{filename}" if subdir.strip("/") else filename
            target_path = self.workspace.assets.resolve_asset_path(case_id, rel_candidate)
            existed = target_path.exists()
            res = self.workspace.assets.write_asset(
                case_id, subdir, filename, data, immutable=immutable
            )
            if not existed:
                newly_written_relpaths.append(res.relpath)
            return res.relpath

        try:
            copied_photo_rel: dict[str, str] = {}
            for photo in photos:
                filename, raw_bytes = photo_bytes_map[photo.photo_id]
                copied_photo_rel[photo.photo_id] = _write_tracked(
                    "photos/originals", filename, raw_bytes, immutable=True
                )

            copied_preview_rel: dict[str, str | None] = {}
            for run in runs:
                prev_info = preview_bytes_map[run.run_id]
                if prev_info is not None:
                    prev_name, prev_bytes = prev_info
                    copied_preview_rel[run.run_id] = _write_tracked(
                        "photos/previews", prev_name, prev_bytes
                    )
                else:
                    copied_preview_rel[run.run_id] = run.preview_path if run.preview_path else None

            for cand in candidates:
                if cand.ref in mask_bytes_map:
                    rel_dir, mask_name, mask_bytes = mask_bytes_map[cand.ref]
                    _write_tracked(rel_dir, mask_name, mask_bytes)

            # Persist all SQLite rows (including cases if new) and advance monotonic counters in ONE atomic transaction
            max_photo_num = 0
            per_photo_det_max: dict[str, int] = {}
            max_run_num = 0
            max_ev_num = 0
            max_rev_num = 0
            max_evd_num = 0
            now_iso = datetime.now(timezone.utc).isoformat()

            with self.workspace.db.transaction(immediate=True) as conn:
                if not case_exists:
                    conn.execute(
                        """
                        INSERT INTO cases (
                            case_id, title, case_type, description, location, investigator,
                            incident_start, incident_end, rooms_covered_json, status,
                            created_at, updated_at
                        ) VALUES (?, ?, NULL, NULL, NULL, 'investigator', NULL, NULL, '[]', 'active', ?, ?)
                        """,
                        (case_id, title or f"Imported Case {case_id}", now_iso, now_iso),
                    )
                for photo in photos:
                    max_photo_num = max(max_photo_num, _extract_trailing_int(photo.photo_id))
                    view_meta = json.dumps(
                        {
                            "file_size_bytes": photo.file_size_bytes,
                            "image_format": photo.image_format,
                            "source_filename": photo.source_filename,
                            "ingested_by": photo.ingested_by,
                        },
                        ensure_ascii=False,
                    )
                    conn.execute(
                        """
                        INSERT INTO photos (
                            photo_id, case_id, ref, original_relpath, sha256,
                            width, height, exif_orientation, room, view, captured_at, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
                        """,
                        (
                            _scoped_pk(case_id, photo.photo_id),
                            case_id,
                            photo.ref,
                            copied_photo_rel[photo.photo_id],
                            photo.sha256,
                            photo.width,
                            photo.height,
                            photo.exif_orientation,
                            photo.room,
                            view_meta,
                            photo.ingested_at,
                        ),
                    )

                for run in runs:
                    max_run_num = max(max_run_num, _extract_trailing_int(run.run_id))
                    conn.execute(
                        """
                        INSERT INTO detection_runs (
                            run_id, case_id, photo_id, backend_type, model_name, status,
                            preview_relpath, request_id, config_json, created_at, completed_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            _scoped_pk(case_id, run.run_id),
                            case_id,
                            _scoped_pk(case_id, run.photo_id),
                            run.backend_type,
                            run.model_name,
                            run.status,
                            copied_preview_rel[run.run_id],
                            run.request_id,
                            json.dumps(run.to_dict(), ensure_ascii=False),
                            run.executed_at,
                            run.executed_at,
                        ),
                    )

                for cand in candidates:
                    per_photo_det_max[cand.photo_id] = max(
                        per_photo_det_max.get(cand.photo_id, 0),
                        _extract_trailing_int(cand.det_id),
                    )
                    conn.execute(
                        """
                        INSERT INTO detections (
                            detection_id, case_id, run_id, photo_id, ref, class_name,
                            canonical_label, confidence, bbox_json, disposition,
                            dismissal_reason, mask_relpath, mask_sha256, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            _scoped_pk(case_id, cand.ref),
                            case_id,
                            _scoped_pk(case_id, cand.run_id),
                            _scoped_pk(case_id, cand.photo_id),
                            cand.ref,
                            cand.class_name,
                            cand.canonical_label,
                            float(cand.confidence),
                            json.dumps(cand.to_dict(), ensure_ascii=False),
                            cand.disposition,
                            cand.dismissal_reason,
                            cand.mask_ref,
                            cand.mask_sha256,
                            "1970-01-01T00:00:00Z",
                            "1970-01-01T00:00:00Z",
                        ),
                    )

                for rev in reviews:
                    max_rev_num = max(max_rev_num, _extract_trailing_int(rev.event_id))
                    conn.execute(
                        """
                        INSERT INTO detection_reviews (
                            review_id, case_id, detection_id, action, reason, actor, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            _scoped_pk(case_id, rev.event_id),
                            case_id,
                            _scoped_pk(case_id, rev.detection_ref),
                            rev.action,
                            json.dumps(rev.to_dict(), ensure_ascii=False),
                            rev.reviewer_id,
                            rev.timestamp,
                        ),
                    )

                for ev in evidence_list:
                    max_ev_num = max(max_ev_num, _extract_trailing_int(ev.evidence_id))
                    self.yolo_store._upsert_evidence_conn(conn, case_id, ev)

                for evd in ev_events:
                    max_evd_num = max(max_evd_num, _extract_trailing_int(evd.event_id))
                    ev_id = evd.evidence_ref.split(".", 1)[1] if "." in evd.evidence_ref else evd.evidence_ref
                    conn.execute(
                        """
                        INSERT INTO evidence_events (
                            event_id, case_id, evidence_id, action, actor, reason, details_json, created_at
                        ) VALUES (?, ?, ?, ?, ?, NULL, ?, ?)
                        """,
                        (
                            _scoped_pk(case_id, evd.event_id),
                            case_id,
                            _scoped_pk(case_id, ev_id),
                            evd.action,
                            evd.actor_id,
                            json.dumps(evd.to_dict(), ensure_ascii=False),
                            evd.timestamp,
                        ),
                    )

                # Advance monotonic counters past max imported numbers
                counters_to_set: list[tuple[str, int]] = [
                    ("photo", max_photo_num + 1),
                    ("detection_run", max_run_num + 1),
                    ("evidence", max_ev_num + 1),
                    ("review_event", max_rev_num + 1),
                    ("evidence_event", max_evd_num + 1),
                ]
                for pid, max_d in per_photo_det_max.items():
                    counters_to_set.append((f"det:{pid}", max_d + 1))

                for key, next_val in counters_to_set:
                    conn.execute(
                        """
                        INSERT INTO case_counters (case_id, counter_key, next_value)
                        VALUES (?, ?, ?)
                        ON CONFLICT(case_id, counter_key) DO UPDATE SET
                            next_value = MAX(case_counters.next_value, excluded.next_value)
                        """,
                        (case_id, key, max(1, next_val)),
                    )
        except Exception:
            for rel in reversed(newly_written_relpaths):
                try:
                    self.workspace.assets.resolve_asset_path(case_id, rel).unlink(missing_ok=True)
                except Exception:
                    pass
            if not case_dir_existed and case_dir.exists():
                try:
                    shutil.rmtree(case_dir, ignore_errors=True)
                except Exception:
                    pass
            raise

        return LegacyImportResult(
            case_id=case_id,
            photos_imported=len(photos),
            runs_imported=len(runs),
            candidates_imported=len(candidates),
            reviews_imported=len(reviews),
            evidence_imported=len(evidence_list),
            evidence_events_imported=len(ev_events),
        )

    # ------------------------------------------------------------------
    # C4.3 — Visual Summary & Context Association
    # ------------------------------------------------------------------

    def get_visual_summary(self, case_id: str) -> dict[str, Any]:
        """Return SQLite counts & refs separating candidate detections from confirmed evidence."""
        self.context_service.open_case(case_id)
        photos = self.yolo_store.list_photos(case_id)
        runs = self.yolo_store.list_detection_runs(case_id)
        candidates = self.yolo_store.list_candidates(case_id)
        evidence = self.yolo_store.list_evidence(case_id)

        unreviewed = [c.ref for c in candidates if c.disposition == "unreviewed"]
        confirmed = [c.ref for c in candidates if c.disposition == "confirmed"]
        dismissed = [c.ref for c in candidates if c.disposition == "dismissed"]

        return {
            "case_id": case_id,
            "photos_count": len(photos),
            "photo_refs": [p.ref for p in photos],
            "detection_runs_count": len(runs),
            "detections_total": len(candidates),
            "detections_by_disposition": {
                "unreviewed": unreviewed,
                "confirmed": confirmed,
                "dismissed": dismissed,
            },
            "evidence_count": len(evidence),
            "evidence_refs": [e.ref for e in evidence],
        }

    def associate_context_with_visual(
        self,
        case_id: str,
        context_ref: str,
        target_type: str,
        target_ref: str,
        *,
        actor: str = "investigator",
        relation: str = "associated",
    ) -> VisualAssociationResult:
        """Link a ContextRecord to a same-case visual entity with unreviewed-candidate notice."""
        if target_type not in ("photo", "detection", "evidence"):
            raise ValidationError(
                f"Visual association target_type must be 'photo', 'detection', or 'evidence'; got {target_type!r}."
            )

        ref_obj = self.context_service.link_reference(
            case_id,
            context_ref,
            target_type,
            target_ref,
            relation=relation,
            created_by=actor,
        )

        target_disposition: str | None = None
        is_unreviewed = False
        notice: str | None = None
        if target_type == "detection":
            conn = self.workspace.db.connect()
            try:
                row = conn.execute(
                    "SELECT disposition FROM detections WHERE case_id = ? AND ref = ?",
                    (case_id, target_ref),
                ).fetchone()
                if row is None:
                    raise ReferenceResolutionError(f"Detection '{target_ref}' not found in '{case_id}'.")
                target_disposition = str(row["disposition"])
                if target_disposition == "unreviewed":
                    is_unreviewed = True
                    notice = (
                        f"Forensic notice: '{target_ref}' is an unreviewed machine detection candidate, "
                        "not investigator-confirmed evidence."
                    )
            finally:
                self.workspace.db._release_connection(conn)

        return VisualAssociationResult(
            reference=ref_obj,
            target_disposition=target_disposition,
            is_unreviewed_candidate=is_unreviewed,
            forensic_notice=notice,
        )
