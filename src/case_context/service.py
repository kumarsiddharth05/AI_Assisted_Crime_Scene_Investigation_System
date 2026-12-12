"""Offline, manual-first Investigator Knowledge Management service (Phase C2)."""

from __future__ import annotations

import json
import sqlite3
import uuid
from typing import Any

from src.case_context.exceptions import (
    ArchivedCaseError,
    ReferenceResolutionError,
    RevisionNotFoundError,
    ValidationError,
)
from src.case_context.models import (
    CASE_STATUSES,
    CONTEXT_CATEGORIES,
    NOTE_TYPES,
    REFERENCE_TARGET_TYPES,
    TEMPORAL_PRECISIONS,
    CaseOverview,
    CaseRecord,
    ContextRecord,
    ContextReference,
    NoteRecord,
    NoteRevision,
)
from src.persistence.assets import compute_sha256_bytes
from src.persistence.database import utc_now_iso
from src.persistence.exceptions import IntegrityViolationError, RecordNotFoundError
from src.persistence.workspace import InvestigationWorkspace

_UNSET: Any = object()

_C2_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS case_context_note_meta (
    case_id TEXT NOT NULL,
    note_id TEXT NOT NULL,
    author TEXT NOT NULL DEFAULT 'investigator',
    is_archived INTEGER NOT NULL DEFAULT 0 CHECK (is_archived IN (0, 1)),
    PRIMARY KEY (case_id, note_id),
    FOREIGN KEY (case_id, note_id) REFERENCES notes(case_id, note_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS case_context_entries (
    record_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    ref TEXT NOT NULL,
    category TEXT NOT NULL CHECK (
        category IN (
            'observation',
            'witness_statement',
            'finding',
            'hypothesis',
            'uncertainty',
            'evidence_association',
            'temporal_information',
            'clarification_requirement'
        )
    ),
    content TEXT NOT NULL,
    attribution TEXT,
    source_note_id TEXT,
    source_note_ref TEXT,
    source_revision INTEGER,
    source_excerpt TEXT,
    temporal_expression TEXT,
    normalized_time TEXT,
    temporal_precision TEXT CHECK (
        temporal_precision IS NULL OR temporal_precision IN (
            'exact', 'approximate', 'date_only', 'interval', 'relative', 'unknown'
        )
    ),
    origin TEXT NOT NULL CHECK (origin IN ('manual', 'llm_accepted', 'llm_corrected')),
    original_candidate_id TEXT,
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'superseded', 'withdrawn')),
    created_by TEXT NOT NULL DEFAULT 'investigator',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (case_id, record_id),
    UNIQUE (case_id, ref),
    FOREIGN KEY (case_id) REFERENCES cases(case_id) ON DELETE RESTRICT,
    FOREIGN KEY (case_id, source_note_id) REFERENCES notes(case_id, note_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS case_context_links (
    link_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    context_record_id TEXT NOT NULL,
    target_type TEXT NOT NULL CHECK (
        target_type IN ('note', 'photo', 'detection', 'evidence', 'timeline', 'context')
    ),
    target_ref TEXT NOT NULL,
    relation TEXT NOT NULL DEFAULT 'associated',
    verified INTEGER NOT NULL DEFAULT 1 CHECK (verified IN (0, 1)),
    created_by TEXT NOT NULL DEFAULT 'investigator',
    created_at TEXT NOT NULL,
    UNIQUE (case_id, context_record_id, target_type, target_ref),
    FOREIGN KEY (case_id) REFERENCES cases(case_id) ON DELETE RESTRICT,
    FOREIGN KEY (case_id, context_record_id) REFERENCES case_context_entries(case_id, record_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS case_context_stale_links (
    stale_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    target_table TEXT NOT NULL,
    target_id TEXT NOT NULL,
    source_ref TEXT NOT NULL,
    source_revision INTEGER,
    reason TEXT NOT NULL,
    marked_at TEXT NOT NULL,
    UNIQUE (case_id, target_table, target_id, source_ref),
    FOREIGN KEY (case_id) REFERENCES cases(case_id) ON DELETE RESTRICT
);
"""

_BASE_CATEGORY_MAP: dict[str, str] = {
    "observation": "observation",
    "witness_statement": "claim",
    "finding": "claim",
    "hypothesis": "claim",
    "uncertainty": "other",
    "evidence_association": "relationship",
    "temporal_information": "other",
    "clarification_requirement": "other",
}

_BASE_STATUS_MAP: dict[str, str] = {
    "active": "active",
    "superseded": "superseded",
    "withdrawn": "archived",
}


def _db_status_to_c2(db_status: str) -> str:
    return "open" if db_status == "active" else db_status


def _c2_status_to_db(c2_status: str) -> str:
    return "active" if c2_status == "open" else c2_status


def _normalize_rooms(rooms: list[str] | tuple[str, ...] | None) -> list[str]:
    if not rooms:
        return []
    seen: set[str] = set()
    out: list[str] = []
    for r in rooms:
        cleaned = str(r).strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out


class CaseContextService:
    """Offline, manual-first investigator knowledge management service."""

    def __init__(self, workspace: InvestigationWorkspace) -> None:
        self.workspace = workspace
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        conn = self.workspace.db.connect()
        try:
            with self.workspace.db.transaction(conn):
                for stmt in _C2_SCHEMA_SQL.strip().split(";"):
                    s = stmt.strip()
                    if s:
                        conn.execute(s + ";")
        finally:
            self.workspace.db._release_connection(conn)

    # ------------------------------------------------------------------
    # C2.1 — Case Lifecycle
    # ------------------------------------------------------------------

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
    ) -> CaseRecord:
        if not isinstance(title, str) or not title.strip():
            raise ValidationError("Case title must be a non-empty string.")
        normalized_rooms = _normalize_rooms(rooms_covered)
        raw = self.workspace.create_case(
            case_id,
            title.strip(),
            case_type=case_type.strip() if isinstance(case_type, str) and case_type.strip() else None,
            description=description.strip() if isinstance(description, str) and description.strip() else None,
            location=location.strip() if isinstance(location, str) and location.strip() else None,
            investigator=investigator.strip() if isinstance(investigator, str) and investigator.strip() else None,
            incident_start=incident_start.strip() if isinstance(incident_start, str) and incident_start.strip() else None,
            incident_end=incident_end.strip() if isinstance(incident_end, str) and incident_end.strip() else None,
            rooms_covered=normalized_rooms,
        )
        return self._dict_to_case_record(raw)

    def open_case(self, case_id: str) -> CaseRecord:
        raw = self.workspace.get_case(case_id)
        return self._dict_to_case_record(raw)

    def list_cases(
        self,
        *,
        include_archived: bool = True,
        status: str | None = None,
    ) -> list[CaseRecord]:
        if status is not None and status not in CASE_STATUSES:
            raise ValidationError(f"Invalid case status {status!r}. Must be one of {CASE_STATUSES}.")
        records = [self._dict_to_case_record(r) for r in self.workspace.list_cases(include_archived=include_archived)]
        if status is not None:
            records = [r for r in records if r.status == status]
        return records

    def update_case(
        self,
        case_id: str,
        *,
        title: Any = _UNSET,
        case_type: Any = _UNSET,
        description: Any = _UNSET,
        location: Any = _UNSET,
        investigator: Any = _UNSET,
        incident_start: Any = _UNSET,
        incident_end: Any = _UNSET,
        rooms_covered: Any = _UNSET,
    ) -> CaseRecord:
        with self.workspace.db.transaction() as conn:
            case_row = self._require_open_case_conn(conn, case_id)
            new_title = case_row["title"] if title is _UNSET else title
            if not isinstance(new_title, str) or not new_title.strip():
                raise ValidationError("Case title must be a non-empty string.")
            new_title = new_title.strip()

            new_type = case_row["case_type"] if case_type is _UNSET else case_type
            new_desc = case_row["description"] if description is _UNSET else description
            new_loc = case_row["location"] if location is _UNSET else location
            new_inv = case_row["investigator"] if investigator is _UNSET else investigator
            new_start = case_row["incident_start"] if incident_start is _UNSET else incident_start
            new_end = case_row["incident_end"] if incident_end is _UNSET else incident_end
            new_rooms_json = (
                case_row["rooms_covered_json"]
                if rooms_covered is _UNSET
                else json.dumps(_normalize_rooms(rooms_covered), ensure_ascii=False)
            )
            now = utc_now_iso()
            conn.execute(
                """
                UPDATE cases
                SET title = ?, case_type = ?, description = ?, location = ?,
                    investigator = ?, incident_start = ?, incident_end = ?,
                    rooms_covered_json = ?, updated_at = ?
                WHERE case_id = ?
                """,
                (
                    new_title,
                    new_type,
                    new_desc,
                    new_loc,
                    new_inv,
                    new_start,
                    new_end,
                    new_rooms_json,
                    now,
                    case_id,
                ),
            )
        return self.open_case(case_id)

    def archive_case(self, case_id: str) -> CaseRecord:
        return self._set_case_status(case_id, "archived")

    def close_case(self, case_id: str) -> CaseRecord:
        return self._set_case_status(case_id, "closed")

    def reopen_case(self, case_id: str) -> CaseRecord:
        return self._set_case_status(case_id, "open")

    def _set_case_status(self, case_id: str, c2_status: str) -> CaseRecord:
        if c2_status not in CASE_STATUSES:
            raise ValidationError(f"Invalid case status {c2_status!r}.")
        db_status = _c2_status_to_db(c2_status)
        with self.workspace.db.transaction() as conn:
            row = conn.execute("SELECT case_id FROM cases WHERE case_id = ?", (case_id,)).fetchone()
            if row is None:
                raise RecordNotFoundError(f"Case '{case_id}' not found.")
            conn.execute(
                "UPDATE cases SET status = ?, updated_at = ? WHERE case_id = ?",
                (db_status, utc_now_iso(), case_id),
            )
        return self.open_case(case_id)

    def get_case_overview(self, case_id: str) -> CaseOverview:
        case_rec = self.open_case(case_id)
        conn = self.workspace.db.connect()
        try:
            notes_total = int(
                conn.execute("SELECT COUNT(*) FROM notes WHERE case_id = ?", (case_id,)).fetchone()[0]
            )
            archived_notes = int(
                conn.execute(
                    "SELECT COUNT(*) FROM case_context_note_meta WHERE case_id = ? AND is_archived = 1",
                    (case_id,),
                ).fetchone()[0]
            )
            cat_rows = conn.execute(
                """
                SELECT category, COUNT(*) AS cnt
                FROM case_context_entries
                WHERE case_id = ? AND status = 'active'
                GROUP BY category
                """,
                (case_id,),
            ).fetchall()
            counts_by_cat = {str(r["category"]): int(r["cnt"]) for r in cat_rows}
            active_context = sum(counts_by_cat.values())
            photos_count = int(
                conn.execute("SELECT COUNT(*) FROM photos WHERE case_id = ?", (case_id,)).fetchone()[0]
            )
            detections_count = int(
                conn.execute("SELECT COUNT(*) FROM detections WHERE case_id = ?", (case_id,)).fetchone()[0]
            )
            evidence_count = int(
                conn.execute("SELECT COUNT(*) FROM evidence WHERE case_id = ?", (case_id,)).fetchone()[0]
            )
            timeline_count = int(
                conn.execute("SELECT COUNT(*) FROM timeline_events WHERE case_id = ?", (case_id,)).fetchone()[0]
            )
            analysis_count = int(
                conn.execute("SELECT COUNT(*) FROM analysis_runs WHERE case_id = ?", (case_id,)).fetchone()[0]
            )
        finally:
            self.workspace.db._release_connection(conn)

        return CaseOverview(
            case_id=case_rec.case_id,
            title=case_rec.title,
            status=case_rec.status,
            notes_count=notes_total,
            archived_notes_count=archived_notes,
            active_context_count=active_context,
            context_counts_by_category=counts_by_cat,
            photos_count=photos_count,
            detections_count=detections_count,
            evidence_count=evidence_count,
            timeline_events_count=timeline_count,
            analysis_runs_count=analysis_count,
        )

    # ------------------------------------------------------------------
    # C2.2 — Original Investigator Notes & Revision History
    # ------------------------------------------------------------------

    def add_note(
        self,
        case_id: str,
        content: str,
        *,
        note_type: str = "observation",
        author: str | None = None,
        evidence_refs: list[str] | None = None,
    ) -> NoteRecord:
        if not isinstance(content, str) or not content.strip():
            raise ValidationError("Note content must be a non-empty string.")
        if note_type not in NOTE_TYPES:
            raise ValidationError(f"Invalid note_type {note_type!r}. Must be one of {NOTE_TYPES}.")

        resolved_author = (author or "investigator").strip() or "investigator"
        now = utc_now_iso()
        digest = compute_sha256_bytes(content.encode("utf-8"))

        with self.workspace.db.transaction() as conn:
            self._require_open_case_conn(conn, case_id)

            if evidence_refs:
                for ev_ref in evidence_refs:
                    self._verify_target_exists_conn(conn, case_id, "evidence", ev_ref)

            note_ref = self.workspace.db.allocate_ref(conn, case_id, "note", "notes.N")
            note_id = f"note_{uuid.uuid4().hex[:12]}"
            rev_id = f"rev_{uuid.uuid4().hex[:12]}"

            conn.execute(
                """
                INSERT INTO notes (
                    note_id, case_id, ref, note_type, current_revision, created_by, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 1, ?, ?, ?)
                """,
                (note_id, case_id, note_ref, note_type, resolved_author, now, now),
            )
            conn.execute(
                """
                INSERT INTO note_revisions (
                    revision_id, case_id, note_id, revision_number, text, content_sha256,
                    author, change_reason, created_at
                ) VALUES (?, ?, ?, 1, ?, ?, ?, 'initial', ?)
                """,
                (rev_id, case_id, note_id, content, digest, resolved_author, now),
            )
            conn.execute(
                """
                INSERT INTO case_context_note_meta (case_id, note_id, author, is_archived)
                VALUES (?, ?, ?, 0)
                """,
                (case_id, note_id, resolved_author),
            )

            if evidence_refs:
                refs_payload = [("evidence", r) for r in evidence_refs]
                self._create_context_record_conn(
                    conn=conn,
                    case_id=case_id,
                    category="evidence_association",
                    content=f"Evidence association from {note_ref}: {', '.join(evidence_refs)}",
                    attribution=resolved_author,
                    source_note_id=note_id,
                    source_note_ref=note_ref,
                    source_revision=1,
                    source_excerpt=None,
                    temporal_expression=None,
                    normalized_time=None,
                    temporal_precision=None,
                    references=refs_payload,
                    created_by=resolved_author,
                )

        return self.get_note(case_id, note_ref)

    def edit_note(
        self,
        case_id: str,
        note_ref: str,
        new_content: str,
        *,
        author: str | None = None,
        change_reason: str | None = None,
    ) -> NoteRecord:
        if not isinstance(new_content, str) or not new_content.strip():
            raise ValidationError("New note content must be a non-empty string.")

        resolved_author = (author or "investigator").strip() or "investigator"
        now = utc_now_iso()
        digest = compute_sha256_bytes(new_content.encode("utf-8"))

        with self.workspace.db.transaction() as conn:
            self._require_open_case_conn(conn, case_id)
            note_row = self._get_note_row_conn(conn, case_id, note_ref)
            if int(note_row["is_archived"]) == 1:
                raise ValidationError(f"Cannot edit archived note '{note_ref}'.")
            if new_content == note_row["current_content"]:
                raise ValidationError("Edited note content must differ from current content.")

            note_id = str(note_row["note_id"])
            new_rev_num = int(note_row["current_revision"]) + 1
            rev_id = f"rev_{uuid.uuid4().hex[:12]}"

            conn.execute(
                """
                INSERT INTO note_revisions (
                    revision_id, case_id, note_id, revision_number, text, content_sha256,
                    author, change_reason, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (rev_id, case_id, note_id, new_rev_num, new_content, digest, resolved_author, change_reason, now),
            )
            conn.execute(
                "UPDATE notes SET current_revision = ?, updated_at = ? WHERE case_id = ? AND note_id = ?",
                (new_rev_num, now, case_id, note_id),
            )

            self._propagate_note_edit_stale_conn(conn, case_id, note_id, note_ref, new_rev_num, now)

        return self.get_note(case_id, note_ref)

    def archive_note(self, case_id: str, note_ref: str) -> NoteRecord:
        with self.workspace.db.transaction() as conn:
            self._require_open_case_conn(conn, case_id)
            note_row = self._get_note_row_conn(conn, case_id, note_ref)
            note_id = str(note_row["note_id"])
            conn.execute(
                "UPDATE case_context_note_meta SET is_archived = 1 WHERE case_id = ? AND note_id = ?",
                (case_id, note_id),
            )
            conn.execute(
                "UPDATE notes SET updated_at = ? WHERE case_id = ? AND note_id = ?",
                (utc_now_iso(), case_id, note_id),
            )
        return self.get_note(case_id, note_ref)

    def get_note(self, case_id: str, note_ref: str) -> NoteRecord:
        conn = self.workspace.db.connect()
        try:
            row = self._get_note_row_conn(conn, case_id, note_ref)
            return self._row_to_note_record(row)
        finally:
            self.workspace.db._release_connection(conn)

    def list_notes(self, case_id: str, *, include_archived: bool = False) -> list[NoteRecord]:
        self.open_case(case_id)
        conn = self.workspace.db.connect()
        try:
            sql = """
                SELECT n.*, nr.text AS current_content,
                       COALESCE(nm.author, nr.author) AS author,
                       COALESCE(nm.is_archived, 0) AS is_archived
                FROM notes n
                JOIN note_revisions nr
                  ON nr.case_id = n.case_id
                 AND nr.note_id = n.note_id
                 AND nr.revision_number = n.current_revision
                LEFT JOIN case_context_note_meta nm
                  ON nm.case_id = n.case_id AND nm.note_id = n.note_id
                WHERE n.case_id = ?
            """
            if not include_archived:
                sql += " AND COALESCE(nm.is_archived, 0) = 0"
            sql += " ORDER BY n.created_at ASC, n.ref ASC"
            rows = conn.execute(sql, (case_id,)).fetchall()
            return [self._row_to_note_record(r) for r in rows]
        finally:
            self.workspace.db._release_connection(conn)

    def get_note_revision(
        self,
        case_id: str,
        note_ref: str,
        revision_number: int,
    ) -> NoteRevision:
        conn = self.workspace.db.connect()
        try:
            note_row = self._get_note_row_conn(conn, case_id, note_ref)
            rev_row = conn.execute(
                """
                SELECT * FROM note_revisions
                WHERE case_id = ? AND note_id = ? AND revision_number = ?
                """,
                (case_id, note_row["note_id"], revision_number),
            ).fetchone()
            if rev_row is None:
                raise RevisionNotFoundError(
                    f"Revision {revision_number} not found for note '{note_ref}' in case '{case_id}'."
                )
            return self._row_to_note_revision(rev_row, str(note_row["ref"]))
        finally:
            self.workspace.db._release_connection(conn)

    def list_note_revisions(self, case_id: str, note_ref: str) -> list[NoteRevision]:
        conn = self.workspace.db.connect()
        try:
            note_row = self._get_note_row_conn(conn, case_id, note_ref)
            rows = conn.execute(
                """
                SELECT * FROM note_revisions
                WHERE case_id = ? AND note_id = ?
                ORDER BY revision_number ASC
                """,
                (case_id, note_row["note_id"]),
            ).fetchall()
            return [self._row_to_note_revision(r, str(note_row["ref"])) for r in rows]
        finally:
            self.workspace.db._release_connection(conn)

    # ------------------------------------------------------------------
    # C2.3 & C2.4 — Structured Context Records & Verified Reference Linking
    # ------------------------------------------------------------------

    def create_context_record(
        self,
        case_id: str,
        category: str,
        content: str,
        *,
        attribution: str | None = None,
        source_note_ref: str | None = None,
        source_revision: int | None = None,
        source_excerpt: str | None = None,
        temporal_expression: str | None = None,
        normalized_time: str | None = None,
        temporal_precision: str | None = None,
        references: list[tuple[str, str] | dict[str, Any]] | None = None,
        created_by: str | None = None,
    ) -> ContextRecord:
        if category not in CONTEXT_CATEGORIES:
            raise ValidationError(f"Invalid context category {category!r}. Must be one of {CONTEXT_CATEGORIES}.")
        if not isinstance(content, str) or not content.strip():
            raise ValidationError("Context record content must be a non-empty string.")
        if temporal_precision is not None and temporal_precision not in TEMPORAL_PRECISIONS:
            raise ValidationError(
                f"Invalid temporal_precision {temporal_precision!r}. Must be one of {TEMPORAL_PRECISIONS}."
            )

        resolved_actor = (created_by or "investigator").strip() or "investigator"

        with self.workspace.db.transaction() as conn:
            self._require_open_case_conn(conn, case_id)

            source_note_id: str | None = None
            resolved_rev: int | None = source_revision
            if source_note_ref is not None:
                note_row = self._get_note_row_conn(conn, case_id, source_note_ref)
                source_note_id = str(note_row["note_id"])
                if resolved_rev is None:
                    resolved_rev = int(note_row["current_revision"])
                rev_row = conn.execute(
                    """
                    SELECT text FROM note_revisions
                    WHERE case_id = ? AND note_id = ? AND revision_number = ?
                    """,
                    (case_id, source_note_id, resolved_rev),
                ).fetchone()
                if rev_row is None:
                    raise RevisionNotFoundError(
                        f"Revision {resolved_rev} not found for note '{source_note_ref}'."
                    )
                if source_excerpt is not None:
                    excerpt_clean = source_excerpt.strip()
                    if not excerpt_clean or excerpt_clean not in str(rev_row["text"]):
                        raise ValidationError(
                            f"source_excerpt {source_excerpt!r} was not found in {source_note_ref} revision {resolved_rev}."
                        )

            record_ref = self._create_context_record_conn(
                conn=conn,
                case_id=case_id,
                category=category,
                content=content,
                attribution=attribution,
                source_note_id=source_note_id,
                source_note_ref=source_note_ref,
                source_revision=resolved_rev,
                source_excerpt=source_excerpt,
                temporal_expression=temporal_expression,
                normalized_time=normalized_time,
                temporal_precision=temporal_precision,
                references=references,
                created_by=resolved_actor,
            )

        return self.get_context_record(case_id, record_ref)

    def update_context_record(
        self,
        case_id: str,
        record_ref: str,
        *,
        category: Any = _UNSET,
        content: Any = _UNSET,
        attribution: Any = _UNSET,
        temporal_expression: Any = _UNSET,
        normalized_time: Any = _UNSET,
        temporal_precision: Any = _UNSET,
    ) -> ContextRecord:
        with self.workspace.db.transaction() as conn:
            self._require_open_case_conn(conn, case_id)
            row = self._get_context_row_conn(conn, case_id, record_ref)
            if row["status"] != "active":
                raise ValidationError(
                    f"Cannot update context record '{record_ref}' with status '{row['status']}'."
                )

            new_cat = row["category"] if category is _UNSET else category
            if new_cat not in CONTEXT_CATEGORIES:
                raise ValidationError(f"Invalid context category {new_cat!r}.")

            new_content = row["content"] if content is _UNSET else content
            if not isinstance(new_content, str) or not new_content.strip():
                raise ValidationError("Context record content must be a non-empty string.")

            new_attr = row["attribution"] if attribution is _UNSET else attribution
            new_texp = row["temporal_expression"] if temporal_expression is _UNSET else temporal_expression
            new_ntime = row["normalized_time"] if normalized_time is _UNSET else normalized_time
            new_tprec = row["temporal_precision"] if temporal_precision is _UNSET else temporal_precision
            if new_tprec is not None and new_tprec not in TEMPORAL_PRECISIONS:
                raise ValidationError(f"Invalid temporal_precision {new_tprec!r}.")

            now = utc_now_iso()
            conn.execute(
                """
                UPDATE case_context_entries
                SET category = ?, content = ?, attribution = ?, temporal_expression = ?,
                    normalized_time = ?, temporal_precision = ?, updated_at = ?
                WHERE case_id = ? AND record_id = ?
                """,
                (
                    new_cat,
                    new_content,
                    new_attr,
                    new_texp,
                    new_ntime,
                    new_tprec,
                    now,
                    case_id,
                    row["record_id"],
                ),
            )
            conn.execute(
                """
                UPDATE context_records
                SET category = ?, title = ?, summary = ?, updated_at = ?
                WHERE case_id = ? AND record_id = ?
                """,
                (
                    _BASE_CATEGORY_MAP[new_cat],
                    new_cat,
                    new_content,
                    now,
                    case_id,
                    row["record_id"],
                ),
            )

        return self.get_context_record(case_id, record_ref)

    def withdraw_context_record(self, case_id: str, record_ref: str) -> ContextRecord:
        now = utc_now_iso()
        with self.workspace.db.transaction() as conn:
            self._require_open_case_conn(conn, case_id)
            row = self._get_context_row_conn(conn, case_id, record_ref)
            record_id = str(row["record_id"])
            conn.execute(
                "UPDATE case_context_entries SET status = 'withdrawn', updated_at = ? WHERE case_id = ? AND record_id = ?",
                (now, case_id, record_id),
            )
            conn.execute(
                "UPDATE context_records SET status = ?, updated_at = ? WHERE case_id = ? AND record_id = ?",
                (_BASE_STATUS_MAP["withdrawn"], now, case_id, record_id),
            )
            self._propagate_context_withdraw_stale_conn(conn, case_id, record_id, record_ref, now)

        return self.get_context_record(case_id, record_ref)

    def get_context_record(self, case_id: str, record_ref: str) -> ContextRecord:
        conn = self.workspace.db.connect()
        try:
            row = self._get_context_row_conn(conn, case_id, record_ref)
            refs = self._list_references_conn(conn, case_id, str(row["record_id"]))
            return self._row_to_context_record(row, refs)
        finally:
            self.workspace.db._release_connection(conn)

    def list_context_records(
        self,
        case_id: str,
        *,
        category: str | None = None,
        status: str | None = "active",
        source_note_ref: str | None = None,
    ) -> list[ContextRecord]:
        self.open_case(case_id)
        if category is not None and category not in CONTEXT_CATEGORIES:
            raise ValidationError(f"Invalid context category {category!r}.")
        conn = self.workspace.db.connect()
        try:
            sql = "SELECT * FROM case_context_entries WHERE case_id = ?"
            params: list[Any] = [case_id]
            if category is not None:
                sql += " AND category = ?"
                params.append(category)
            if status is not None:
                sql += " AND status = ?"
                params.append(status)
            if source_note_ref is not None:
                sql += " AND source_note_ref = ?"
                params.append(source_note_ref)
            sql += " ORDER BY created_at ASC, ref ASC"
            rows = conn.execute(sql, tuple(params)).fetchall()
            out: list[ContextRecord] = []
            for row in rows:
                refs = self._list_references_conn(conn, case_id, str(row["record_id"]))
                out.append(self._row_to_context_record(row, refs))
            return out
        finally:
            self.workspace.db._release_connection(conn)

    def link_reference(
        self,
        case_id: str,
        record_ref: str,
        target_type: str,
        target_ref: str,
        *,
        relation: str = "associated",
        created_by: str | None = None,
    ) -> ContextReference:
        if target_type not in REFERENCE_TARGET_TYPES:
            raise ReferenceResolutionError(
                f"Unsupported target_type {target_type!r}. Must be one of {REFERENCE_TARGET_TYPES}."
            )
        if not isinstance(target_ref, str) or not target_ref.strip():
            raise ReferenceResolutionError("target_ref must be a non-empty string.")
        resolved_actor = (created_by or "investigator").strip() or "investigator"

        with self.workspace.db.transaction() as conn:
            self._require_open_case_conn(conn, case_id)
            rec_row = self._get_context_row_conn(conn, case_id, record_ref)
            record_id = str(rec_row["record_id"])
            if target_type == "context" and target_ref == record_ref:
                raise ReferenceResolutionError(f"Self-linking context record '{record_ref}' is forbidden.")
            ref_obj = self._insert_reference_conn(
                conn=conn,
                case_id=case_id,
                record_id=record_id,
                target_type=target_type,
                target_ref=target_ref,
                relation=relation,
                created_by=resolved_actor,
            )
        return ref_obj

    def unlink_reference(
        self,
        case_id: str,
        record_ref: str,
        target_type: str,
        target_ref: str,
    ) -> bool:
        with self.workspace.db.transaction() as conn:
            self._require_open_case_conn(conn, case_id)
            rec_row = self._get_context_row_conn(conn, case_id, record_ref)
            record_id = str(rec_row["record_id"])
            cur = conn.execute(
                """
                DELETE FROM case_context_links
                WHERE case_id = ? AND context_record_id = ? AND target_type = ? AND target_ref = ?
                """,
                (case_id, record_id, target_type, target_ref),
            )
            conn.execute(
                """
                DELETE FROM context_references
                WHERE case_id = ? AND record_id = ? AND target_ref = ?
                """,
                (case_id, record_id, target_ref),
            )
            return cur.rowcount > 0

    def list_references(self, case_id: str, record_ref: str) -> list[ContextReference]:
        conn = self.workspace.db.connect()
        try:
            rec_row = self._get_context_row_conn(conn, case_id, record_ref)
            return list(self._list_references_conn(conn, case_id, str(rec_row["record_id"])))
        finally:
            self.workspace.db._release_connection(conn)

    def list_stale_items(self, case_id: str) -> list[dict[str, Any]]:
        """List stale-propagation marks recorded for extraction candidates or timeline events."""
        self.open_case(case_id)
        conn = self.workspace.db.connect()
        try:
            rows = conn.execute(
                "SELECT * FROM case_context_stale_links WHERE case_id = ? ORDER BY marked_at ASC",
                (case_id,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            self.workspace.db._release_connection(conn)

    # ------------------------------------------------------------------
    # Internal Helpers
    # ------------------------------------------------------------------

    def _require_open_case_conn(self, conn: sqlite3.Connection, case_id: str) -> sqlite3.Row:
        row = conn.execute("SELECT * FROM cases WHERE case_id = ?", (case_id,)).fetchone()
        if row is None:
            raise RecordNotFoundError(f"Case '{case_id}' not found.")
        c2_status = _db_status_to_c2(str(row["status"]))
        if c2_status != "open":
            raise ArchivedCaseError(
                f"Case '{case_id}' is '{c2_status}' and cannot be modified until reopened."
            )
        return row

    def _get_note_row_conn(self, conn: sqlite3.Connection, case_id: str, note_ref: str) -> sqlite3.Row:
        row = conn.execute(
            """
            SELECT n.*, nr.text AS current_content,
                   COALESCE(nm.author, nr.author) AS author,
                   COALESCE(nm.is_archived, 0) AS is_archived
            FROM notes n
            JOIN note_revisions nr
              ON nr.case_id = n.case_id
             AND nr.note_id = n.note_id
             AND nr.revision_number = n.current_revision
            LEFT JOIN case_context_note_meta nm
              ON nm.case_id = n.case_id AND nm.note_id = n.note_id
            WHERE n.case_id = ? AND n.ref = ?
            """,
            (case_id, note_ref),
        ).fetchone()
        if row is None:
            raise RecordNotFoundError(f"Note '{note_ref}' not found in case '{case_id}'.")
        return row

    def _get_context_row_conn(
        self, conn: sqlite3.Connection, case_id: str, record_ref: str
    ) -> sqlite3.Row:
        row = conn.execute(
            "SELECT * FROM case_context_entries WHERE case_id = ? AND ref = ?",
            (case_id, record_ref),
        ).fetchone()
        if row is None:
            raise RecordNotFoundError(f"Context record '{record_ref}' not found in case '{case_id}'.")
        return row

    def _verify_target_exists_conn(
        self,
        conn: sqlite3.Connection,
        case_id: str,
        target_type: str,
        target_ref: str,
    ) -> None:
        table_map = {
            "note": "notes",
            "photo": "photos",
            "detection": "detections",
            "evidence": "evidence",
            "timeline": "timeline_events",
            "context": "case_context_entries",
        }
        table = table_map.get(target_type)
        if table is None:
            raise ReferenceResolutionError(f"Unsupported target_type {target_type!r}.")
        row = conn.execute(
            f"SELECT 1 FROM {table} WHERE case_id = ? AND ref = ?",
            (case_id, target_ref),
        ).fetchone()
        if row is None:
            raise ReferenceResolutionError(
                f"Target {target_type} reference '{target_ref}' does not exist in case '{case_id}'."
            )

    def _insert_reference_conn(
        self,
        *,
        conn: sqlite3.Connection,
        case_id: str,
        record_id: str,
        target_type: str,
        target_ref: str,
        relation: str,
        created_by: str,
    ) -> ContextReference:
        self._verify_target_exists_conn(conn, case_id, target_type, target_ref)
        dup = conn.execute(
            """
            SELECT 1 FROM case_context_links
            WHERE case_id = ? AND context_record_id = ? AND target_type = ? AND target_ref = ?
            """,
            (case_id, record_id, target_type, target_ref),
        ).fetchone()
        if dup is not None:
            raise ValidationError(
                f"Duplicate reference link ({target_type}, '{target_ref}') already exists on context record."
            )

        link_id = f"lnk_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        conn.execute(
            """
            INSERT INTO case_context_links (
                link_id, case_id, context_record_id, target_type, target_ref, relation, verified, created_by, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)
            """,
            (link_id, case_id, record_id, target_type, target_ref, relation, created_by, now),
        )
        try:
            conn.execute(
                """
                INSERT INTO context_references (
                    link_id, case_id, record_id, target_ref, relation, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (link_id, case_id, record_id, target_ref, relation, now),
            )
        except sqlite3.IntegrityError as exc:
            raise IntegrityViolationError(f"Failed to record context_reference: {exc}") from exc

        return ContextReference(
            link_id=link_id,
            case_id=case_id,
            context_record_id=record_id,
            target_type=target_type,
            target_ref=target_ref,
            relation=relation,
            verified=True,
            created_by=created_by,
            created_at=now,
        )

    def _create_context_record_conn(
        self,
        *,
        conn: sqlite3.Connection,
        case_id: str,
        category: str,
        content: str,
        attribution: str | None,
        source_note_id: str | None,
        source_note_ref: str | None,
        source_revision: int | None,
        source_excerpt: str | None,
        temporal_expression: str | None,
        normalized_time: str | None,
        temporal_precision: str | None,
        references: list[tuple[str, str] | dict[str, Any]] | None,
        created_by: str,
    ) -> str:
        record_ref = self.workspace.db.allocate_ref(conn, case_id, "context_record", "context.C")
        record_id = f"ctx_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()

        conn.execute(
            """
            INSERT INTO case_context_entries (
                record_id, case_id, ref, category, content, attribution,
                source_note_id, source_note_ref, source_revision, source_excerpt,
                temporal_expression, normalized_time, temporal_precision,
                origin, original_candidate_id, status, created_by, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'manual', NULL, 'active', ?, ?, ?)
            """,
            (
                record_id,
                case_id,
                record_ref,
                category,
                content,
                attribution,
                source_note_id,
                source_note_ref,
                source_revision,
                source_excerpt,
                temporal_expression,
                normalized_time,
                temporal_precision,
                created_by,
                now,
                now,
            ),
        )
        metadata_json = json.dumps(
            {
                "c2_category": category,
                "attribution": attribution,
                "source_note_ref": source_note_ref,
                "source_revision": source_revision,
                "temporal_precision": temporal_precision,
            },
            ensure_ascii=False,
        )
        conn.execute(
            """
            INSERT INTO context_records (
                record_id, case_id, ref, category, title, summary, origin, status,
                metadata_json, created_by, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'manual', 'active', ?, ?, ?, ?)
            """,
            (
                record_id,
                case_id,
                record_ref,
                _BASE_CATEGORY_MAP[category],
                category,
                content,
                metadata_json,
                created_by,
                now,
                now,
            ),
        )

        if references:
            for item in references:
                if isinstance(item, tuple) and len(item) == 2:
                    t_type, t_ref = item
                    rel = "associated"
                elif isinstance(item, dict):
                    t_type = str(item.get("target_type", ""))
                    t_ref = str(item.get("target_ref", ""))
                    rel = str(item.get("relation", "associated"))
                else:
                    raise ValidationError(f"Invalid reference specification: {item!r}")
                if t_type == "context" and t_ref == record_ref:
                    raise ReferenceResolutionError(f"Self-linking context record '{record_ref}' is forbidden.")
                self._insert_reference_conn(
                    conn=conn,
                    case_id=case_id,
                    record_id=record_id,
                    target_type=t_type,
                    target_ref=t_ref,
                    relation=rel,
                    created_by=created_by,
                )

        return record_ref

    def _propagate_note_edit_stale_conn(
        self,
        conn: sqlite3.Connection,
        case_id: str,
        note_id: str,
        note_ref: str,
        new_revision: int,
        now: str,
    ) -> None:
        cand_rows = conn.execute(
            """
            SELECT ec.candidate_id
            FROM extraction_candidates ec
            JOIN extraction_runs er
              ON er.case_id = ec.case_id AND er.extraction_run_id = ec.extraction_run_id
            WHERE ec.case_id = ?
              AND ec.review_status = 'pending'
              AND (er.note_id = ? OR ec.source_ref = ?)
            """,
            (case_id, note_id, note_ref),
        ).fetchall()
        for row in cand_rows:
            conn.execute(
                """
                INSERT OR IGNORE INTO case_context_stale_links (
                    stale_id, case_id, target_table, target_id, source_ref, source_revision, reason, marked_at
                ) VALUES (?, ?, 'extraction_candidates', ?, ?, ?, ?, ?)
                """,
                (
                    f"stl_{uuid.uuid4().hex[:12]}",
                    case_id,
                    str(row["candidate_id"]),
                    note_ref,
                    new_revision - 1,
                    f"Source note {note_ref} updated to revision {new_revision}.",
                    now,
                ),
            )

        tl_rows = conn.execute(
            """
            SELECT DISTINCT te.event_id
            FROM timeline_events te
            JOIN timeline_sources ts
              ON ts.case_id = te.case_id AND ts.event_id = te.event_id
            WHERE te.case_id = ?
              AND te.status = 'active'
              AND (ts.source_ref = ? OR ts.source_ref LIKE ?)
            """,
            (case_id, note_ref, f"{note_ref}@%"),
        ).fetchall()
        for row in tl_rows:
            conn.execute(
                """
                INSERT OR IGNORE INTO case_context_stale_links (
                    stale_id, case_id, target_table, target_id, source_ref, source_revision, reason, marked_at
                ) VALUES (?, ?, 'timeline_events', ?, ?, ?, ?, ?)
                """,
                (
                    f"stl_{uuid.uuid4().hex[:12]}",
                    case_id,
                    str(row["event_id"]),
                    note_ref,
                    new_revision - 1,
                    f"Source note {note_ref} updated to revision {new_revision}.",
                    now,
                ),
            )

    def _propagate_context_withdraw_stale_conn(
        self,
        conn: sqlite3.Connection,
        case_id: str,
        record_id: str,
        record_ref: str,
        now: str,
    ) -> None:
        tl_rows = conn.execute(
            """
            SELECT DISTINCT te.event_id
            FROM timeline_events te
            JOIN timeline_sources ts
              ON ts.case_id = te.case_id AND ts.event_id = te.event_id
            WHERE te.case_id = ?
              AND te.status = 'active'
              AND ts.source_ref IN (?, ?)
            """,
            (case_id, record_ref, record_id),
        ).fetchall()
        for row in tl_rows:
            conn.execute(
                """
                INSERT OR IGNORE INTO case_context_stale_links (
                    stale_id, case_id, target_table, target_id, source_ref, source_revision, reason, marked_at
                ) VALUES (?, ?, 'timeline_events', ?, ?, NULL, ?, ?)
                """,
                (
                    f"stl_{uuid.uuid4().hex[:12]}",
                    case_id,
                    str(row["event_id"]),
                    record_ref,
                    f"Supporting context record {record_ref} was withdrawn.",
                    now,
                ),
            )

    def _list_references_conn(
        self, conn: sqlite3.Connection, case_id: str, record_id: str
    ) -> tuple[ContextReference, ...]:
        rows = conn.execute(
            """
            SELECT * FROM case_context_links
            WHERE case_id = ? AND context_record_id = ?
            ORDER BY created_at ASC, link_id ASC
            """,
            (case_id, record_id),
        ).fetchall()
        return tuple(
            ContextReference(
                link_id=str(r["link_id"]),
                case_id=str(r["case_id"]),
                context_record_id=str(r["context_record_id"]),
                target_type=str(r["target_type"]),
                target_ref=str(r["target_ref"]),
                relation=str(r["relation"]),
                verified=bool(r["verified"]),
                created_by=str(r["created_by"]),
                created_at=str(r["created_at"]),
            )
            for r in rows
        )

    @staticmethod
    def _dict_to_case_record(raw: dict[str, Any]) -> CaseRecord:
        return CaseRecord(
            case_id=str(raw["case_id"]),
            title=str(raw["title"]),
            case_type=raw.get("case_type"),
            description=raw.get("description"),
            location=raw.get("location"),
            investigator=raw.get("investigator"),
            incident_start=raw.get("incident_start"),
            incident_end=raw.get("incident_end"),
            rooms_covered=tuple(raw.get("rooms_covered") or ()),
            status=_db_status_to_c2(str(raw["status"])),
            created_at=str(raw["created_at"]),
            updated_at=str(raw["updated_at"]),
        )

    @staticmethod
    def _row_to_note_record(row: sqlite3.Row) -> NoteRecord:
        return NoteRecord(
            note_id=str(row["note_id"]),
            case_id=str(row["case_id"]),
            ref=str(row["ref"]),
            note_type=str(row["note_type"]),
            current_revision=int(row["current_revision"]),
            current_content=str(row["current_content"]),
            author=str(row["author"]),
            is_archived=bool(row["is_archived"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    @staticmethod
    def _row_to_note_revision(row: sqlite3.Row, note_ref: str) -> NoteRevision:
        return NoteRevision(
            revision_id=str(row["revision_id"]),
            case_id=str(row["case_id"]),
            note_id=str(row["note_id"]),
            note_ref=note_ref,
            revision_number=int(row["revision_number"]),
            content=str(row["text"]),
            content_sha256=str(row["content_sha256"]),
            author=str(row["author"]),
            change_reason=row["change_reason"],
            created_at=str(row["created_at"]),
        )

    @staticmethod
    def _row_to_context_record(
        row: sqlite3.Row, references: tuple[ContextReference, ...]
    ) -> ContextRecord:
        return ContextRecord(
            record_id=str(row["record_id"]),
            case_id=str(row["case_id"]),
            ref=str(row["ref"]),
            category=str(row["category"]),
            content=str(row["content"]),
            attribution=row["attribution"],
            source_note_id=row["source_note_id"],
            source_note_ref=row["source_note_ref"],
            source_revision=row["source_revision"],
            source_excerpt=row["source_excerpt"],
            temporal_expression=row["temporal_expression"],
            normalized_time=row["normalized_time"],
            temporal_precision=row["temporal_precision"],
            origin=str(row["origin"]),
            original_candidate_id=row["original_candidate_id"],
            status=str(row["status"]),
            created_by=str(row["created_by"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            references=references,
        )
