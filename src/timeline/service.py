"""Deterministic, LLM-free Timeline service (Phase C5)."""

from __future__ import annotations

import json
import sqlite3
import uuid
from typing import Any

from src.persistence.database import utc_now_iso
from src.persistence.exceptions import RecordNotFoundError
from src.persistence.workspace import InvestigationWorkspace
from src.timeline.models import TimelineEvent, TimelineView
from src.timeline.normalizer import intervals_overlap, normalize_temporal_expression

_C5_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS c5_timeline_events (
    scoped_event_id TEXT PRIMARY KEY,
    event_id TEXT NOT NULL,
    case_id TEXT NOT NULL,
    ref TEXT NOT NULL,
    description TEXT NOT NULL,
    original_expression TEXT NOT NULL,
    normalized_start TEXT,
    normalized_end TEXT,
    temporal_precision TEXT NOT NULL CHECK (
        temporal_precision IN ('exact', 'approximate', 'date_only', 'interval', 'relative', 'unknown')
    ),
    sort_key TEXT,
    attribution TEXT,
    source_ref TEXT NOT NULL,
    source_revision INTEGER NOT NULL CHECK (source_revision >= 1),
    evidence_refs_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'stale', 'superseded')),
    source_context_ref TEXT,
    source_context_record_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (case_id, event_id),
    UNIQUE (case_id, ref),
    FOREIGN KEY (case_id) REFERENCES cases(case_id) ON DELETE RESTRICT
);
"""

_BASE_PRECISION_MAP: dict[str, str] = {
    "exact": "exact",
    "approximate": "approximate",
    "date_only": "window",
    "interval": "window",
    "relative": "unknown",
    "unknown": "unknown",
}

_BASE_STATUS_MAP: dict[str, str] = {
    "active": "active",
    "stale": "disputed",
    "superseded": "superseded",
}


def _scoped_pk(case_id: str, local_id: str) -> str:
    return f"{case_id}::{local_id}"


def _event_num_key(event_id: str) -> tuple[int, str]:
    digits = event_id.lstrip("T")
    return (int(digits) if digits.isdigit() else 0, event_id)


class TimelineService:
    """Derives and queries deterministic timelines strictly from active ContextRecords."""

    def __init__(self, workspace: InvestigationWorkspace) -> None:
        self.workspace = workspace
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        conn = self.workspace.db.connect()
        try:
            with self.workspace.db.transaction(conn):
                for stmt in _C5_SCHEMA_SQL.strip().split(";"):
                    s = stmt.strip()
                    if s:
                        conn.execute(s + ";")
        finally:
            self.workspace.db._release_connection(conn)

    def regenerate_timeline(self, case_id: str) -> TimelineView:
        """Deterministically derive/update timeline events from active temporal ContextRecords."""
        self.workspace.get_case(case_id)
        now = utc_now_iso()

        with self.workspace.db.transaction() as conn:
            self._sync_stale_marks_conn(conn, case_id, now)

            # Read ONLY active confirmed ContextRecords with temporal info
            ctx_rows = conn.execute(
                """
                SELECT * FROM case_context_entries
                WHERE case_id = ?
                  AND status = 'active'
                  AND origin IN ('manual', 'llm_accepted', 'llm_corrected')
                  AND (
                      (temporal_expression IS NOT NULL AND TRIM(temporal_expression) != '')
                      OR category = 'temporal_information'
                  )
                ORDER BY rowid ASC
                """,
                (case_id,),
            ).fetchall()

            existing_rows = conn.execute(
                "SELECT * FROM c5_timeline_events WHERE case_id = ?",
                (case_id,),
            ).fetchall()
            by_ctx_id: dict[str, sqlite3.Row] = {
                str(r["source_context_record_id"]): r
                for r in existing_rows
                if r["source_context_record_id"] is not None
            }

            active_ctx_ids: set[str] = set()

            for ctx in ctx_rows:
                ctx_id = str(ctx["record_id"])
                ctx_ref = str(ctx["ref"])
                active_ctx_ids.add(ctx_id)

                # Resolve ONLY confirmed evidence refs (never unreviewed detection refs)
                ev_rows = conn.execute(
                    """
                    SELECT target_ref FROM case_context_links
                    WHERE case_id = ? AND context_record_id = ? AND target_type = 'evidence'
                    ORDER BY created_at ASC, target_ref ASC
                    """,
                    (case_id, ctx_id),
                ).fetchall()
                ev_refs = [str(r["target_ref"]) for r in ev_rows]
                ev_refs_json = json.dumps(ev_refs, ensure_ascii=False)

                expr = ctx["temporal_expression"] or ctx["normalized_time"] or ""
                norm = normalize_temporal_expression(
                    expr,
                    declared_precision=ctx["temporal_precision"],
                    declared_normalized=ctx["normalized_time"],
                )

                description = str(ctx["content"]).strip()
                attribution = ctx["attribution"]
                source_ref = str(ctx["source_note_ref"] or ctx_ref)
                source_rev = int(ctx["source_revision"] or 1)

                existing = by_ctx_id.get(ctx_id)
                if existing is not None:
                    scoped_id = str(existing["scoped_event_id"])
                    event_id = str(existing["event_id"])
                    unchanged = (
                        str(existing["status"]) == "active"
                        and str(existing["description"]) == description
                        and str(existing["original_expression"]) == norm.original_expression
                        and existing["normalized_start"] == norm.normalized_start
                        and existing["normalized_end"] == norm.normalized_end
                        and str(existing["temporal_precision"]) == norm.precision
                        and existing["sort_key"] == norm.sort_key
                        and existing["attribution"] == attribution
                        and str(existing["source_ref"]) == source_ref
                        and int(existing["source_revision"]) == source_rev
                        and str(existing["evidence_refs_json"]) == ev_refs_json
                    )
                    if unchanged:
                        continue

                    conn.execute(
                        """
                        UPDATE c5_timeline_events
                        SET description = ?, original_expression = ?, normalized_start = ?,
                            normalized_end = ?, temporal_precision = ?, sort_key = ?,
                            attribution = ?, source_ref = ?, source_revision = ?,
                            evidence_refs_json = ?, status = 'active', updated_at = ?
                        WHERE scoped_event_id = ?
                        """,
                        (
                            description,
                            norm.original_expression,
                            norm.normalized_start,
                            norm.normalized_end,
                            norm.precision,
                            norm.sort_key,
                            attribution,
                            source_ref,
                            source_rev,
                            ev_refs_json,
                            now,
                            scoped_id,
                        ),
                    )
                    conn.execute(
                        """
                        UPDATE timeline_events
                        SET event_time = ?, time_end = ?, temporal_precision = ?,
                            description = ?, status = 'active', updated_at = ?
                        WHERE case_id = ? AND event_id = ?
                        """,
                        (
                            norm.normalized_start or norm.original_expression,
                            norm.normalized_end,
                            _BASE_PRECISION_MAP[norm.precision],
                            description,
                            now,
                            case_id,
                            scoped_id,
                        ),
                    )
                    conn.execute(
                        "DELETE FROM case_context_stale_links WHERE case_id = ? AND target_table = 'timeline_events' AND target_id = ?",
                        (case_id, scoped_id),
                    )
                    self._ensure_timeline_sources_conn(conn, case_id, scoped_id, source_ref, ctx_ref, now)
                else:
                    event_id = self.workspace.db.allocate_ref(conn, case_id, "timeline_event", "T")
                    ref = f"timeline.{event_id}"
                    scoped_id = _scoped_pk(case_id, event_id)

                    conn.execute(
                        """
                        INSERT INTO c5_timeline_events (
                            scoped_event_id, event_id, case_id, ref, description,
                            original_expression, normalized_start, normalized_end,
                            temporal_precision, sort_key, attribution, source_ref,
                            source_revision, evidence_refs_json, status,
                            source_context_ref, source_context_record_id,
                            created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, ?, ?)
                        """,
                        (
                            scoped_id,
                            event_id,
                            case_id,
                            ref,
                            description,
                            norm.original_expression,
                            norm.normalized_start,
                            norm.normalized_end,
                            norm.precision,
                            norm.sort_key,
                            attribution,
                            source_ref,
                            source_rev,
                            ev_refs_json,
                            ctx_ref,
                            ctx_id,
                            now,
                            now,
                        ),
                    )
                    conn.execute(
                        """
                        INSERT INTO timeline_events (
                            event_id, case_id, ref, event_time, time_end, temporal_precision,
                            description, status, created_by, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, 'active', 'timeline_service', ?, ?)
                        """,
                        (
                            scoped_id,
                            case_id,
                            ref,
                            norm.normalized_start or norm.original_expression,
                            norm.normalized_end,
                            _BASE_PRECISION_MAP[norm.precision],
                            description,
                            now,
                            now,
                        ),
                    )
                    self._ensure_timeline_sources_conn(conn, case_id, scoped_id, source_ref, ctx_ref, now)

            # Supersede events whose backing ContextRecord is no longer active temporal
            for row in existing_rows:
                ctx_id = row["source_context_record_id"]
                if ctx_id is not None and str(ctx_id) not in active_ctx_ids and row["status"] != "superseded":
                    scoped_id = str(row["scoped_event_id"])
                    conn.execute(
                        "UPDATE c5_timeline_events SET status = 'superseded', updated_at = ? WHERE scoped_event_id = ?",
                        (now, scoped_id),
                    )
                    conn.execute(
                        "UPDATE timeline_events SET status = 'superseded', updated_at = ? WHERE case_id = ? AND event_id = ?",
                        (now, case_id, scoped_id),
                    )

        return self.get_timeline(case_id)

    def get_timeline(self, case_id: str) -> TimelineView:
        """Return chronological, unresolved, overlapping, stale, and superseded timeline views."""
        self.workspace.get_case(case_id)
        now = utc_now_iso()
        with self.workspace.db.transaction() as conn:
            self._sync_stale_marks_conn(conn, case_id, now)
            rows = conn.execute(
                "SELECT * FROM c5_timeline_events WHERE case_id = ?",
                (case_id,),
            ).fetchall()

        events = [self._row_to_event(r) for r in rows]
        active = [e for e in events if e.status == "active"]
        ordered = sorted(
            [e for e in active if e.sort_key is not None],
            key=lambda e: (str(e.sort_key), _event_num_key(e.event_id)),
        )
        unresolved = sorted(
            [e for e in active if e.sort_key is None],
            key=lambda e: _event_num_key(e.event_id),
        )
        stale = sorted(
            [e for e in events if e.status == "stale"],
            key=lambda e: _event_num_key(e.event_id),
        )
        superseded = sorted(
            [e for e in events if e.status == "superseded"],
            key=lambda e: _event_num_key(e.event_id),
        )

        overlaps: list[tuple[str, str]] = []
        for i in range(len(ordered)):
            for j in range(i + 1, len(ordered)):
                if intervals_overlap(ordered[i], ordered[j]):
                    overlaps.append((ordered[i].ref, ordered[j].ref))

        return TimelineView(
            case_id=case_id,
            ordered_events=tuple(ordered),
            unresolved_events=tuple(unresolved),
            overlapping_pairs=tuple(overlaps),
            stale_events=tuple(stale),
            superseded_events=tuple(superseded),
        )

    def get_event(self, case_id: str, event_ref: str) -> TimelineEvent:
        self.workspace.get_case(case_id)
        now = utc_now_iso()
        with self.workspace.db.transaction() as conn:
            self._sync_stale_marks_conn(conn, case_id, now)
            row = conn.execute(
                "SELECT * FROM c5_timeline_events WHERE case_id = ? AND (ref = ? OR event_id = ?)",
                (case_id, event_ref, event_ref),
            ).fetchone()
            if row is None:
                raise RecordNotFoundError(f"Timeline event '{event_ref}' not found in case '{case_id}'.")
            return self._row_to_event(row)

    def list_events(self, case_id: str, *, include_inactive: bool = False) -> list[TimelineEvent]:
        self.workspace.get_case(case_id)
        now = utc_now_iso()
        with self.workspace.db.transaction() as conn:
            self._sync_stale_marks_conn(conn, case_id, now)
            sql = "SELECT * FROM c5_timeline_events WHERE case_id = ?"
            if not include_inactive:
                sql += " AND status = 'active'"
            rows = conn.execute(sql, (case_id,)).fetchall()
        events = [self._row_to_event(r) for r in rows]
        return sorted(events, key=lambda e: _event_num_key(e.event_id))

    # ------------------------------------------------------------------
    # Internal Helpers
    # ------------------------------------------------------------------

    def _sync_stale_marks_conn(self, conn: sqlite3.Connection, case_id: str, now: str) -> None:
        stale_rows = conn.execute(
            """
            SELECT target_id FROM case_context_stale_links
            WHERE case_id = ? AND target_table = 'timeline_events'
            """,
            (case_id,),
        ).fetchall()
        for r in stale_rows:
            target_id = str(r["target_id"])
            conn.execute(
                """
                UPDATE c5_timeline_events
                SET status = 'stale', updated_at = ?
                WHERE case_id = ? AND scoped_event_id = ? AND status = 'active'
                """,
                (now, case_id, target_id),
            )
            conn.execute(
                """
                UPDATE timeline_events
                SET status = ?, updated_at = ?
                WHERE case_id = ? AND event_id = ? AND status = 'active'
                """,
                (_BASE_STATUS_MAP["stale"], now, case_id, target_id),
            )

    def _ensure_timeline_sources_conn(
        self,
        conn: sqlite3.Connection,
        case_id: str,
        scoped_event_id: str,
        source_ref: str,
        ctx_ref: str,
        now: str,
    ) -> None:
        for label, s_ref in (("note" if source_ref.startswith("notes.") else "context", source_ref), ("context_record", ctx_ref)):
            exists = conn.execute(
                "SELECT 1 FROM timeline_sources WHERE case_id = ? AND event_id = ? AND source_ref = ?",
                (case_id, scoped_event_id, s_ref),
            ).fetchone()
            if exists is None:
                conn.execute(
                    """
                    INSERT INTO timeline_sources (
                        source_id, case_id, event_id, source_label, source_ref, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (f"ts_{uuid.uuid4().hex[:12]}", case_id, scoped_event_id, label, s_ref, now),
                )

    @staticmethod
    def _row_to_event(row: sqlite3.Row) -> TimelineEvent:
        return TimelineEvent(
            event_id=str(row["event_id"]),
            case_id=str(row["case_id"]),
            ref=str(row["ref"]),
            description=str(row["description"]),
            original_expression=str(row["original_expression"]),
            normalized_start=row["normalized_start"],
            normalized_end=row["normalized_end"],
            temporal_precision=str(row["temporal_precision"]),
            sort_key=row["sort_key"],
            attribution=row["attribution"],
            source_ref=str(row["source_ref"]),
            source_revision=int(row["source_revision"]),
            evidence_refs=tuple(json.loads(row["evidence_refs_json"] or "[]")),
            status=str(row["status"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            source_context_ref=row["source_context_ref"],
            source_context_record_id=row["source_context_record_id"],
        )
