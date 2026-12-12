"""Hybrid Python-LLM Case Context Extraction & Investigator Review service (Phase C3)."""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Callable
from typing import Any

from src.case_context.exceptions import (
    ArchivedCaseError,
    ReferenceResolutionError,
    ValidationError,
)
from src.case_context.extraction_models import (
    CANDIDATE_REVIEW_STATUSES,
    EXTRACTION_RUN_STATUSES,
    ExtractionCandidate,
    ExtractionRun,
    ExtractionRunResult,
    ExtractionValidationSummary,
    TemporalExtraction,
)
from src.case_context.extraction_validator import (
    ExtractionSchemaError,
    build_extraction_payload,
    validate_extraction_response,
)
from src.case_context.extractor import ContextExtractorBackend
from src.case_context.models import CONTEXT_CATEGORIES, TEMPORAL_PRECISIONS, ContextRecord
from src.case_context.service import CaseContextService
from src.persistence.database import utc_now_iso
from src.persistence.exceptions import RecordNotFoundError
from src.persistence.workspace import InvestigationWorkspace

_UNSET: Any = object()

_C3_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS c3_extraction_runs (
    extraction_run_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    note_id TEXT NOT NULL,
    note_ref TEXT NOT NULL,
    source_revision INTEGER NOT NULL CHECK (source_revision >= 1),
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    input_sha256 TEXT NOT NULL,
    status TEXT NOT NULL CHECK (
        status IN ('pending', 'completed', 'failed', 'rate_limited', 'invalid_response')
    ),
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    latency_ms REAL NOT NULL DEFAULT 0.0,
    error_message TEXT,
    created_at TEXT NOT NULL,
    completed_at TEXT,
    UNIQUE (case_id, extraction_run_id),
    FOREIGN KEY (case_id) REFERENCES cases(case_id) ON DELETE RESTRICT,
    FOREIGN KEY (case_id, note_id) REFERENCES notes(case_id, note_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS c3_extraction_candidates (
    candidate_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    extraction_run_id TEXT NOT NULL,
    source_note_id TEXT NOT NULL,
    source_note_ref TEXT NOT NULL,
    source_revision INTEGER NOT NULL CHECK (source_revision >= 1),
    category TEXT NOT NULL,
    content TEXT NOT NULL,
    attribution TEXT,
    source_excerpt TEXT NOT NULL,
    temporal_json TEXT,
    evidence_refs_json TEXT NOT NULL DEFAULT '[]',
    review_status TEXT NOT NULL DEFAULT 'pending' CHECK (
        review_status IN ('pending', 'accepted', 'corrected', 'rejected', 'stale')
    ),
    reviewed_by TEXT,
    review_reason TEXT,
    committed_record_id TEXT,
    created_at TEXT NOT NULL,
    reviewed_at TEXT,
    UNIQUE (case_id, candidate_id),
    FOREIGN KEY (case_id) REFERENCES cases(case_id) ON DELETE RESTRICT,
    FOREIGN KEY (case_id, extraction_run_id) REFERENCES c3_extraction_runs(case_id, extraction_run_id) ON DELETE RESTRICT,
    FOREIGN KEY (case_id, source_note_id) REFERENCES notes(case_id, note_id) ON DELETE RESTRICT
);
"""

_BASE_RUN_STATUS_MAP: dict[str, str] = {
    "pending": "pending",
    "completed": "completed",
    "failed": "failed",
    "rate_limited": "failed",
    "invalid_response": "failed",
}


class ContextExtractionService:
    """Orchestrates note extraction runs, grounding validation, and investigator review."""

    def __init__(
        self,
        workspace: InvestigationWorkspace,
        context_service: CaseContextService,
        backend: ContextExtractorBackend,
    ) -> None:
        self.workspace = workspace
        self.context_service = context_service
        self.backend = backend
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        conn = self.workspace.db.connect()
        try:
            with self.workspace.db.transaction(conn):
                for stmt in _C3_SCHEMA_SQL.strip().split(";"):
                    s = stmt.strip()
                    if s:
                        conn.execute(s + ";")
        finally:
            self.workspace.db._release_connection(conn)

    def extract_note(
        self,
        case_id: str,
        note_ref: str,
        *,
        actor: str = "investigator",
        force: bool = False,
        _before_commit_hook: Callable[[], None] | None = None,
    ) -> ExtractionRunResult:
        """Run or reuse hybrid context extraction for a single note revision."""
        case_rec = self.context_service.open_case(case_id)
        if case_rec.status != "open":
            raise ArchivedCaseError(
                f"Case '{case_id}' is '{case_rec.status}' and cannot run extraction."
            )

        note_rec = self.context_service.get_note(case_id, note_ref)
        if note_rec.is_archived:
            raise ValidationError(f"Cannot extract archived note '{note_ref}'.")

        target_revision = note_rec.current_revision
        note_rev = self.context_service.get_note_revision(case_id, note_ref, target_revision)

        # C3.7 Idempotency check
        if not force:
            existing = self._find_completed_run(case_id, note_rec.note_id, target_revision)
            if existing is not None:
                cands = tuple(self.list_candidates(case_id, run_id=existing.extraction_run_id))
                return ExtractionRunResult(
                    run=existing,
                    candidates=cands,
                    validation=ExtractionValidationSummary(
                        received_count=len(cands),
                        accepted_count=len(cands),
                        dropped_count=0,
                        drop_reasons={},
                        warnings=(),
                    ),
                    reused_existing=True,
                )

        known_evidence, valid_ev_refs = self._load_known_evidence(case_id)
        existing_ctx = self.context_service.list_context_records(case_id, status="active")
        payload, input_sha256 = build_extraction_payload(
            case_rec, note_rev, known_evidence, existing_ctx
        )

        now = utc_now_iso()
        with self.workspace.db.transaction() as conn:
            run_id = self.workspace.db.allocate_ref(conn, case_id, "extraction_run", "EXT", pad=3)
            conn.execute(
                """
                INSERT INTO c3_extraction_runs (
                    extraction_run_id, case_id, note_id, note_ref, source_revision,
                    provider, model, prompt_version, input_sha256, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)
                """,
                (
                    run_id,
                    case_id,
                    note_rec.note_id,
                    note_ref,
                    target_revision,
                    self.backend.provider,
                    self.backend.model,
                    self.backend.prompt_version,
                    input_sha256,
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO extraction_runs (
                    extraction_run_id, case_id, note_id, provider, model, status, created_at
                ) VALUES (?, ?, ?, ?, ?, 'pending', ?)
                """,
                (run_id, case_id, note_rec.note_id, self.backend.provider, self.backend.model, now),
            )

        backend_res = self.backend.extract(payload, note_content=note_rev.content)

        if _before_commit_hook is not None:
            _before_commit_hook()

        completed_at = utc_now_iso()
        if backend_res.status != "completed":
            self._finalize_failed_run(
                case_id=case_id,
                run_id=run_id,
                status=backend_res.status,
                prompt_tokens=backend_res.prompt_tokens,
                completion_tokens=backend_res.completion_tokens,
                latency_ms=backend_res.latency_ms,
                error_message=backend_res.error_message,
                completed_at=completed_at,
            )
            run_obj = self._get_run(case_id, run_id)
            return ExtractionRunResult(
                run=run_obj,
                candidates=(),
                validation=ExtractionValidationSummary(0, 0, 0, {}, ()),
                reused_existing=False,
            )

        try:
            validated_items, val_summary = validate_extraction_response(
                backend_res.parsed_payload,
                expected_source_ref=note_ref,
                expected_source_revision=target_revision,
                note_content=note_rev.content,
                valid_evidence_refs=valid_ev_refs,
            )
        except ExtractionSchemaError as exc:
            self._finalize_failed_run(
                case_id=case_id,
                run_id=run_id,
                status="invalid_response",
                prompt_tokens=backend_res.prompt_tokens,
                completion_tokens=backend_res.completion_tokens,
                latency_ms=backend_res.latency_ms,
                error_message=str(exc),
                completed_at=completed_at,
            )
            run_obj = self._get_run(case_id, run_id)
            return ExtractionRunResult(
                run=run_obj,
                candidates=(),
                validation=ExtractionValidationSummary(0, 0, 0, {"schema_error": 1}, (str(exc),)),
                reused_existing=False,
            )

        with self.workspace.db.transaction() as conn:
            latest_row = conn.execute(
                "SELECT current_revision FROM notes WHERE case_id = ? AND note_id = ?",
                (case_id, note_rec.note_id),
            ).fetchone()
            latest_rev = int(latest_row["current_revision"]) if latest_row else target_revision
            initial_cand_status = "stale" if latest_rev > target_revision else "pending"

            if force:
                conn.execute(
                    """
                    UPDATE c3_extraction_candidates
                    SET review_status = 'stale'
                    WHERE case_id = ? AND source_note_id = ? AND source_revision = ? AND review_status = 'pending'
                    """,
                    (case_id, note_rec.note_id, target_revision),
                )

            for item in validated_items:
                cand_id = f"cand_{uuid.uuid4().hex[:12]}"
                temp_json = (
                    json.dumps(item["temporal_information"], ensure_ascii=False)
                    if item["temporal_information"] is not None
                    else None
                )
                ev_refs_json = json.dumps(item["evidence_refs"], ensure_ascii=False)
                conn.execute(
                    """
                    INSERT INTO c3_extraction_candidates (
                        candidate_id, case_id, extraction_run_id, source_note_id, source_note_ref,
                        source_revision, category, content, attribution, source_excerpt,
                        temporal_json, evidence_refs_json, review_status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cand_id,
                        case_id,
                        run_id,
                        note_rec.note_id,
                        note_ref,
                        target_revision,
                        item["category"],
                        item["content"],
                        item["attribution"],
                        item["source_excerpt"],
                        temp_json,
                        ev_refs_json,
                        initial_cand_status,
                        completed_at,
                    ),
                )
                base_review = "pending" if initial_cand_status == "pending" else "rejected"
                conn.execute(
                    """
                    INSERT INTO extraction_candidates (
                        candidate_id, case_id, extraction_run_id, category, title, summary,
                        source_ref, review_status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cand_id,
                        case_id,
                        run_id,
                        item["category"],
                        item["category"],
                        item["content"],
                        note_ref,
                        base_review,
                        completed_at,
                    ),
                )

            conn.execute(
                """
                UPDATE c3_extraction_runs
                SET status = 'completed', prompt_tokens = ?, completion_tokens = ?,
                    latency_ms = ?, completed_at = ?
                WHERE case_id = ? AND extraction_run_id = ?
                """,
                (
                    backend_res.prompt_tokens,
                    backend_res.completion_tokens,
                    backend_res.latency_ms,
                    completed_at,
                    case_id,
                    run_id,
                ),
            )
            conn.execute(
                """
                UPDATE extraction_runs
                SET status = 'completed', prompt_tokens = ?, completion_tokens = ?,
                    latency_ms = ?, completed_at = ?
                WHERE case_id = ? AND extraction_run_id = ?
                """,
                (
                    backend_res.prompt_tokens,
                    backend_res.completion_tokens,
                    backend_res.latency_ms,
                    completed_at,
                    case_id,
                    run_id,
                ),
            )

        run_obj = self._get_run(case_id, run_id)
        cands = tuple(self.list_candidates(case_id, run_id=run_id))
        return ExtractionRunResult(
            run=run_obj,
            candidates=cands,
            validation=val_summary,
            reused_existing=False,
        )

    def list_extraction_runs(
        self, case_id: str, *, note_ref: str | None = None
    ) -> list[ExtractionRun]:
        self.context_service.open_case(case_id)
        conn = self.workspace.db.connect()
        try:
            sql = "SELECT * FROM c3_extraction_runs WHERE case_id = ?"
            params: list[Any] = [case_id]
            if note_ref is not None:
                sql += " AND note_ref = ?"
                params.append(note_ref)
            sql += " ORDER BY created_at ASC, extraction_run_id ASC"
            rows = conn.execute(sql, tuple(params)).fetchall()
            return [self._row_to_run(r) for r in rows]
        finally:
            self.workspace.db._release_connection(conn)

    def list_candidates(
        self,
        case_id: str,
        *,
        note_ref: str | None = None,
        run_id: str | None = None,
        review_status: str | None = None,
    ) -> list[ExtractionCandidate]:
        self.context_service.open_case(case_id)
        if review_status is not None and review_status not in CANDIDATE_REVIEW_STATUSES:
            raise ValidationError(f"Invalid review_status {review_status!r}.")
        conn = self.workspace.db.connect()
        try:
            # Sync any stale marks recorded by CaseContextService.edit_note
            stale_ids = {
                str(r["target_id"])
                for r in conn.execute(
                    "SELECT target_id FROM case_context_stale_links WHERE case_id = ? AND target_table = 'extraction_candidates'",
                    (case_id,),
                ).fetchall()
            }
            if stale_ids:
                with self.workspace.db.transaction(conn):
                    for cid in stale_ids:
                        conn.execute(
                            "UPDATE c3_extraction_candidates SET review_status = 'stale' WHERE case_id = ? AND candidate_id = ? AND review_status = 'pending'",
                            (case_id, cid),
                        )

            sql = "SELECT * FROM c3_extraction_candidates WHERE case_id = ?"
            params: list[Any] = [case_id]
            if note_ref is not None:
                sql += " AND source_note_ref = ?"
                params.append(note_ref)
            if run_id is not None:
                sql += " AND extraction_run_id = ?"
                params.append(run_id)
            if review_status is not None:
                sql += " AND review_status = ?"
                params.append(review_status)
            sql += " ORDER BY rowid ASC"
            rows = conn.execute(sql, tuple(params)).fetchall()
            return [self._row_to_candidate(r) for r in rows]
        finally:
            self.workspace.db._release_connection(conn)

    def accept_candidate(
        self,
        case_id: str,
        candidate_id: str,
        *,
        actor: str = "investigator",
    ) -> ContextRecord:
        """Accept a pending candidate and commit it to ContextRecord (origin='llm_accepted')."""
        return self._commit_reviewed_candidate(
            case_id=case_id,
            candidate_id=candidate_id,
            actor=actor,
            origin="llm_accepted",
            new_status="accepted",
            category=None,
            content=None,
            attribution=_UNSET,
            temporal_expression=_UNSET,
            normalized_time=_UNSET,
            temporal_precision=_UNSET,
            evidence_refs=None,
            reason=None,
        )

    def correct_candidate(
        self,
        case_id: str,
        candidate_id: str,
        *,
        actor: str = "investigator",
        category: str | None = None,
        content: str | None = None,
        attribution: Any = _UNSET,
        temporal_expression: Any = _UNSET,
        normalized_time: Any = _UNSET,
        temporal_precision: Any = _UNSET,
        evidence_refs: list[str] | None = None,
        reason: str | None = None,
    ) -> ContextRecord:
        """Commit a corrected ContextRecord while preserving original machine candidate unchanged."""
        return self._commit_reviewed_candidate(
            case_id=case_id,
            candidate_id=candidate_id,
            actor=actor,
            origin="llm_corrected",
            new_status="corrected",
            category=category,
            content=content,
            attribution=attribution,
            temporal_expression=temporal_expression,
            normalized_time=normalized_time,
            temporal_precision=temporal_precision,
            evidence_refs=evidence_refs,
            reason=reason,
        )

    def reject_candidate(
        self,
        case_id: str,
        candidate_id: str,
        *,
        actor: str = "investigator",
        reason: str | None = None,
    ) -> ExtractionCandidate:
        """Reject a pending candidate without creating any ContextRecord."""
        now = utc_now_iso()
        with self.workspace.db.transaction() as conn:
            self.context_service._require_open_case_conn(conn, case_id)
            cand = self._get_pending_candidate_conn(conn, case_id, candidate_id)
            conn.execute(
                """
                UPDATE c3_extraction_candidates
                SET review_status = 'rejected', reviewed_by = ?, review_reason = ?, reviewed_at = ?
                WHERE case_id = ? AND candidate_id = ?
                """,
                (actor, reason, now, case_id, cand.candidate_id),
            )
            conn.execute(
                """
                UPDATE extraction_candidates
                SET review_status = 'rejected', reviewed_by = ?, review_reason = ?, reviewed_at = ?
                WHERE case_id = ? AND candidate_id = ?
                """,
                (actor, reason, now, case_id, cand.candidate_id),
            )
        return self._get_candidate(case_id, candidate_id)

    def _commit_reviewed_candidate(
        self,
        *,
        case_id: str,
        candidate_id: str,
        actor: str,
        origin: str,
        new_status: str,
        category: str | None,
        content: str | None,
        attribution: Any,
        temporal_expression: Any,
        normalized_time: Any,
        temporal_precision: Any,
        evidence_refs: list[str] | None,
        reason: str | None,
    ) -> ContextRecord:
        now = utc_now_iso()
        with self.workspace.db.transaction() as conn:
            self.context_service._require_open_case_conn(conn, case_id)
            cand = self._get_pending_candidate_conn(conn, case_id, candidate_id)

            final_cat = category if category is not None else cand.category
            if final_cat not in CONTEXT_CATEGORIES:
                raise ValidationError(f"Invalid context category {final_cat!r}.")

            final_content = content if content is not None else cand.content
            if not isinstance(final_content, str) or not final_content.strip():
                raise ValidationError("Context content must be non-empty.")

            final_attr = cand.attribution if attribution is _UNSET else attribution
            orig_temp = cand.temporal_information
            final_texp = (orig_temp.original_expression if orig_temp else None) if temporal_expression is _UNSET else temporal_expression
            final_ntime = (orig_temp.normalized_time if orig_temp else None) if normalized_time is _UNSET else normalized_time
            final_tprec = (orig_temp.precision if orig_temp else None) if temporal_precision is _UNSET else temporal_precision
            if final_tprec is not None and final_tprec not in TEMPORAL_PRECISIONS:
                raise ValidationError(f"Invalid temporal_precision {final_tprec!r}.")

            final_ev_refs = list(evidence_refs) if evidence_refs is not None else list(cand.evidence_refs)
            refs_payload: list[tuple[str, str]] = [("note", cand.source_note_ref)]
            for ev_ref in final_ev_refs:
                self.context_service._verify_target_exists_conn(conn, case_id, "evidence", ev_ref)
                refs_payload.append(("evidence", ev_ref))

            record_ref = self.workspace.db.allocate_ref(conn, case_id, "context_record", "context.C")
            record_id = f"ctx_{uuid.uuid4().hex[:12]}"

            conn.execute(
                """
                INSERT INTO case_context_entries (
                    record_id, case_id, ref, category, content, attribution,
                    source_note_id, source_note_ref, source_revision, source_excerpt,
                    temporal_expression, normalized_time, temporal_precision,
                    origin, original_candidate_id, status, created_by, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, ?)
                """,
                (
                    record_id,
                    case_id,
                    record_ref,
                    final_cat,
                    final_content.strip(),
                    final_attr,
                    cand.source_note_id,
                    cand.source_note_ref,
                    cand.source_revision,
                    cand.source_excerpt,
                    final_texp,
                    final_ntime,
                    final_tprec,
                    origin,
                    cand.candidate_id,
                    actor,
                    now,
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO context_records (
                    record_id, case_id, ref, category, title, summary, origin, status,
                    metadata_json, created_by, created_at, updated_at
                ) VALUES (?, ?, ?, 'observation', ?, ?, 'extracted', 'active', ?, ?, ?, ?)
                """,
                (
                    record_id,
                    case_id,
                    record_ref,
                    final_cat,
                    final_content.strip(),
                    json.dumps({"origin": origin, "candidate_id": cand.candidate_id}, ensure_ascii=False),
                    actor,
                    now,
                    now,
                ),
            )

            for t_type, t_ref in refs_payload:
                self.context_service._insert_reference_conn(
                    conn=conn,
                    case_id=case_id,
                    record_id=record_id,
                    target_type=t_type,
                    target_ref=t_ref,
                    relation="grounded_in" if t_type == "note" else "associated",
                    created_by=actor,
                )

            conn.execute(
                """
                UPDATE c3_extraction_candidates
                SET review_status = ?, reviewed_by = ?, review_reason = ?,
                    committed_record_id = ?, reviewed_at = ?
                WHERE case_id = ? AND candidate_id = ?
                """,
                (new_status, actor, reason, record_id, now, case_id, cand.candidate_id),
            )
            base_review = "accepted" if new_status == "accepted" else "edited"
            conn.execute(
                """
                UPDATE extraction_candidates
                SET review_status = ?, reviewed_by = ?, review_reason = ?,
                    accepted_record_id = ?, reviewed_at = ?
                WHERE case_id = ? AND candidate_id = ?
                """,
                (base_review, actor, reason, record_id, now, case_id, cand.candidate_id),
            )

        return self.context_service.get_context_record(case_id, record_ref)

    def _get_pending_candidate_conn(
        self, conn: sqlite3.Connection, case_id: str, candidate_id: str
    ) -> ExtractionCandidate:
        row = conn.execute(
            "SELECT * FROM c3_extraction_candidates WHERE case_id = ? AND candidate_id = ?",
            (case_id, candidate_id),
        ).fetchone()
        if row is None:
            raise RecordNotFoundError(f"Extraction candidate '{candidate_id}' not found in case '{case_id}'.")
        stale = conn.execute(
            "SELECT 1 FROM case_context_stale_links WHERE case_id = ? AND target_table = 'extraction_candidates' AND target_id = ?",
            (case_id, candidate_id),
        ).fetchone()
        if stale is not None and row["review_status"] == "pending":
            conn.execute(
                "UPDATE c3_extraction_candidates SET review_status = 'stale' WHERE case_id = ? AND candidate_id = ?",
                (case_id, candidate_id),
            )
            raise ValidationError(f"Candidate '{candidate_id}' is stale and cannot be reviewed.")
        if row["review_status"] != "pending":
            raise ValidationError(
                f"Candidate '{candidate_id}' has status '{row['review_status']}' and cannot be reviewed."
            )
        return self._row_to_candidate(row)

    def _finalize_failed_run(
        self,
        *,
        case_id: str,
        run_id: str,
        status: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: float,
        error_message: str | None,
        completed_at: str,
    ) -> None:
        if status not in EXTRACTION_RUN_STATUSES:
            status = "failed"
        with self.workspace.db.transaction() as conn:
            conn.execute(
                """
                UPDATE c3_extraction_runs
                SET status = ?, prompt_tokens = ?, completion_tokens = ?,
                    latency_ms = ?, error_message = ?, completed_at = ?
                WHERE case_id = ? AND extraction_run_id = ?
                """,
                (status, prompt_tokens, completion_tokens, latency_ms, error_message, completed_at, case_id, run_id),
            )
            conn.execute(
                """
                UPDATE extraction_runs
                SET status = ?, prompt_tokens = ?, completion_tokens = ?,
                    latency_ms = ?, error_message = ?, completed_at = ?
                WHERE case_id = ? AND extraction_run_id = ?
                """,
                (
                    _BASE_RUN_STATUS_MAP.get(status, "failed"),
                    prompt_tokens,
                    completion_tokens,
                    latency_ms,
                    error_message,
                    completed_at,
                    case_id,
                    run_id,
                ),
            )

    def _find_completed_run(
        self, case_id: str, note_id: str, source_revision: int
    ) -> ExtractionRun | None:
        conn = self.workspace.db.connect()
        try:
            row = conn.execute(
                """
                SELECT * FROM c3_extraction_runs
                WHERE case_id = ? AND note_id = ? AND source_revision = ? AND status = 'completed'
                ORDER BY created_at DESC LIMIT 1
                """,
                (case_id, note_id, source_revision),
            ).fetchone()
            return self._row_to_run(row) if row is not None else None
        finally:
            self.workspace.db._release_connection(conn)

    def _get_run(self, case_id: str, run_id: str) -> ExtractionRun:
        conn = self.workspace.db.connect()
        try:
            row = conn.execute(
                "SELECT * FROM c3_extraction_runs WHERE case_id = ? AND extraction_run_id = ?",
                (case_id, run_id),
            ).fetchone()
            if row is None:
                raise RecordNotFoundError(f"Extraction run '{run_id}' not found.")
            return self._row_to_run(row)
        finally:
            self.workspace.db._release_connection(conn)

    def _get_candidate(self, case_id: str, candidate_id: str) -> ExtractionCandidate:
        conn = self.workspace.db.connect()
        try:
            row = conn.execute(
                "SELECT * FROM c3_extraction_candidates WHERE case_id = ? AND candidate_id = ?",
                (case_id, candidate_id),
            ).fetchone()
            if row is None:
                raise RecordNotFoundError(f"Extraction candidate '{candidate_id}' not found.")
            return self._row_to_candidate(row)
        finally:
            self.workspace.db._release_connection(conn)

    def _load_known_evidence(self, case_id: str) -> tuple[list[dict[str, Any]], set[str]]:
        conn = self.workspace.db.connect()
        try:
            rows = conn.execute(
                "SELECT ref, label, description FROM evidence WHERE case_id = ? ORDER BY ref ASC",
                (case_id,),
            ).fetchall()
            items = [dict(r) for r in rows]
            refs = {str(r["ref"]) for r in rows}
            return items, refs
        finally:
            self.workspace.db._release_connection(conn)

    @staticmethod
    def _row_to_run(row: sqlite3.Row) -> ExtractionRun:
        return ExtractionRun(
            extraction_run_id=str(row["extraction_run_id"]),
            case_id=str(row["case_id"]),
            note_id=str(row["note_id"]),
            note_ref=str(row["note_ref"]),
            source_revision=int(row["source_revision"]),
            provider=str(row["provider"]),
            model=str(row["model"]),
            prompt_version=str(row["prompt_version"]),
            input_sha256=str(row["input_sha256"]),
            status=str(row["status"]),
            prompt_tokens=int(row["prompt_tokens"]),
            completion_tokens=int(row["completion_tokens"]),
            latency_ms=float(row["latency_ms"]),
            error_message=row["error_message"],
            created_at=str(row["created_at"]),
            completed_at=row["completed_at"],
        )

    @staticmethod
    def _row_to_candidate(row: sqlite3.Row) -> ExtractionCandidate:
        temp_raw = json.loads(row["temporal_json"]) if row["temporal_json"] else None
        temp_obj = (
            TemporalExtraction(
                original_expression=str(temp_raw["original_expression"]),
                normalized_time=temp_raw.get("normalized_time"),
                precision=str(temp_raw["precision"]),
            )
            if temp_raw is not None
            else None
        )
        ev_refs = tuple(json.loads(row["evidence_refs_json"] or "[]"))
        return ExtractionCandidate(
            candidate_id=str(row["candidate_id"]),
            case_id=str(row["case_id"]),
            extraction_run_id=str(row["extraction_run_id"]),
            source_note_id=str(row["source_note_id"]),
            source_note_ref=str(row["source_note_ref"]),
            source_revision=int(row["source_revision"]),
            category=str(row["category"]),
            content=str(row["content"]),
            attribution=row["attribution"],
            source_excerpt=str(row["source_excerpt"]),
            temporal_information=temp_obj,
            evidence_refs=ev_refs,
            review_status=str(row["review_status"]),
            reviewed_by=row["reviewed_by"],
            review_reason=row["review_reason"],
            committed_record_id=row["committed_record_id"],
            created_at=str(row["created_at"]),
            reviewed_at=row["reviewed_at"],
        )
