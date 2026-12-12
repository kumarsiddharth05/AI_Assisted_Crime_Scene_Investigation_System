"""Analytical integration service wrapping frozen Module 1 pipeline (Phase C6)."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass
from typing import Any

from src.analysis.pipeline import run_pipeline
from src.case_context.prompt_builder import CaseContextPromptBuilder
from src.persistence.database import utc_now_iso
from src.persistence.exceptions import RecordNotFoundError
from src.persistence.workspace import InvestigationWorkspace

_C6_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS c6_analysis_runs (
    scoped_analysis_id TEXT PRIMARY KEY,
    analysis_id TEXT NOT NULL,
    case_id TEXT NOT NULL,
    context_sha256 TEXT NOT NULL,
    context_snapshot_json TEXT NOT NULL,
    provider TEXT,
    model TEXT,
    requested_category TEXT NOT NULL,
    status TEXT NOT NULL,
    result_state TEXT NOT NULL,
    tier_a_flags_json TEXT NOT NULL DEFAULT '[]',
    stats_json TEXT NOT NULL DEFAULT '{}',
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (case_id, analysis_id),
    FOREIGN KEY (case_id) REFERENCES cases(case_id) ON DELETE RESTRICT
);
"""


def _scoped_pk(case_id: str, local_id: str) -> str:
    return f"{case_id}::{local_id}"


@dataclass(frozen=True)
class PersistedFinding:
    """Immutable Tier B validated finding stored in analysis_findings."""

    finding_id: str
    case_id: str
    analysis_id: str
    suggestion_id: str
    category: str
    severity: str
    description: str
    evidence_refs: tuple[str, ...]
    raw_finding: dict[str, Any]
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["evidence_refs"] = list(self.evidence_refs)
        return data


@dataclass(frozen=True)
class PersistedAnalysisRun:
    """Immutable analysis snapshot and findings with historical-vs-current state flag."""

    analysis_id: str
    case_id: str
    context_sha256: str
    context_snapshot: dict[str, Any]
    provider: str | None
    model: str | None
    requested_category: str
    status: str
    result_state: str
    tier_a_flags: tuple[dict[str, Any], ...]
    stats: dict[str, Any]
    findings: tuple[PersistedFinding, ...]
    created_by: str
    created_at: str
    is_current_state: bool

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["tier_a_flags"] = list(self.tier_a_flags)
        data["findings"] = [f.to_dict() for f in self.findings]
        return data


class CaseAnalysisService:
    """Executes frozen Module 1 analysis over SQLite-built case_context snapshots."""

    def __init__(
        self,
        workspace: InvestigationWorkspace,
        prompt_builder: CaseContextPromptBuilder | None = None,
    ) -> None:
        self.workspace = workspace
        self.prompt_builder = prompt_builder or CaseContextPromptBuilder(workspace)
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        conn = self.workspace.db.connect()
        try:
            with self.workspace.db.transaction(conn):
                for stmt in _C6_SCHEMA_SQL.strip().split(";"):
                    s = stmt.strip()
                    if s:
                        conn.execute(s + ";")
        finally:
            self.workspace.db._release_connection(conn)

    def run_analysis(
        self,
        case_id: str,
        *,
        tier_b_types: list[str] | None = None,
        all_types: bool = False,
        tier_a_only: bool = False,
        client: Any = None,
        config: Any = None,
        actor: str = "investigator",
        token_budget: int | None = None,
    ) -> PersistedAnalysisRun:
        """Build & validate case_context, run frozen Module 1 pipeline, and persist snapshot."""
        built = self.prompt_builder.build_case_context(
            case_id,
            token_budget=token_budget,
            enforce_budget=True,
        )

        pipeline_res = run_pipeline(
            built.case_context,
            client=client,
            config=config,
            tier_b_types=tier_b_types,
            all_types=all_types,
            tier_a_only=tier_a_only,
            write_audit=False,
        )

        tier_a_flags = list(pipeline_res.tier_a_flags)
        suggestions = list(pipeline_res.tier_b_suggestions)
        outcomes = list(pipeline_res.invocation_outcomes)
        selected_cats = list(pipeline_res.get("selected_categories", []))
        gate_status = str(pipeline_res.get("gate_status", ""))
        status = str(pipeline_res.status or "success")

        if tier_a_only:
            result_state = "tier_a_only"
            requested_category = "tier_a_only"
        elif status == "failure":
            result_state = "failed"
            requested_category = ",".join(selected_cats or (tier_b_types or ["auto"]))
        elif not selected_cats and gate_status == "gate_skipped":
            result_state = "gate_blocked"
            requested_category = ",".join(tier_b_types or ["auto"])
        elif suggestions:
            result_state = "findings_returned"
            requested_category = ",".join(selected_cats)
        else:
            result_state = "no_findings"
            requested_category = ",".join(selected_cats or (tier_b_types or ["auto"]))

        provider: str | None = None
        model: str | None = None
        for out in outcomes:
            if out.get("provider"):
                provider = str(out["provider"])
            if out.get("model"):
                model = str(out["model"])
            if provider and model:
                break
        if provider is None and client is not None and getattr(client, "config", None) is not None:
            provider = getattr(client.config, "provider", None)
            model = getattr(client.config, "model", None)
        if provider is None and config is not None:
            provider = getattr(config, "provider", None)
            model = getattr(config, "model", None)

        now = utc_now_iso()
        snapshot_json = json.dumps(built.case_context, ensure_ascii=False)
        flags_json = json.dumps(tier_a_flags, ensure_ascii=False)
        stats_json = json.dumps(pipeline_res.stats, ensure_ascii=False)
        selected_json = json.dumps(selected_cats, ensure_ascii=False)

        with self.workspace.db.transaction() as conn:
            analysis_id = self.workspace.db.allocate_ref(conn, case_id, "analysis_run", "ANL", pad=3)
            scoped_anl = _scoped_pk(case_id, analysis_id)

            conn.execute(
                """
                INSERT INTO c6_analysis_runs (
                    scoped_analysis_id, analysis_id, case_id, context_sha256,
                    context_snapshot_json, provider, model, requested_category,
                    status, result_state, tier_a_flags_json, stats_json,
                    created_by, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    scoped_anl,
                    analysis_id,
                    case_id,
                    built.context_sha256,
                    snapshot_json,
                    provider,
                    model,
                    requested_category,
                    status,
                    result_state,
                    flags_json,
                    stats_json,
                    actor,
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO analysis_runs (
                    analysis_id, case_id, context_hash, status, gate_status,
                    selected_categories_json, stats_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    scoped_anl,
                    case_id,
                    built.context_sha256,
                    status,
                    gate_status or result_state,
                    selected_json,
                    stats_json,
                    now,
                ),
            )

            for idx, sug in enumerate(suggestions, start=1):
                sug_id = f"S{idx:03d}"
                local_finding_id = f"{analysis_id}_{sug_id}"
                scoped_finding_id = _scoped_pk(case_id, local_finding_id)
                ev_refs = list(sug.get("evidence_refs", []))
                raw_payload = dict(sug)
                raw_payload["suggestion_id"] = sug_id
                conn.execute(
                    """
                    INSERT INTO analysis_findings (
                        finding_id, case_id, analysis_id, engine, category_or_rule,
                        severity, summary, evidence_refs_json, reasoning,
                        suggested_action, validator_status, created_at
                    ) VALUES (?, ?, ?, 'tier_b', ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        scoped_finding_id,
                        case_id,
                        scoped_anl,
                        str(sug.get("type", "")),
                        str(sug.get("severity", "low")),
                        str(sug.get("summary", "")),
                        json.dumps(ev_refs, ensure_ascii=False),
                        json.dumps(raw_payload, ensure_ascii=False),
                        sug.get("suggested_action"),
                        sug.get("validator_status"),
                        now,
                    ),
                )

        return self.get_analysis_run(case_id, analysis_id)

    def get_analysis_run(self, case_id: str, analysis_id: str) -> PersistedAnalysisRun:
        """Retrieve a persisted analysis run with live is_current_state comparison."""
        current_sha = self.prompt_builder.build_case_context(
            case_id, enforce_budget=False
        ).context_sha256

        conn = self.workspace.db.connect()
        try:
            row = conn.execute(
                "SELECT * FROM c6_analysis_runs WHERE case_id = ? AND analysis_id = ?",
                (case_id, analysis_id),
            ).fetchone()
            if row is None:
                raise RecordNotFoundError(
                    f"Analysis run '{analysis_id}' not found in case '{case_id}'."
                )
            return self._load_run_from_row(conn, row, current_sha)
        finally:
            self.workspace.db._release_connection(conn)

    def list_analysis_runs(self, case_id: str) -> list[PersistedAnalysisRun]:
        """List all persisted analysis runs for a case with live is_current_state flags."""
        current_sha = self.prompt_builder.build_case_context(
            case_id, enforce_budget=False
        ).context_sha256

        conn = self.workspace.db.connect()
        try:
            rows = conn.execute(
                "SELECT * FROM c6_analysis_runs WHERE case_id = ? ORDER BY rowid ASC",
                (case_id,),
            ).fetchall()
            return [self._load_run_from_row(conn, r, current_sha) for r in rows]
        finally:
            self.workspace.db._release_connection(conn)

    def _load_run_from_row(
        self,
        conn: sqlite3.Connection,
        row: sqlite3.Row,
        current_sha256: str,
    ) -> PersistedAnalysisRun:
        case_id = str(row["case_id"])
        analysis_id = str(row["analysis_id"])
        scoped_anl = str(row["scoped_analysis_id"])

        finding_rows = conn.execute(
            "SELECT * FROM analysis_findings WHERE case_id = ? AND analysis_id = ? ORDER BY rowid ASC",
            (case_id, scoped_anl),
        ).fetchall()
        findings: list[PersistedFinding] = []
        for f_row in finding_rows:
            raw_finding = json.loads(f_row["reasoning"])
            sug_id = str(raw_finding.get("suggestion_id", ""))
            findings.append(
                PersistedFinding(
                    finding_id=str(f_row["finding_id"]).split("::", 1)[-1],
                    case_id=case_id,
                    analysis_id=analysis_id,
                    suggestion_id=sug_id,
                    category=str(f_row["category_or_rule"]),
                    severity=str(f_row["severity"]),
                    description=str(f_row["summary"]),
                    evidence_refs=tuple(json.loads(f_row["evidence_refs_json"] or "[]")),
                    raw_finding=raw_finding,
                    created_at=str(f_row["created_at"]),
                )
            )

        ctx_sha = str(row["context_sha256"])
        return PersistedAnalysisRun(
            analysis_id=analysis_id,
            case_id=case_id,
            context_sha256=ctx_sha,
            context_snapshot=json.loads(row["context_snapshot_json"]),
            provider=row["provider"],
            model=row["model"],
            requested_category=str(row["requested_category"]),
            status=str(row["status"]),
            result_state=str(row["result_state"]),
            tier_a_flags=tuple(json.loads(row["tier_a_flags_json"] or "[]")),
            stats=json.loads(row["stats_json"] or "{}"),
            findings=tuple(findings),
            created_by=str(row["created_by"]),
            created_at=str(row["created_at"]),
            is_current_state=(ctx_sha == current_sha256),
        )
