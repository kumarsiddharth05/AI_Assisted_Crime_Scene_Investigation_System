"""SQLite persistence repository for Module 6 reports and immutable revisions."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from src.persistence import InvestigationWorkspace
from src.persistence.exceptions import RecordNotFoundError
from src.reporting.models import ReportRecord, ReportRevisionRecord


class ReportRepository:
    """Read/write persistence repository for reports & report_revisions tables only."""

    def __init__(self, workspace: InvestigationWorkspace) -> None:
        self.workspace = workspace

    def require_case(self, case_id: str) -> None:
        conn = self.workspace.db.connect()
        try:
            row = conn.execute("SELECT 1 FROM cases WHERE case_id = ?", (case_id,)).fetchone()
            if row is None:
                raise RecordNotFoundError(f"Case '{case_id}' not found.")
        finally:
            self.workspace.db._release_connection(conn)

    @staticmethod
    def _row_to_revision(row: sqlite3.Row, *, is_current_state: bool = True) -> ReportRevisionRecord:
        return ReportRevisionRecord(
            case_id=str(row["case_id"]),
            report_revision_id=str(row["report_revision_id"]),
            report_id=str(row["report_id"]),
            revision_number=int(row["revision_number"]),
            template_version=str(row["template_version"]),
            config=json.loads(str(row["config_json"])),
            source_fingerprint_sha256=str(row["source_fingerprint_sha256"]),
            snapshot=json.loads(str(row["snapshot_json"])),
            page_count=int(row["page_count"]),
            pdf_relpath=str(row["pdf_relpath"]),
            pdf_sha256=str(row["pdf_sha256"]),
            pdf_size_bytes=int(row["pdf_size_bytes"]),
            render_ms=float(row["render_ms"]),
            status=str(row["status"]),
            error_message=row["error_message"],
            created_by=str(row["created_by"]),
            created_at=str(row["created_at"]),
            is_current_state=is_current_state,
        )

    def get_report(self, case_id: str, report_id: str) -> ReportRecord:
        self.require_case(case_id)
        conn = self.workspace.db.connect()
        try:
            r_row = conn.execute(
                "SELECT * FROM reports WHERE case_id = ? AND report_id = ?",
                (case_id, report_id),
            ).fetchone()
            if r_row is None:
                raise RecordNotFoundError(f"Report '{report_id}' not found in case '{case_id}'.")
            rev_rows = conn.execute(
                "SELECT * FROM report_revisions WHERE case_id = ? AND report_id = ? ORDER BY revision_number ASC",
                (case_id, report_id),
            ).fetchall()
            revs = tuple(self._row_to_revision(rr) for rr in rev_rows)
            return ReportRecord(
                case_id=str(r_row["case_id"]),
                report_id=str(r_row["report_id"]),
                title=str(r_row["title"]),
                current_revision_id=r_row["current_revision_id"],
                created_by=str(r_row["created_by"]),
                created_at=str(r_row["created_at"]),
                updated_at=str(r_row["updated_at"]),
                revisions=revs,
            )
        finally:
            self.workspace.db._release_connection(conn)

    def list_reports(self, case_id: str) -> list[ReportRecord]:
        self.require_case(case_id)
        conn = self.workspace.db.connect()
        try:
            r_rows = conn.execute(
                "SELECT * FROM reports WHERE case_id = ? ORDER BY created_at ASC, report_id ASC",
                (case_id,),
            ).fetchall()
            rev_rows = conn.execute(
                "SELECT * FROM report_revisions WHERE case_id = ? ORDER BY report_id ASC, revision_number ASC",
                (case_id,),
            ).fetchall()
        finally:
            self.workspace.db._release_connection(conn)

        by_rpt: dict[str, list[ReportRevisionRecord]] = {}
        for rr in rev_rows:
            rec = self._row_to_revision(rr)
            by_rpt.setdefault(rec.report_id, []).append(rec)

        return [
            ReportRecord(
                case_id=str(r["case_id"]),
                report_id=str(r["report_id"]),
                title=str(r["title"]),
                current_revision_id=r["current_revision_id"],
                created_by=str(r["created_by"]),
                created_at=str(r["created_at"]),
                updated_at=str(r["updated_at"]),
                revisions=tuple(by_rpt.get(str(r["report_id"]), ())),
            )
            for r in r_rows
        ]

    def get_report_revision(self, case_id: str, report_revision_id: str) -> ReportRevisionRecord:
        self.require_case(case_id)
        conn = self.workspace.db.connect()
        try:
            row = conn.execute(
                "SELECT * FROM report_revisions WHERE case_id = ? AND report_revision_id = ?",
                (case_id, report_revision_id),
            ).fetchone()
            if row is None:
                raise RecordNotFoundError(
                    f"Report revision '{report_revision_id}' not found in case '{case_id}'."
                )
            return self._row_to_revision(row)
        finally:
            self.workspace.db._release_connection(conn)

    def cleanup_new_relpaths(self, case_id: str, relpaths: list[str]) -> None:
        for relpath in relpaths:
            try:
                p: Path = self.workspace.assets.resolve_asset_path(case_id, relpath)
                if p.is_file():
                    p.unlink()
            except Exception:
                pass
