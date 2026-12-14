"""Module 6 ReportGenerationService: immutable revisions, atomic persistence, and integrity checks."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from datetime import datetime, timezone
from typing import Any

from src.persistence import InvestigationWorkspace
from src.persistence.assets import compute_sha256_file
from src.persistence.exceptions import AssetIntegrityError, RecordNotFoundError
from src.reporting.collector import ReportDataCollector
from src.reporting.config import ReportConfig
from src.reporting.exceptions import ReportIntegrityError, ReportPersistenceError
from src.reporting.models import (
    GeneratedReportResult,
    ReportRecord,
    ReportRevisionRecord,
)
from src.reporting.renderer import render_report_pdf
from src.reporting.repository import ReportRepository


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _config_from_dict(raw: dict[str, Any]) -> ReportConfig:
    allowed = {
        "include_executive_summary",
        "include_notes_section",
        "include_original_notes_appendix",
        "include_confirmed_context_section",
        "include_evidence_section",
        "include_visual_figures",
        "include_timeline_section",
        "include_spatial_section",
        "include_analytical_section",
        "include_disclosures_section",
        "include_historical_analyses",
        "include_unreviewed_detections_appendix",
        "selected_analysis_ids",
        "detail_card_threshold",
        "max_figure_width_px",
        "page_size",
        "max_image_dpi",
        "template_version",
    }
    kwargs = {k: v for k, v in raw.items() if k in allowed}
    if "selected_analysis_ids" in kwargs and isinstance(kwargs["selected_analysis_ids"], list):
        kwargs["selected_analysis_ids"] = tuple(str(x) for x in kwargs["selected_analysis_ids"])
    return ReportConfig(**kwargs)


class ReportGenerationService:
    """Orchestrates read-only data collection, ReportLab PDF rendering, and immutable persistence."""

    def __init__(self, workspace: InvestigationWorkspace) -> None:
        self.workspace = workspace
        self.repo = ReportRepository(workspace)
        self.collector = ReportDataCollector(workspace)

    def generate_report(
        self,
        case_id: str,
        *,
        config: ReportConfig | None = None,
        report_id: str | None = None,
        title: str | None = None,
        actor: str = "investigator",
    ) -> GeneratedReportResult:
        cfg = config or ReportConfig()
        self.repo.require_case(case_id)
        now = _utc_now_iso()

        # Collect immutable upstream snapshot strictly read-only
        collected = self.collector.collect(
            case_id,
            config=cfg,
            generated_by=actor,
            generated_at=now,
        )

        self.workspace.assets.ensure_case_dirs(case_id)
        newly_written: list[str] = []

        try:
            with self.workspace.db.transaction(immediate=True) as conn:
                if report_id is None:
                    allocated_id = self.workspace.db.allocate_ref(conn, case_id, "report", "RPT", pad=3)
                    rev_num = 1
                    rpt_title = title or f"Case {case_id} Forensic Investigation Report"
                    conn.execute(
                        """
                        INSERT INTO reports (
                            case_id, report_id, title, current_revision_id, created_by, created_at, updated_at
                        ) VALUES (?, ?, ?, NULL, ?, ?, ?)
                        """,
                        (case_id, allocated_id, rpt_title, actor, now, now),
                    )
                else:
                    allocated_id = report_id
                    r_row = conn.execute(
                        "SELECT * FROM reports WHERE case_id = ? AND report_id = ?",
                        (case_id, allocated_id),
                    ).fetchone()
                    if r_row is None:
                        raise RecordNotFoundError(f"Report '{allocated_id}' not found in case '{case_id}'.")
                    max_row = conn.execute(
                        "SELECT COALESCE(MAX(revision_number), 0) AS max_rev FROM report_revisions WHERE case_id = ? AND report_id = ?",
                        (case_id, allocated_id),
                    ).fetchone()
                    rev_num = int(max_row["max_rev"]) + 1
                    rpt_title = title or str(r_row["title"])

                rev_id = f"{allocated_id}.R{rev_num}"
                stamped_meta = replace(
                    collected.metadata,
                    report_id=allocated_id,
                    revision_number=rev_num,
                    report_revision_id=rev_id,
                )
                stamped_data = replace(collected, metadata=stamped_meta)

                rendered = render_report_pdf(stamped_data, workspace=self.workspace, config=cfg)
                if not rendered.pdf_bytes.startswith(b"%PDF-") or rendered.page_count < 1:
                    raise ReportPersistenceError("Rendered PDF failed structural validation (%PDF- / page_count).")

                subdir = f"reports/{allocated_id}"
                filename = f"{rev_id}.pdf"
                relpath = f"{subdir}/{filename}"
                target_path = self.workspace.assets.resolve_asset_path(case_id, relpath)
                existed = target_path.exists()

                asset_res = self.workspace.assets.write_asset(
                    case_id,
                    subdir,
                    filename,
                    rendered.pdf_bytes,
                    immutable=True,
                )
                if not existed:
                    newly_written.append(asset_res.relpath)

                on_disk_sha = compute_sha256_file(asset_res.full_path)
                if on_disk_sha != rendered.sha256:
                    raise ReportIntegrityError(
                        f"Written report PDF SHA-256 mismatch for '{relpath}': expected {rendered.sha256}, got {on_disk_sha}."
                    )

                cfg_dict = asdict(cfg)
                cfg_dict["selected_analysis_ids"] = list(cfg.selected_analysis_ids)
                snap_dict = stamped_data.to_dict()

                conn.execute(
                    """
                    INSERT INTO report_revisions (
                        case_id, report_revision_id, report_id, revision_number,
                        template_version, config_json, source_fingerprint_sha256,
                        snapshot_json, page_count, pdf_relpath, pdf_sha256,
                        pdf_size_bytes, render_ms, status, error_message,
                        created_by, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'completed', NULL, ?, ?)
                    """,
                    (
                        case_id,
                        rev_id,
                        allocated_id,
                        rev_num,
                        cfg.template_version,
                        json.dumps(cfg_dict, sort_keys=True, ensure_ascii=False),
                        stamped_data.source_fingerprint_sha256,
                        json.dumps(snap_dict, ensure_ascii=False),
                        rendered.page_count,
                        asset_res.relpath,
                        rendered.sha256,
                        rendered.size_bytes,
                        rendered.render_ms,
                        actor,
                        now,
                    ),
                )
                conn.execute(
                    """
                    UPDATE reports
                    SET current_revision_id = ?, title = ?, updated_at = ?
                    WHERE case_id = ? AND report_id = ?
                    """,
                    (rev_id, rpt_title, now, case_id, allocated_id),
                )
        except Exception:
            self.repo.cleanup_new_relpaths(case_id, newly_written)
            raise

        report = self.repo.get_report(case_id, allocated_id)
        rev = self.get_report_revision(case_id, rev_id)
        return GeneratedReportResult(
            report=report,
            revision=rev,
            pdf_bytes=rendered.pdf_bytes,
            embedded_image_count=rendered.embedded_image_count,
        )

    def _compute_live_fingerprint(self, case_id: str, rev: ReportRevisionRecord, cache: dict[str, str]) -> str:
        cfg_key = json.dumps(rev.config, sort_keys=True, ensure_ascii=False)
        if cfg_key not in cache:
            cfg = _config_from_dict(rev.config)
            live = self.collector.collect(case_id, config=cfg)
            cache[cfg_key] = live.source_fingerprint_sha256
        return cache[cfg_key]

    def get_report_revision(self, case_id: str, report_revision_id: str) -> ReportRevisionRecord:
        rev = self.repo.get_report_revision(case_id, report_revision_id)
        live_fp = self._compute_live_fingerprint(case_id, rev, {})
        return replace(rev, is_current_state=(rev.source_fingerprint_sha256 == live_fp))

    def list_reports(self, case_id: str) -> list[ReportRecord]:
        reports = self.repo.list_reports(case_id)
        fp_cache: dict[str, str] = {}
        out: list[ReportRecord] = []
        for rpt in reports:
            updated_revs = tuple(
                replace(
                    rev,
                    is_current_state=(rev.source_fingerprint_sha256 == self._compute_live_fingerprint(case_id, rev, fp_cache)),
                )
                for rev in rpt.revisions
            )
            out.append(replace(rpt, revisions=updated_revs))
        return out

    def verify_report_integrity(self, case_id: str, report_revision_id: str) -> dict[str, Any]:
        rev = self.repo.get_report_revision(case_id, report_revision_id)
        try:
            self.workspace.assets.verify_asset(case_id, rev.pdf_relpath, rev.pdf_sha256)
            return {
                "ok": True,
                "case_id": case_id,
                "report_revision_id": rev.report_revision_id,
                "pdf_relpath": rev.pdf_relpath,
                "pdf_sha256": rev.pdf_sha256,
            }
        except AssetIntegrityError as exc:
            return {
                "ok": False,
                "case_id": case_id,
                "report_revision_id": rev.report_revision_id,
                "pdf_relpath": rev.pdf_relpath,
                "pdf_sha256": rev.pdf_sha256,
                "error": str(exc),
            }

    def read_report_pdf_bytes(self, case_id: str, report_revision_id: str) -> tuple[bytes, ReportRevisionRecord]:
        rev = self.get_report_revision(case_id, report_revision_id)
        try:
            self.workspace.assets.verify_asset(case_id, rev.pdf_relpath, rev.pdf_sha256)
        except AssetIntegrityError as exc:
            raise ReportIntegrityError(
                f"Report PDF integrity verification failed for '{report_revision_id}': {exc}"
            ) from exc
        pdf_path = self.workspace.assets.resolve_asset_path(case_id, rev.pdf_relpath)
        return pdf_path.read_bytes(), rev
