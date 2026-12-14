"""CLI entrypoint for Module 6 forensic PDF report generation (python -m src.reporting)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.persistence import InvestigationWorkspace
from src.reporting.config import ReportConfig
from src.reporting.service import ReportGenerationService


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.reporting",
        description="Module 6 Forensic PDF Report Generator (Persisted Revisions)",
    )
    parser.add_argument("--workspace-dir", type=Path, required=True, help="Path to InvestigationWorkspace root directory")
    parser.add_argument("--case", dest="case_id", required=True, help="Target case identifier")
    parser.add_argument("--output", type=Path, default=None, help="Optional extra destination PDF copy path")
    parser.add_argument("--report-id", default=None, help="Existing report ID (e.g. RPT001) to append next revision")
    parser.add_argument("--title", default=None, help="Optional custom report title")
    parser.add_argument("--actor", default="investigator", help="Report generator attribution")
    parser.add_argument("--page-size", choices=("A4", "LETTER"), default="A4", help="PDF page size (default: A4)")
    parser.add_argument("--include-historical-analyses", action="store_true", help="Include superseded/historical analysis runs")
    parser.add_argument("--include-unreviewed-detections", action="store_true", help="Include unreviewed/dismissed detections appendix")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = ReportConfig(
        page_size=args.page_size,
        include_historical_analyses=bool(args.include_historical_analyses),
        include_unreviewed_detections_appendix=bool(args.include_unreviewed_detections),
    )
    with InvestigationWorkspace(args.workspace_dir) as ws:
        svc = ReportGenerationService(ws)
        res = svc.generate_report(
            args.case_id,
            config=cfg,
            report_id=args.report_id,
            title=args.title,
            actor=args.actor,
        )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(res.pdf_bytes)

    rev = res.revision
    print(
        f"Persisted {rev.report_revision_id} ({rev.pdf_relpath}, {rev.page_count} pages, "
        f"{rev.pdf_size_bytes} bytes, sha256={rev.pdf_sha256}, render_ms={rev.render_ms})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
