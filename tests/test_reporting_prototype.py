"""Offline tests for Module 6 Phase R1 (Collector, Synthetic 5-Module Case, PDF Prototype & CLI)."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from src.persistence import InvestigationWorkspace
from src.reporting import (
    ReportConfig,
    ReportConfigurationError,
    ReportDataCollector,
    render_report_pdf,
)
from src.reporting.synthetic_case import (
    populate_comprehensive_synthetic_case,
    populate_minimal_incomplete_case,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _extract_pdf_text_and_pages(pdf_bytes: bytes) -> tuple[int, str, list[tuple[float, float]]]:
    """Dual PDF inspection helper supporting pypdf (CI) and pymupdf/fitz (local)."""
    try:
        from pypdf import PdfReader  # type: ignore[import-not-found]

        reader = PdfReader(io.BytesIO(pdf_bytes))
        pages_text = [p.extract_text() or "" for p in reader.pages]
        dims = [(float(p.mediabox.width), float(p.mediabox.height)) for p in reader.pages]
        return len(reader.pages), "\n".join(pages_text), dims
    except ImportError:
        import pymupdf  # type: ignore[import-not-found]

        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        try:
            pages_text = [page.get_text("text") for page in doc]
            dims = [(float(page.rect.width), float(page.rect.height)) for page in doc]
            return len(doc), "\n".join(pages_text), dims
        finally:
            doc.close()


def _snapshot_upstream_tables(ws: InvestigationWorkspace, case_id: str) -> dict[str, Any]:
    tables = (
        "cases",
        "notes",
        "note_revisions",
        "case_context_entries",
        "c3_extraction_runs",
        "c3_extraction_candidates",
        "photos",
        "detection_runs",
        "detections",
        "evidence",
        "timeline_events",
        "spatial_planes",
        "spatial_plane_revisions",
        "spatial_calibrations",
        "spatial_calibration_revisions",
        "spatial_positions",
        "spatial_position_revisions",
        "spatial_measurements",
        "analysis_runs",
        "analysis_findings",
    )
    snap: dict[str, Any] = {}
    conn = ws.db.connect()
    try:
        for tbl in tables:
            rows = conn.execute(f"SELECT * FROM {tbl} WHERE case_id = ? ORDER BY rowid ASC", (case_id,)).fetchall()
            snap[tbl] = hashlib.sha256(
                json.dumps([dict(r) for r in rows], sort_keys=True, default=str).encode("utf-8")
            ).hexdigest()
        photo_rows = conn.execute("SELECT photo_id, original_relpath FROM photos WHERE case_id = ?", (case_id,)).fetchall()
        snap["photo_file_shas"] = {
            r["photo_id"]: hashlib.sha256(ws.assets.resolve_asset_path(case_id, r["original_relpath"]).read_bytes()).hexdigest()
            for r in photo_rows
        }
    finally:
        ws.db._release_connection(conn)
    return snap


def test_r1_config_enforces_mandatory_disclosures() -> None:
    with pytest.raises(ReportConfigurationError):
        ReportConfig(include_spatial_section=True, include_disclosures_section=False)
    with pytest.raises(ReportConfigurationError):
        ReportConfig(include_analytical_section=True, include_disclosures_section=False)


def test_r1_comprehensive_5module_pdf_prototype_and_read_only_guarantee(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws_rpt"
    with InvestigationWorkspace(ws_root) as ws:
        seeded = populate_comprehensive_synthetic_case(ws, "CASE-RPT-001")
        before_snap = _snapshot_upstream_tables(ws, "CASE-RPT-001")

        collector = ReportDataCollector(ws)
        data1 = collector.collect("CASE-RPT-001", generated_by="Det. A. Rao", generated_at="2026-12-13T00:00:00Z")
        data2 = collector.collect("CASE-RPT-001", generated_by="Det. A. Rao", generated_at="2026-12-13T00:00:00Z")
        assert data1.source_fingerprint_sha256 == data2.source_fingerprint_sha256

        res = render_report_pdf(data1)
        out_pdf = tmp_path / "prototype_report.pdf"
        out_pdf.write_bytes(res.pdf_bytes)

        after_snap = _snapshot_upstream_tables(ws, "CASE-RPT-001")
        assert before_snap == after_snap, "ReportDataCollector/renderer must never mutate upstream tables or photo files!"

    assert res.pdf_bytes.startswith(b"%PDF-")
    assert res.size_bytes == len(res.pdf_bytes)
    assert res.sha256 == hashlib.sha256(res.pdf_bytes).hexdigest()

    page_count, full_text, dims = _extract_pdf_text_and_pages(res.pdf_bytes)
    assert page_count >= 2, f"Expected multi-page prototype PDF, got {page_count} page(s)"
    assert res.page_count == page_count
    assert all(w > 500 and h > 700 for w, h in dims)
    print(f"\n[R1 Prototype PDF] pages={page_count}, size_bytes={res.size_bytes}, render_ms={res.render_ms}, dims={dims[0]}")

    normalized_text = " ".join(full_text.split())
    # Verify required sections & escaped XML text
    for expected in (
        "AI-Assisted Investigation Report",
        "CASE-RPT-001",
        "Study Room Forced Entry",
        "<near study desk>",
        *seeded["evidence_refs"],
        "Folding Knife",
        "Leather Wallet",
        "Reddish Stain Sample",
        "21:15",
        "unresolved",
        seeded["measurement_id"],
        seeded["analysis_id"],
        "Page 1 of",
        f"Page {page_count} of {page_count}",
    ):
        assert expected in normalized_text, f"Missing expected text {expected!r} in PDF output"

    assert len(data1.analysis_runs) == 1
    assert len(data1.analysis_runs[0].findings) >= 1, (
        f"Expected >= 1 validated Tier B finding, got run={data1.analysis_runs[0]}"
    )
    assert data1.analysis_runs[0].findings[0].description in normalized_text

    # Authority Firewall: rejected/pending extraction candidates & unreviewed/dismissed detections must NOT leak
    assert seeded["rejected_secret"] not in full_text
    assert seeded["pending_secret"] not in full_text
    assert seeded["unreviewed_det_ref"] not in full_text
    assert seeded["dismissed_det_ref"] not in full_text


def test_r1_minimal_incomplete_case_degrades_cleanly(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws_min"
    with InvestigationWorkspace(ws_root) as ws:
        populate_minimal_incomplete_case(ws, "CASE-MIN-001")
        data = ReportDataCollector(ws).collect("CASE-MIN-001", generated_at="2026-12-13T00:00:00Z")
        res = render_report_pdf(data)

    page_count, full_text, _ = _extract_pdf_text_and_pages(res.pdf_bytes)
    assert page_count >= 1
    assert "CASE-MIN-001" in full_text
    assert "No active confirmed context records recorded." in full_text
    assert "No investigator-confirmed evidence items recorded." in full_text
    assert "No timeline events recorded." in full_text
    assert "No spatial planes or measurements recorded." in full_text


def test_r1_cli_help_and_end_to_end_generation(tmp_path: Path) -> None:
    help_proc = subprocess.run(
        [sys.executable, "-B", "-m", "src.reporting", "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert help_proc.returncode == 0, help_proc.stderr

    ws_root = tmp_path / "ws_cli"
    with InvestigationWorkspace(ws_root) as ws:
        populate_minimal_incomplete_case(ws, "CASE-CLI-001")

    out_pdf = tmp_path / "cli_report.pdf"
    run_proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "src.reporting",
            "--workspace-dir",
            str(ws_root),
            "--case",
            "CASE-CLI-001",
            "--output",
            str(out_pdf),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert run_proc.returncode == 0, f"CLI failed: {run_proc.stderr}\n{run_proc.stdout}"
    assert out_pdf.is_file()
    pdf_bytes = out_pdf.read_bytes()
    assert pdf_bytes.startswith(b"%PDF-")
    assert hashlib.sha256(pdf_bytes).hexdigest() in run_proc.stdout
