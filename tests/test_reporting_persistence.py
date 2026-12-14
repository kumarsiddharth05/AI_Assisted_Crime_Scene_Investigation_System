"""Offline tests for Module 6 Phases R8 & R7-lite (Migration 4, Immutable Revisions & Browser Endpoints)."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from src.case_context.service import CaseContextService
from src.persistence import InvestigationWorkspace
from src.persistence.database import DatabaseManager
from src.persistence.exceptions import RecordNotFoundError
from src.persistence.migrations import CORE_MIGRATIONS
from src.reporting import (
    ReportConfig,
    ReportGenerationService,
    ReportIntegrityError,
    ReportRenderError,
)
from src.reporting.synthetic_case import (
    populate_comprehensive_synthetic_case,
    populate_minimal_incomplete_case,
)
from src.spatial.web_server import SpatialWorkspaceServer

REPO_ROOT = Path(__file__).resolve().parent.parent


def _extract_pdf_text(pdf_bytes: bytes) -> str:
    try:
        from pypdf import PdfReader  # type: ignore[import-not-found]

        reader = PdfReader(io.BytesIO(pdf_bytes))
        return " ".join("\n".join(p.extract_text() or "" for p in reader.pages).split())
    except ImportError:
        import pymupdf  # type: ignore[import-not-found]

        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        try:
            return " ".join("\n".join(p.get_text("text") or "" for p in doc).split())
        finally:
            doc.close()


def _http_req(url: str, *, method: str = "GET", json_body: dict | None = None, headers: dict[str, str] | None = None):
    data = json.dumps(json_body).encode("utf-8") if json_body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    if json_body is not None:
        req.add_header("Content-Type", "application/json")
    if headers:
        for k, v in headers.items():
            req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers), err.read()


def test_r8_migration_v3_to_v4_upgrade_preserves_existing_data(tmp_path: Path) -> None:
    assert len(CORE_MIGRATIONS) == 4
    assert [m.version for m in CORE_MIGRATIONS] == [1, 2, 3, 4]
    assert CORE_MIGRATIONS[3].name == "004_report_generation"

    db_path = tmp_path / "upgrade_v3_to_v4.db"
    db_v3 = DatabaseManager(db_path, auto_migrate=False)
    db_v3.migrate(CORE_MIGRATIONS[:3])
    with db_v3.transaction() as conn:
        conn.execute(
            "INSERT INTO cases (case_id, title, status, created_at, updated_at) VALUES (?, ?, 'active', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')",
            ("C-UPG", "Pre-R8 Case"),
        )
    db_v3.close()

    db_v4 = DatabaseManager(db_path, auto_migrate=True)
    assert db_v4.schema_version() == 4
    conn = db_v4.connect()
    try:
        row = conn.execute("SELECT title FROM cases WHERE case_id = 'C-UPG'").fetchone()
        assert row is not None and row["title"] == "Pre-R8 Case"
        tbls = {
            r["name"]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
        }
        assert {"reports", "report_revisions"} <= tbls
    finally:
        db_v4._release_connection(conn)
        db_v4.close()


def test_r8_immutable_revisions_historical_staleness_and_restart_durability(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws_rpt_rev"
    with InvestigationWorkspace(ws_root) as ws:
        populate_comprehensive_synthetic_case(ws, "CASE-RPT-001")
        svc = ReportGenerationService(ws)

        res1 = svc.generate_report("CASE-RPT-001", actor="Det. A. Rao")
        r1 = res1.revision
        assert r1.report_id == "RPT001"
        assert r1.report_revision_id == "RPT001.R1"
        assert r1.revision_number == 1
        assert r1.is_current_state is True
        pdf1_path = ws.assets.resolve_asset_path("CASE-RPT-001", r1.pdf_relpath)
        assert pdf1_path.is_file()
        r1_bytes_orig = pdf1_path.read_bytes()
        r1_text = _extract_pdf_text(r1_bytes_orig)
        assert "RPT001 (Revision 1)" in r1_text
        assert ws.verify_workspace_integrity(raise_on_error=True)["ok"] is True

        # Mutate upstream case by adding a new note -> RPT001.R1 becomes Historical without modifying bytes
        CaseContextService(ws).add_note(
            "CASE-RPT-001",
            "UNIQUE_POST_R1_NOTE_MARKER: Door frame paint transfer photographed at 22:45.",
            note_type="observation",
            author="Det. A. Rao",
        )
        r1_after = svc.get_report_revision("CASE-RPT-001", "RPT001.R1")
        assert r1_after.is_current_state is False
        assert pdf1_path.read_bytes() == r1_bytes_orig

        # Regenerate RPT001 -> creates RPT001.R2 (Current) containing the new note
        res2 = svc.generate_report("CASE-RPT-001", report_id="RPT001", actor="Det. A. Rao")
        r2 = res2.revision
        assert r2.report_revision_id == "RPT001.R2"
        assert r2.revision_number == 2
        assert r2.is_current_state is True
        r2_text = _extract_pdf_text(res2.pdf_bytes)
        assert "RPT001 (Revision 2)" in r2_text
        assert "UNIQUE_POST_R1_NOTE_MARKER" in r2_text
        assert "UNIQUE_POST_R1_NOTE_MARKER" not in _extract_pdf_text(r1_bytes_orig)

    # Reopen workspace -> both revisions survive restart with valid SHA-256
    with InvestigationWorkspace(ws_root) as ws_re:
        assert ws_re.verify_workspace_integrity(raise_on_error=True)["ok"] is True
        svc_re = ReportGenerationService(ws_re)
        listed = svc_re.list_reports("CASE-RPT-001")
        assert len(listed) == 1 and listed[0].current_revision_id == "RPT001.R2"
        assert [rev.is_current_state for rev in listed[0].revisions] == [False, True]


def test_r8_failure_recovery_protects_existing_reports_and_rolls_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws_root = tmp_path / "ws_fail"
    with InvestigationWorkspace(ws_root) as ws:
        populate_minimal_incomplete_case(ws, "CASE-FAIL-001")
        svc = ReportGenerationService(ws)
        r1 = svc.generate_report("CASE-FAIL-001").revision
        r1_path = ws.assets.resolve_asset_path("CASE-FAIL-001", r1.pdf_relpath)
        r1_bytes = r1_path.read_bytes()

        # 1. Render failure
        import src.reporting.service as svc_mod

        def _boom_render(*args, **kwargs):
            raise ReportRenderError("Simulated render crash")

        monkeypatch.setattr(svc_mod, "render_report_pdf", _boom_render)
        with pytest.raises(ReportRenderError):
            svc.generate_report("CASE-FAIL-001", report_id="RPT001")
        monkeypatch.undo()

        # 2. SHA-256 verification failure after file write
        monkeypatch.setattr(svc_mod, "compute_sha256_file", lambda _p: "0" * 64)
        with pytest.raises(ReportIntegrityError):
            svc.generate_report("CASE-FAIL-001", report_id="RPT001")
        monkeypatch.undo()

        # Verify no incomplete RPT001.R2.pdf remains and RPT001.R1 is byte-identical
        r2_candidate = ws.assets.get_case_dir("CASE-FAIL-001") / "reports" / "RPT001" / "RPT001.R2.pdf"
        assert not r2_candidate.exists()
        assert r1_path.read_bytes() == r1_bytes
        revs = svc.repo.get_report("CASE-FAIL-001", "RPT001").revisions
        assert len(revs) == 1 and revs[0].report_revision_id == "RPT001.R1"


def test_r8_tamper_detection_backup_restore_and_case_isolation(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws_bak"
    backup_dir = tmp_path / "backup"
    restored_root = tmp_path / "restored"

    with InvestigationWorkspace(ws_root) as ws:
        populate_minimal_incomplete_case(ws, "CASE-A")
        populate_minimal_incomplete_case(ws, "CASE-B")
        svc = ReportGenerationService(ws)
        r_a = svc.generate_report("CASE-A").revision

        # Cross-case isolation
        with pytest.raises(RecordNotFoundError):
            svc.get_report_revision("CASE-B", r_a.report_revision_id)

        ws.create_backup(backup_dir)

        # Tamper with persisted PDF on disk
        pdf_path = ws.assets.resolve_asset_path("CASE-A", r_a.pdf_relpath)
        pdf_path.write_bytes(b"tampered-pdf-bytes")
        rep = ws.verify_workspace_integrity()
        assert rep["ok"] is False
        assert any(f["type"] == "report_pdf" for f in rep["asset_failures"])
        with pytest.raises(ReportIntegrityError):
            svc.read_report_pdf_bytes("CASE-A", r_a.report_revision_id)

    with InvestigationWorkspace.restore_backup(backup_dir, restored_root) as ws_res:
        assert ws_res.verify_workspace_integrity(raise_on_error=True)["ok"] is True
        pdf_bytes, rev = ReportGenerationService(ws_res).read_report_pdf_bytes("CASE-A", "RPT001.R1")
        assert pdf_bytes.startswith(b"%PDF-") and rev.pdf_sha256 == hashlib.sha256(pdf_bytes).hexdigest()


def test_r7_lite_workspace_server_report_endpoints_and_cli_persistence(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws_http"
    with InvestigationWorkspace(ws_root) as ws:
        populate_comprehensive_synthetic_case(ws, "CASE-RPT-001")
        populate_minimal_incomplete_case(ws, "CASE-MIN-001")

        with SpatialWorkspaceServer(ws, host="127.0.0.1", port=0) as srv:
            # 1. Non-localhost Origin rejected
            st_forb, _, _ = _http_req(
                f"{srv.base_url}/api/cases/CASE-RPT-001/reports/generate",
                method="POST",
                json_body={},
                headers={"Origin": "http://evil.example"},
            )
            assert st_forb == 403

            # 2. Generate RPT001.R1
            st_gen, _, body_gen = _http_req(
                f"{srv.base_url}/api/cases/CASE-RPT-001/reports/generate",
                method="POST",
                json_body={"config": {"include_notes_section": True}},
            )
            assert st_gen == 200
            gen_data = json.loads(body_gen.decode("utf-8"))
            rev_id = gen_data["revision"]["report_revision_id"]
            assert rev_id == "RPT001.R1"

            # 3. List reports
            st_lst, _, body_lst = _http_req(f"{srv.base_url}/api/cases/CASE-RPT-001/reports")
            assert st_lst == 200
            lst_data = json.loads(body_lst.decode("utf-8"))
            assert len(lst_data["reports"]) == 1 and lst_data["reports"][0]["revisions"][0]["is_current_state"] is True

            # 4. Inline PDF preview & attachment download
            st_pdf, hdr_pdf, pdf_bytes = _http_req(f"{srv.base_url}/api/cases/CASE-RPT-001/reports/{rev_id}/pdf")
            assert st_pdf == 200
            assert hdr_pdf.get("Content-Type") == "application/pdf"
            assert "inline" in (hdr_pdf.get("Content-Disposition") or "")
            assert pdf_bytes.startswith(b"%PDF-")

            st_dl, hdr_dl, _ = _http_req(f"{srv.base_url}/api/cases/CASE-RPT-001/reports/{rev_id}/pdf?download=1")
            assert st_dl == 200
            assert "attachment" in (hdr_dl.get("Content-Disposition") or "")

            # 5. Cross-case rejection (404)
            st_cc, _, _ = _http_req(f"{srv.base_url}/api/cases/CASE-MIN-001/reports/{rev_id}/pdf")
            assert st_cc == 404

            # 6. Tampered PDF returns 409 Conflict
            rel = gen_data["revision"]["pdf_relpath"]
            ws.assets.resolve_asset_path("CASE-RPT-001", rel).write_bytes(b"corrupt")
            st_tamp, _, _ = _http_req(f"{srv.base_url}/api/cases/CASE-RPT-001/reports/{rev_id}/pdf")
            assert st_tamp == 409

    # 7. CLI persistence check on CASE-MIN-001
    cli_proc = subprocess.run(
        [sys.executable, "-B", "-m", "src.reporting", "--workspace-dir", str(ws_root), "--case", "CASE-MIN-001"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert cli_proc.returncode == 0, f"CLI failed: {cli_proc.stderr}\n{cli_proc.stdout}"
    assert "RPT001.R1" in cli_proc.stdout
