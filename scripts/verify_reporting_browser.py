"""Real headless Chromium/Edge CDP end-to-end verification for Module 6 Browser Report Workflow."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import websockets

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.case_context import CaseContextService  # noqa: E402
from src.persistence import InvestigationWorkspace  # noqa: E402
from src.reporting.synthetic_case import populate_comprehensive_synthetic_case  # noqa: E402
from src.spatial.web_server import SpatialWorkspaceServer  # noqa: E402


def _find_browser() -> Path | None:
    candidates = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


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


class _CDPClient:
    def __init__(self, ws_url: str) -> None:
        self.ws_url = ws_url
        self.ws: Any = None
        self._msg_id = 0
        self._pending: dict[int, asyncio.Future[Any]] = {}
        self._reader_task: asyncio.Task[None] | None = None
        self.console_errors: list[str] = []
        self.page_exceptions: list[str] = []

    async def __aenter__(self) -> _CDPClient:
        self.ws = await websockets.connect(self.ws_url, max_size=8 * 1024 * 1024)
        self._reader_task = asyncio.create_task(self._read_loop())
        await self.call("Page.enable")
        await self.call("Runtime.enable")
        await self.call("Log.enable")
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._reader_task is not None:
            self._reader_task.cancel()
        if self.ws is not None:
            await self.ws.close()

    async def _read_loop(self) -> None:
        try:
            async for raw in self.ws:
                msg = json.loads(raw)
                if "id" in msg:
                    fut = self._pending.pop(int(msg["id"]), None)
                    if fut is not None and not fut.done():
                        fut.set_result(msg)
                else:
                    method = msg.get("method")
                    params = msg.get("params") or {}
                    if method == "Runtime.exceptionThrown":
                        self.page_exceptions.append(json.dumps(params))
                    elif method == "Runtime.consoleAPICalled" and params.get("type") == "error":
                        self.console_errors.append(json.dumps(params))
                    elif method == "Log.entryAdded" and (params.get("entry") or {}).get("level") == "error":
                        self.console_errors.append(json.dumps(params))
        except asyncio.CancelledError:
            pass

    async def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._msg_id += 1
        mid = self._msg_id
        fut: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self._pending[mid] = fut
        await self.ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
        resp = await asyncio.wait_for(fut, timeout=15.0)
        if "error" in resp:
            raise RuntimeError(f"CDP {method} failed: {resp['error']}")
        return resp.get("result") or {}

    async def eval_js(self, expr: str) -> Any:
        res = await self.call("Runtime.evaluate", {"expression": expr, "returnByValue": True, "awaitPromise": True})
        if "exceptionDetails" in res:
            raise RuntimeError(f"JS exception: {res['exceptionDetails']}")
        return (res.get("result") or {}).get("value")

    async def wait_for(self, predicate_js: str, *, timeout_s: float = 15.0) -> Any:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            val = await self.eval_js(predicate_js)
            if val:
                return val
            await asyncio.sleep(0.1)
        err = await self.eval_js("document.getElementById('errorBanner')?.textContent || ''")
        st = await self.eval_js("document.getElementById('statusText')?.textContent || ''")
        raise TimeoutError(f"Timed out waiting for: {predicate_js} (errorBanner={err!r}, statusText={st!r})")


async def _run_report_browser_workflow() -> int:
    browser_path = _find_browser()
    if browser_path is None:
        print("NO_LOCAL_BROWSER_FOUND")
        return 2
    ver_proc = subprocess.run([str(browser_path), "--version"], capture_output=True, text=True, timeout=10)
    browser_ver = (ver_proc.stdout or ver_proc.stderr).strip() or str(browser_path.name)
    print(f"Browser: {browser_path} ({browser_ver})")

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        ws_root = td_path / "ws_rpt_browser"
        with InvestigationWorkspace(ws_root) as ws:
            populate_comprehensive_synthetic_case(ws, "CASE-RPT-001")

        cdp_port = _free_port()
        user_data_dir = td_path / "chrome_profile"
        proc = subprocess.Popen(
            [
                str(browser_path),
                "--headless=new",
                "--disable-gpu",
                "--no-first-run",
                "--no-default-browser-check",
                f"--remote-debugging-port={cdp_port}",
                f"--user-data-dir={user_data_dir}",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            ws_target_url = None
            for _ in range(40):
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json/list", timeout=2) as r:
                        targets = json.loads(r.read().decode("utf-8"))
                    page = next((t for t in targets if t.get("type") == "page"), None)
                    if page and page.get("webSocketDebuggerUrl"):
                        ws_target_url = page["webSocketDebuggerUrl"]
                        break
                except Exception:
                    time.sleep(0.15)
            assert ws_target_url, "Failed to connect to headless browser CDP"

            r1_bytes_saved: bytes = b""
            with InvestigationWorkspace(ws_root) as ws1:
                with SpatialWorkspaceServer(ws1, host="127.0.0.1", port=0) as srv1:
                    async with _CDPClient(ws_target_url) as cdp:
                        await cdp.call("Emulation.setDeviceMetricsOverride", {"width": 1440, "height": 960, "deviceScaleFactor": 1, "mobile": False})
                        await cdp.call("Page.navigate", {"url": f"{srv1.base_url}/"})
                        await cdp.wait_for("document.getElementById('modeBadge')?.textContent.includes('PHASE S7')")
                        await cdp.wait_for("document.getElementById('caseSelect')?.value === 'CASE-RPT-001'")
                        print("Step 1-2 OK: Loaded workspace and selected CASE-RPT-001")

                        # Step 3: Check locked disclosures checkbox + toggle optional checkbox
                        chk_state = await cdp.eval_js(
                            "({checked: document.getElementById('rptDisclosuresChk').checked, "
                            "disabled: document.getElementById('rptDisclosuresChk').disabled})"
                        )
                        assert chk_state["checked"] and chk_state["disabled"], f"Disclosures checkbox must be locked: {chk_state}"
                        await cdp.eval_js("document.getElementById('rptTimelineChk').click(); document.getElementById('rptTimelineChk').click();")
                        print("Step 3 OK: Mandatory disclosures checkbox locked; optional toggle cleanly toggled")

                        # Step 4: Generate RPT001.R1
                        await cdp.eval_js("document.getElementById('generateReportBtn').click()")
                        await cdp.wait_for("document.getElementById('reportList').textContent.includes('RPT001.R1') && document.getElementById('loadingIndicator').style.display === 'none'", timeout_s=30.0)
                        list_txt = await cdp.eval_js("document.getElementById('reportList').textContent")
                        frame_src = await cdp.eval_js("document.getElementById('reportPreviewFrame').getAttribute('src')")
                        open_href = await cdp.eval_js("document.getElementById('openReportPreviewLink').getAttribute('href')")
                        dl_href = await cdp.eval_js("document.getElementById('downloadReportLink').getAttribute('href')")
                        assert "RPT001.R1" in list_txt and "Current" in list_txt
                        assert frame_src == "/api/cases/CASE-RPT-001/reports/RPT001.R1/pdf"
                        assert open_href == frame_src and dl_href == f"{frame_src}?download=1"
                        print("Step 4 OK: Generated RPT001.R1 (Current) with active iframe preview and download links")

                        # Step 5: Verify preview & download HTTP endpoints
                        with urllib.request.urlopen(f"{srv1.base_url}{open_href}", timeout=10) as resp:
                            assert resp.status == 200
                            assert resp.headers.get("Content-Type") == "application/pdf"
                            assert "inline" in (resp.headers.get("Content-Disposition") or "")
                        with urllib.request.urlopen(f"{srv1.base_url}{dl_href}", timeout=10) as resp_dl:
                            assert resp_dl.status == 200
                            assert "attachment" in (resp_dl.headers.get("Content-Disposition") or "")
                            r1_bytes_saved = resp_dl.read()
                        assert r1_bytes_saved.startswith(b"%PDF-")
                        r1_txt = _extract_pdf_text(r1_bytes_saved)
                        assert "CASE-RPT-001" in r1_txt and "RPT001" in r1_txt
                        print(f"Step 5 OK: Downloaded RPT001.R1.pdf ({len(r1_bytes_saved)} bytes, sha256={hashlib.sha256(r1_bytes_saved).hexdigest()[:12]}...)")

                        assert not cdp.console_errors, f"Console errors: {cdp.console_errors}"
                        assert not cdp.page_exceptions, f"Page exceptions: {cdp.page_exceptions}"

            # Step 6: Restart server & workspace, reload Chrome
            with InvestigationWorkspace(ws_root) as ws2:
                with SpatialWorkspaceServer(ws2, host="127.0.0.1", port=0) as srv2:
                    async with _CDPClient(ws_target_url) as cdp2:
                        await cdp2.call("Page.navigate", {"url": f"{srv2.base_url}/"})
                        await cdp2.wait_for("document.getElementById('reportList').textContent.includes('RPT001.R1')")
                        txt_re = await cdp2.eval_js("document.getElementById('reportList').textContent")
                        assert "RPT001.R1" in txt_re and "Current" in txt_re
                        print("Step 6 OK (Restart Durability): RPT001.R1 restored as Current after server restart")

                        # Step 7: Revise investigation -> reload -> RPT001.R1 Historical -> regenerate RPT001.R2
                        CaseContextService(ws2).add_note(
                            "CASE-RPT-001",
                            "BROWSER_E2E_ADDENDUM_N4: New post-R1 scene measurement confirmed.",
                            note_type="observation",
                            author="Det. A. Rao",
                        )
                        await cdp2.call("Page.reload", {"ignoreCache": True})
                        await cdp2.wait_for("document.getElementById('reportList').textContent.includes('Historical')")
                        await cdp2.wait_for("!document.getElementById('regenerateReportBtn').disabled")
                        await cdp2.eval_js("document.getElementById('regenerateReportBtn').click()")
                        await cdp2.wait_for("document.getElementById('reportList').textContent.includes('RPT001.R2') && document.getElementById('loadingIndicator').style.display === 'none'", timeout_s=30.0)
                        txt_r2_list = await cdp2.eval_js("document.getElementById('reportList').textContent")
                        assert "RPT001.R1 [Historical]" in txt_r2_list and "RPT001.R2 [Current]" in txt_r2_list

                        with urllib.request.urlopen(f"{srv2.base_url}/api/cases/CASE-RPT-001/reports/RPT001.R2/pdf?download=1", timeout=10) as resp2:
                            r2_bytes = resp2.read()
                        with urllib.request.urlopen(f"{srv2.base_url}/api/cases/CASE-RPT-001/reports/RPT001.R1/pdf", timeout=10) as resp1_check:
                            assert resp1_check.read() == r1_bytes_saved
                        assert "BROWSER_E2E_ADDENDUM_N4" in _extract_pdf_text(r2_bytes)
                        print("Step 7 OK: RPT001.R1 became [Historical] (byte-identical) & RPT001.R2 generated as [Current] with N4")

                        assert not cdp2.console_errors, f"Console errors after restart: {cdp2.console_errors}"
                        assert not cdp2.page_exceptions, f"Page exceptions after restart: {cdp2.page_exceptions}"

            print("BROWSER_REPORT_E2E_PASS (0 console errors, 0 page exceptions)")
            return 0
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()


def main() -> int:
    return asyncio.run(_run_report_browser_workflow())


if __name__ == "__main__":
    raise SystemExit(main())
