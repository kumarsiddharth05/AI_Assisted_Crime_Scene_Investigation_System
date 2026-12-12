"""Real headless Chromium/Edge CDP end-to-end verification for Module 3 Phase S7 Canvas UI.

Zero new package installs: uses installed Chrome/Edge + Python websockets CDP.
"""

from __future__ import annotations

import asyncio
import json
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import websockets

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.case_context import CaseContextService, VisualPersistenceBridge  # noqa: E402
from src.persistence import InvestigationWorkspace  # noqa: E402
from src.spatial.web_server import SpatialWorkspaceServer, build_synthetic_demo_scene  # noqa: E402
from src.yolo import StubDetectorBackend, StubSAM3Worker, load_vocabulary  # noqa: E402


def _find_browser() -> Path | None:
    for cand in (
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ):
        if cand.is_file():
            return cand
    return None


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _CDPClient:
    def __init__(self, ws_url: str) -> None:
        self.ws_url = ws_url
        self.ws: Any = None
        self._id = 0
        self.console_errors: list[str] = []
        self.page_exceptions: list[str] = []

    async def __aenter__(self) -> _CDPClient:
        self.ws = await websockets.connect(self.ws_url, max_size=16_000_000)
        await self.call("Page.enable")
        await self.call("Runtime.enable")
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.ws is not None:
            await self.ws.close()

    async def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._id += 1
        req_id = self._id
        await self.ws.send(json.dumps({"id": req_id, "method": method, "params": params or {}}))
        while True:
            raw = await asyncio.wait_for(self.ws.recv(), timeout=20.0)
            msg = json.loads(raw)
            if msg.get("method") == "Runtime.exceptionThrown":
                self.page_exceptions.append(json.dumps(msg.get("params", {})))
            elif msg.get("method") == "Runtime.consoleAPICalled":
                p = msg.get("params", {})
                if p.get("type") == "error":
                    self.console_errors.append(json.dumps(p.get("args", [])))
            if msg.get("id") == req_id:
                if "error" in msg:
                    raise RuntimeError(f"CDP {method} error: {msg['error']}")
                return msg.get("result", {})

    async def eval_js(self, expr: str) -> Any:
        res = await self.call(
            "Runtime.evaluate",
            {"expression": expr, "awaitPromise": True, "returnByValue": True},
        )
        if "exceptionDetails" in res:
            raise RuntimeError(f"JS exception: {res['exceptionDetails']}")
        return res.get("result", {}).get("value")

    async def wait_for(self, predicate_js: str, *, timeout_s: float = 10.0) -> Any:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            val = await self.eval_js(predicate_js)
            if val:
                return val
            await asyncio.sleep(0.1)
        err = await self.eval_js("document.getElementById('errorBanner')?.textContent || ''")
        st = await self.eval_js("document.getElementById('statusText')?.textContent || ''")
        mt = await self.eval_js("document.getElementById('measureText')?.textContent || ''")
        raise TimeoutError(f"Timed out waiting for: {predicate_js} (errorBanner={err!r}, statusText={st!r}, measureText={mt!r})")


async def _run_browser_workflow() -> int:
    browser_path = _find_browser()
    if browser_path is None:
        print("NO_LOCAL_BROWSER_FOUND")
        return 2

    ver_proc = subprocess.run([str(browser_path), "--version"], capture_output=True, text=True, timeout=10)
    browser_ver = (ver_proc.stdout or ver_proc.stderr).strip() or str(browser_path.name)
    print(f"Browser: {browser_path} ({browser_ver})")

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        ws_root = td_path / "ws"
        scene = build_synthetic_demo_scene(exif_orientation=1)
        p1_path = td_path / "p1.png"
        p1_path.write_bytes(scene.png_bytes)

        # Pre-seed workspace with CASE-BR-1 (SAM3 mask + E1 + manual E2) and CASE-BR-2
        with InvestigationWorkspace(ws_root) as ws:
            ctx = CaseContextService(ws)
            ctx.create_case("CASE-BR-1", "Browser E2E Case 1")
            ctx.create_case("CASE-BR-2", "Browser E2E Case 2")
            bridge = VisualPersistenceBridge(ws, ctx)
            yolo = bridge.create_detection_service(StubDetectorBackend())
            p1 = yolo.register_photo("CASE-BR-1", p1_path, room="study")
            vocab = load_vocabulary()
            sam = yolo.run_sam3_worker("CASE-BR-1", p1.photo_id, StubSAM3Worker(vocab), vocabulary=vocab, generate_preview=False)
            yolo.confirm_detection("CASE-BR-1", sam.candidates[0].ref)
            ev1, _ = yolo.promote_detection_to_evidence("CASE-BR-1", sam.candidates[0].ref, label="Knife")
            ev2, _ = yolo.create_manual_evidence("CASE-BR-1", label="Casing", photo_refs=[p1.ref])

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
            # Wait for CDP endpoint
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

            with InvestigationWorkspace(ws_root) as ws1:
                with SpatialWorkspaceServer(ws1, host="127.0.0.1", port=0) as srv1:
                    async with _CDPClient(ws_target_url) as cdp:
                        await cdp.call("Emulation.setDeviceMetricsOverride", {"width": 1440, "height": 960, "deviceScaleFactor": 1, "mobile": False})
                        await cdp.call("Page.navigate", {"url": f"{srv1.base_url}/"})
                        await cdp.wait_for("document.getElementById('modeBadge')?.textContent.includes('PHASE S7')")
                        await cdp.wait_for("document.getElementById('caseSelect')?.options.length === 2")
                        print("Step 1-2 OK: S7 workspace loaded, 2 cases populated, origCanvas width =", await cdp.eval_js("document.getElementById('origCanvas').width"))

                        # Step 3: Create plane & confirm plane
                        await cdp.eval_js("document.getElementById('planeNameInput').value = 'Study Floor'")
                        await cdp.eval_js("document.getElementById('planeWidth').value = '4.0'")
                        await cdp.eval_js("document.getElementById('planeLength').value = '3.0'")
                        await cdp.eval_js("document.getElementById('createPlaneBtn').click()")
                        await cdp.wait_for("document.getElementById('planeStatusBadge').textContent.includes('PL1')")
                        await cdp.eval_js("document.getElementById('confirmPlaneBtn').click()")
                        await cdp.wait_for("document.getElementById('planeStatusBadge').textContent.includes('confirmed')")
                        print("Step 3 OK:", await cdp.eval_js("document.getElementById('planeStatusBadge').textContent"))

                        # Step 4: Invalid input handling (blank off-plane reason -> errorBanner)
                        await cdp.wait_for("!document.getElementById('calibrateBtn').disabled")
                        await cdp.eval_js("document.getElementById('calibrateBtn').click()")
                        await cdp.wait_for("document.getElementById('calStatusBadge').textContent.includes('CAL1.R1') && document.getElementById('loadingIndicator').style.display === 'none'", timeout_s=20.0)
                        await cdp.eval_js("document.getElementById('offPlaneReasonInput').value = ''")
                        await cdp.eval_js("document.getElementById('markOffPlaneBtn').click()")
                        await cdp.wait_for("document.getElementById('errorBanner').style.display === 'block'")
                        print("Step 4 OK (invalid input banner):", await cdp.eval_js("document.getElementById('errorBanner').textContent"))

                        # Step 5: Reset corners + Calibrate & Rectify
                        await cdp.eval_js("document.getElementById('resetCornersBtn').click()")
                        await cdp.eval_js("document.getElementById('calibrateBtn').click()")
                        await cdp.wait_for("document.getElementById('calStatusBadge').textContent.includes('CAL2.R1') && document.getElementById('loadingIndicator').style.display === 'none'")
                        await cdp.wait_for("document.getElementById('rectCanvas').width > 0")
                        print("Step 5 OK: resetCornersBtn + calibrateBtn -> rectCanvas width =", await cdp.eval_js("document.getElementById('rectCanvas').width"))

                        # Step 6-7: Add independent checkpoint + confirm calibration
                        cp_u, cp_v = scene.detections["d1"].anchor_uv
                        cp_x, cp_y = scene.detections["d1"].true_plane_xy
                        await cdp.eval_js(f"document.getElementById('cpUInput').value = '{cp_u}'; document.getElementById('cpVInput').value = '{cp_v}'; document.getElementById('cpXInput').value = '{cp_x}'; document.getElementById('cpYInput').value = '{cp_y}';")
                        await cdp.wait_for("!document.getElementById('addCheckpointBtn').disabled")
                        await cdp.eval_js("document.getElementById('addCheckpointBtn').click()")
                        await cdp.wait_for("document.getElementById('indepText').textContent.includes('checkpoints: 1')", timeout_s=20.0)
                        await cdp.wait_for("!document.getElementById('confirmCalBtn').disabled")
                        await cdp.eval_js("document.getElementById('confirmCalBtn').click()")
                        await cdp.wait_for("document.getElementById('calStatusBadge').textContent.includes('confirmed')", timeout_s=20.0)
                        print("Step 6-7 OK:", await cdp.eval_js("document.getElementById('calStatusBadge').textContent"))

                        # Step 8: Wheel zoom + canvas pan (canonical invariance) + resize + overlay toggles
                        await cdp.eval_js(
                            "(() => { const r = document.getElementById('origCanvas').getBoundingClientRect(); "
                            "document.getElementById('origCanvas').dispatchEvent(new WheelEvent('wheel', {deltaY: -120, clientX: r.left + r.width / 2, clientY: r.top + r.height / 2, cancelable: true})); })()"
                        )
                        pan_check = await cdp.eval_js(
                            "(() => { const c = document.getElementById('origCanvas'); const r = c.getBoundingClientRect(); "
                            "const before = window.__spatialDebug(); "
                            "const sx = r.left + r.width / 2; const sy = r.top + r.height / 2; "
                            "c.dispatchEvent(new MouseEvent('mousedown', {clientX: sx, clientY: sy, shiftKey: true, bubbles: true})); "
                            "c.dispatchEvent(new MouseEvent('mousemove', {clientX: sx + 24, clientY: sy - 16, bubbles: true})); "
                            "window.dispatchEvent(new MouseEvent('mouseup', {bubbles: true})); "
                            "const after = window.__spatialDebug(); "
                            "const cornersSame = JSON.stringify(before.corners) === JSON.stringify(after.corners); "
                            "document.getElementById('resetZoomBtn').click(); "
                            "return {panX: after.origVp.panX, panY: after.origVp.panY, cornersSame}; })()"
                        )
                        assert abs(pan_check["panX"] - 24.0) < 1e-6 and abs(pan_check["panY"] + 16.0) < 1e-6 and pan_check["cornersSame"], f"Pan check failed: {pan_check}"
                        await cdp.call("Emulation.setDeviceMetricsOverride", {"width": 1200, "height": 800, "deviceScaleFactor": 1, "mobile": False})
                        await cdp.eval_js("window.dispatchEvent(new Event('resize'))")
                        await cdp.eval_js("document.getElementById('toggleMasks').click(); document.getElementById('toggleMasks').click()")
                        print(f"Step 8 OK: zoom, pan (panX={pan_check['panX']}, panY={pan_check['panY']}, canonical invariant), resize, and overlay toggles executed cleanly")

                        # Step 9: Suggest E1 -> Save Draft -> Check plane membership -> Confirm E1; then Manual E2 -> Save -> Marker Drag -> Confirm
                        await cdp.eval_js(f"document.getElementById('evidenceSelect').value = '{ev1.ref}'")
                        await cdp.eval_js("document.getElementById('suggestPosBtn').click()")
                        await cdp.wait_for("document.getElementById('statusText').textContent.includes('Preview suggestion')")
                        await cdp.eval_js("document.getElementById('planeMembershipCheck').checked = true")
                        await cdp.eval_js("document.getElementById('saveDraftPosBtn').click()")
                        await cdp.wait_for("document.getElementById('posSelect').options.length >= 1")
                        await cdp.eval_js("document.getElementById('confirmPosBtn').click()")
                        await cdp.wait_for("document.getElementById('posSelect').options[0].textContent.includes('confirmed')")

                        await cdp.eval_js(f"document.getElementById('evidenceSelect').value = '{ev2.ref}'")
                        await cdp.eval_js("document.getElementById('posMethodSelect').value = 'manual'")
                        await cdp.eval_js(
                            "(() => { const r = document.getElementById('origCanvas').getBoundingClientRect(); "
                            "document.getElementById('origCanvas').dispatchEvent(new MouseEvent('mousedown', {clientX: r.left + r.width / 2, clientY: r.top + r.height / 2, bubbles: true})); })()"
                        )
                        await cdp.eval_js("document.getElementById('saveDraftPosBtn').click()")
                        await cdp.wait_for("document.getElementById('posSelect').options.length >= 2 && document.getElementById('loadingIndicator').style.display === 'none'")
                        drag_check = await cdp.eval_js(
                            "(() => { const c = document.getElementById('origCanvas'); const r = c.getBoundingClientRect(); "
                            "const before = window.__spatialDebug(); const idx = before.markers.length - 1; const m = before.markers[idx]; "
                            "const fit = Math.min(r.width / before.origVp.contentWidth, r.height / before.origVp.contentHeight); "
                            "const ox = (r.width - before.origVp.contentWidth * fit) / 2; "
                            "const oy = (r.height - before.origVp.contentHeight * fit) / 2; "
                            "const sx = r.left + (m.u * fit + ox) * before.origVp.zoom + before.origVp.panX; "
                            "const sy = r.top + (m.v * fit + oy) * before.origVp.zoom + before.origVp.panY; "
                            "c.dispatchEvent(new MouseEvent('mousedown', {clientX: sx, clientY: sy, bubbles: true})); "
                            "c.dispatchEvent(new MouseEvent('mousemove', {clientX: sx + 18, clientY: sy + 12, bubbles: true})); "
                            "window.dispatchEvent(new MouseEvent('mouseup', {bubbles: true})); "
                            "const after = window.__spatialDebug(); "
                            "return {du: after.markers[idx].u - m.u, dv: after.markers[idx].v - m.v}; })()"
                        )
                        assert drag_check["du"] > 1.0 and drag_check["dv"] > 1.0, f"Marker drag failed: {drag_check}"
                        await cdp.eval_js("document.getElementById('confirmPosBtn').click()")
                        await cdp.wait_for("document.getElementById('posASelect').options.length >= 2")
                        print(f"Step 9 OK: marker drag (du={drag_check['du']:.1f}, dv={drag_check['dv']:.1f}), E1 & E2 confirmed positions =", await cdp.eval_js("document.getElementById('posASelect').options.length"))

                        # Step 10-11: Measure E1 -> E2 + Select Analytical Export
                        await cdp.eval_js("document.getElementById('posASelect').selectedIndex = 0; document.getElementById('posBSelect').selectedIndex = 1;")
                        await cdp.eval_js("document.getElementById('measureBtn').click()")
                        await cdp.wait_for("document.getElementById('savedMeasurementsText').textContent.includes('MEAS1') && document.getElementById('measureText').textContent.includes('m (')")
                        await cdp.eval_js(f"document.getElementById('evidenceSelect').value = '{ev1.ref}'; document.getElementById('posSelect').selectedIndex = 0;")
                        await cdp.eval_js("document.getElementById('selectExportBtn').click()")
                        await cdp.wait_for("document.getElementById('exportSelectionText').textContent.includes('selected')")
                        print("Step 10-11 OK:", await cdp.eval_js("document.getElementById('measureText').textContent"), "|", await cdp.eval_js("document.getElementById('exportSelectionText').textContent"))

                        # Step 12: Case switch CASE-BR-2 -> CASE-BR-1
                        await cdp.eval_js("document.getElementById('caseSelect').value = 'CASE-BR-2'; document.getElementById('caseSelect').dispatchEvent(new Event('change'))")
                        await cdp.wait_for("document.getElementById('photoSelect').options.length === 0")
                        await cdp.eval_js("document.getElementById('caseSelect').value = 'CASE-BR-1'; document.getElementById('caseSelect').dispatchEvent(new Event('change'))")
                        await cdp.wait_for("document.getElementById('savedMeasurementsText').textContent.includes('MEAS1')")
                        print("Step 12 OK: Case switch cleared & restored CASE-BR-1 cleanly")

                        assert not cdp.console_errors, f"Console errors: {cdp.console_errors}"
                        assert not cdp.page_exceptions, f"Page exceptions: {cdp.page_exceptions}"

            # Step 13: Restart server on same workspace directory & reload browser
            with InvestigationWorkspace(ws_root) as ws2:
                with SpatialWorkspaceServer(ws2, host="127.0.0.1", port=0) as srv2:
                    async with _CDPClient(ws_target_url) as cdp2:
                        await cdp2.call("Page.navigate", {"url": f"{srv2.base_url}/"})
                        await cdp2.wait_for("document.getElementById('savedMeasurementsText').textContent.includes('MEAS1')")
                        await cdp2.wait_for("document.getElementById('exportSelectionText').textContent.includes('selected')")
                        await cdp2.wait_for("document.getElementById('calStatusBadge').textContent.includes('confirmed')")
                        print(
                            "Step 13 OK (Restart Durability):",
                            await cdp2.eval_js("document.getElementById('planeStatusBadge').textContent"),
                            "|",
                            await cdp2.eval_js("document.getElementById('savedMeasurementsText').textContent"),
                            "|",
                            await cdp2.eval_js("document.getElementById('exportSelectionText').textContent"),
                        )
                        assert not cdp2.console_errors, f"Console errors after restart: {cdp2.console_errors}"
                        assert not cdp2.page_exceptions, f"Page exceptions after restart: {cdp2.page_exceptions}"
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()

    print("BROWSER_E2E_PASS (0 console errors, 0 page exceptions)")
    return 0


def main() -> int:
    return asyncio.run(_run_browser_workflow())


if __name__ == "__main__":
    raise SystemExit(main())
