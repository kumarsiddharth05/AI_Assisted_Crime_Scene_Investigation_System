"""Offline end-to-end tests for Module 3 Phase S7 (SpatialWorkspaceServer & Canvas UI)."""

from __future__ import annotations

import json
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from src.case_context import CaseContextService, VisualPersistenceBridge
from src.persistence import InvestigationWorkspace
from src.spatial.web_server import (
    WEB_DIR,
    SpatialWorkspaceServer,
    build_synthetic_demo_scene,
    normalize_length_to_meters,
)
from src.yolo import StubDetectorBackend, StubSAM3Worker, load_vocabulary


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = {"Content-Type": "application/json"} if payload is not None else {}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def _http_bytes(url: str) -> tuple[int, bytes]:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, err.read()


def test_s7_cli_help_and_unit_normalization() -> None:
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "src.spatial", "--help"],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0
    assert "--workspace-dir" in proc.stdout
    assert "--demo" in proc.stdout

    assert normalize_length_to_meters(400.0, "cm") == pytest.approx(4.0)
    assert normalize_length_to_meters(1000.0, "mm") == pytest.approx(1.0)
    assert normalize_length_to_meters(10.0, "ft") == pytest.approx(3.048)
    assert normalize_length_to_meters(100.0, "in") == pytest.approx(2.54)


def test_s7_workspace_server_full_lifecycle_restart_integrity_and_security(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    scene1 = build_synthetic_demo_scene(exif_orientation=1)
    scene2 = build_synthetic_demo_scene(exif_orientation=6)
    p1_path = tmp_path / "p1.png"
    p2_path = tmp_path / "p2.png"
    p1_path.write_bytes(scene1.png_bytes)
    p2_path.write_bytes(scene2.png_bytes)

    with InvestigationWorkspace(ws_root) as ws:
        ctx_svc = CaseContextService(ws)
        ctx_svc.create_case("CASE-WEB-1", "Web Workspace Case 1")
        ctx_svc.create_case("CASE-WEB-2", "Web Workspace Case 2")
        bridge = VisualPersistenceBridge(ws, ctx_svc)
        yolo_svc = bridge.create_detection_service(StubDetectorBackend())

        p1 = yolo_svc.register_photo("CASE-WEB-1", p1_path, room="study")
        p2 = yolo_svc.register_photo("CASE-WEB-1", p2_path, room="study")

        vocab = load_vocabulary()
        sam1 = yolo_svc.run_sam3_worker(
            "CASE-WEB-1", p1.photo_id, StubSAM3Worker(vocab), vocabulary=vocab, generate_preview=False
        )
        assert len(sam1.candidates) >= 3
        c_e1 = sam1.candidates[0]
        c_e2 = sam1.candidates[1]
        c_unrev = sam1.candidates[2]

        yolo_svc.confirm_detection("CASE-WEB-1", c_e1.ref)
        ev1, _ = yolo_svc.promote_detection_to_evidence("CASE-WEB-1", c_e1.ref, label="Knife")
        yolo_svc.confirm_detection("CASE-WEB-1", c_e2.ref)
        ev2, _ = yolo_svc.promote_detection_to_evidence("CASE-WEB-1", c_e2.ref, label="Casing")

        # Note: c_unrev stays unreviewed; create a 4th dismissed candidate if needed via another run or keep 3
        with SpatialWorkspaceServer(ws, host="127.0.0.1", port=0) as srv:
            base = srv.base_url

            # Health & cases
            st, health = _http_json(f"{base}/api/health")
            assert st == 200 and health["mode"] == "workspace_s7"

            st, cases_res = _http_json(f"{base}/api/cases")
            assert st == 200 and len(cases_res["cases"]) == 2

            st, photos_res = _http_json(f"{base}/api/cases/CASE-WEB-1/photos")
            assert st == 200 and len(photos_res["photos"]) == 2
            assert all(ph["integrity_ok"] is True for ph in photos_res["photos"])

            # Unit normalization: reject cubits, accept cm -> 4.0 x 3.0 m
            st, bad_unit = _http_json(
                f"{base}/api/cases/CASE-WEB-1/planes",
                method="POST",
                payload={"name": "Bad", "width": 4.0, "length": 3.0, "unit": "cubits"},
            )
            assert st == 400 and "unit" in bad_unit["error"].lower()

            st, pl_res = _http_json(
                f"{base}/api/cases/CASE-WEB-1/planes",
                method="POST",
                payload={
                    "name": "Study Floor",
                    "room": "study",
                    "width": 400.0,
                    "length": 300.0,
                    "unit": "cm",
                    "confirm": False,
                },
            )
            assert st == 200
            plane_id = pl_res["plane"]["plane_id"]
            plane_rev_id = pl_res["revision"]["plane_revision_id"]
            assert pl_res["revision"]["width_m"] == pytest.approx(4.0)
            assert pl_res["revision"]["length_m"] == pytest.approx(3.0)

            st, pl_conf = _http_json(
                f"{base}/api/cases/CASE-WEB-1/planes/{plane_id}/revisions/{plane_rev_id}/confirm",
                method="POST",
                payload={},
            )
            assert st == 200 and pl_conf["revision"]["status"] == "confirmed"

            # Unscaled plane for unavailable measurement test
            st, pl_unscaled = _http_json(
                f"{base}/api/cases/CASE-WEB-1/planes",
                method="POST",
                payload={
                    "name": "Unscaled Wall",
                    "surface_type": "wall",
                    "calibration_state": "rectified_unscaled",
                    "aspect_ratio": 4.0 / 3.0,
                    "confirm": True,
                },
            )
            assert st == 200

            # Calibration draft + independent checkpoint (strictly separate from 4 control points)
            plane_corners = [(0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0)]
            corrs = [
                {"u": scene1.corners_uv[i][0], "v": scene1.corners_uv[i][1], "x": plane_corners[i][0], "y": plane_corners[i][1], "label": f"C{i}"}
                for i in range(4)
            ]
            st, cal_draft = _http_json(
                f"{base}/api/cases/CASE-WEB-1/calibrations/draft",
                method="POST",
                payload={"photo_id": p1.photo_id, "plane_id": plane_id, "correspondences": corrs},
            )
            assert st == 200, cal_draft
            cal_rev_id = cal_draft["revision"]["calibration_revision_id"]

            cp_u, cp_v = scene1.detections["d1"].anchor_uv
            cp_x, cp_y = scene1.detections["d1"].true_plane_xy
            st, ck_res = _http_json(
                f"{base}/api/cases/CASE-WEB-1/calibrations/{cal_rev_id}/checkpoints",
                method="POST",
                payload={"u": cp_u, "v": cp_v, "x": cp_x, "y": cp_y, "label": "CP1"},
            )
            assert st == 200
            assert ck_res["control_points_count"] == 4
            assert len(ck_res["checkpoints"]) == 1
            assert ck_res["checkpoints"][0]["residual_error"] < 0.05

            st, cal_conf = _http_json(
                f"{base}/api/cases/CASE-WEB-1/calibrations/{cal_rev_id}/confirm",
                method="POST",
                payload={"pixels_per_unit": 100.0},
            )
            assert st == 200 and cal_conf["revision"]["confirmation_status"] == "confirmed"
            asset_url = cal_conf["asset_url"]

            st_png, png_bytes = _http_bytes(f"{base}{asset_url}")
            assert st_png == 200 and png_bytes[:4] == b"\x89PNG"

            # Visual context & mask PNG
            st, vctx = _http_json(f"{base}/api/cases/CASE-WEB-1/photos/{p1.photo_id}/visual-context")
            assert st == 200 and len(vctx["confirmed_detections"]) == 2
            assert len(vctx["unreviewed_detections"]) >= 1

            st_mask, mask_png = _http_bytes(f"{base}/api/cases/CASE-WEB-1/photos/{p1.photo_id}/masks/{c_e1.ref}.png")
            assert st_mask == 200 and mask_png[:4] == b"\x89PNG"

            # Suggest mask centroid, draft, confirm E1 & E2, edit E1 into draft .R2
            st, sug = _http_json(
                f"{base}/api/cases/CASE-WEB-1/positions/suggest",
                method="POST",
                payload={
                    "photo_id": p1.photo_id,
                    "calibration_revision_id": cal_rev_id,
                    "evidence_id": ev1.ref,
                    "det_ref": c_e1.ref,
                    "method": "mask_centroid",
                },
            )
            assert st == 200 and sug["suggestion"]["mask_used"] is True

            u1, v1 = scene1.detections["d1"].anchor_uv
            u2, v2 = scene1.detections["d2"].anchor_uv
            st, pos1_draft = _http_json(
                f"{base}/api/cases/CASE-WEB-1/positions/draft",
                method="POST",
                payload={
                    "evidence_id": ev1.ref,
                    "calibration_revision_id": cal_rev_id,
                    "image_u": u1,
                    "image_v": v1,
                    "det_ref": c_e1.ref,
                    "positioning_method": "mask_centroid",
                    "plane_membership_confirmed": True,
                },
            )
            assert st == 200
            pos1_id = pos1_draft["position"]["position_id"]
            pos1_r1 = pos1_draft["revision"]["position_revision_id"]

            st, pos1_conf = _http_json(
                f"{base}/api/cases/CASE-WEB-1/positions/{pos1_r1}/confirm",
                method="POST",
                payload={},
            )
            assert st == 200 and pos1_conf["revision"]["confirmation_status"] == "confirmed"

            # Edit confirmed position -> creates draft .R2 while .R1 stays intact
            st, pos1_r2_draft = _http_json(
                f"{base}/api/cases/CASE-WEB-1/positions/draft",
                method="POST",
                payload={
                    "position_id": pos1_id,
                    "evidence_id": ev1.ref,
                    "calibration_revision_id": cal_rev_id,
                    "image_u": u1 + 5.0,
                    "image_v": v1 + 5.0,
                    "positioning_method": "manual",
                    "plane_membership_confirmed": True,
                },
            )
            assert st == 200 and pos1_r2_draft["revision"]["revision_number"] == 2
            assert pos1_r2_draft["revision"]["confirmation_status"] == "draft"

            st, pos2_draft = _http_json(
                f"{base}/api/cases/CASE-WEB-1/positions/draft",
                method="POST",
                payload={
                    "evidence_id": ev2.ref,
                    "calibration_revision_id": cal_rev_id,
                    "image_u": u2,
                    "image_v": v2,
                    "det_ref": c_e2.ref,
                    "positioning_method": "mask_centroid",
                    "plane_membership_confirmed": True,
                },
            )
            pos2_r1 = pos2_draft["revision"]["position_revision_id"]
            st, _ = _http_json(f"{base}/api/cases/CASE-WEB-1/positions/{pos2_r1}/confirm", method="POST", payload={})
            assert st == 200

            # Refusal on unconfirmed draft .R2 measurement (never returns 0.0!)
            st, bad_meas = _http_json(
                f"{base}/api/cases/CASE-WEB-1/measurements",
                method="POST",
                payload={
                    "position_revision_id_a": pos1_r2_draft["revision"]["position_revision_id"],
                    "position_revision_id_b": pos2_r1,
                },
            )
            assert st == 400 and "confirmed" in bad_meas["error"].lower()

            # Valid measurement E1.R1 -> E2.R1 with Monte Carlo uncertainty
            st, meas_res = _http_json(
                f"{base}/api/cases/CASE-WEB-1/measurements",
                method="POST",
                payload={
                    "position_revision_id_a": pos1_r1,
                    "position_revision_id_b": pos2_r1,
                    "include_uncertainty": True,
                    "uncertainty_config": {"n_samples": 100, "seed": 42},
                },
            )
            assert st == 200
            assert meas_res["persisted_record"] is not None
            assert meas_res["uncertainty"]["correlated_shared_calibration"] is True

            # Select analytical export position
            st, sel_res = _http_json(
                f"{base}/api/cases/CASE-WEB-1/export-selections",
                method="POST",
                payload={"evidence_id": ev1.ref, "position_revision_id": pos1_r1},
            )
            assert st == 200 and sel_res["selection"]["position_revision_id"] == pos1_r1

            # Security & case isolation checks (S7.9)
            st, _ = _http_json(
                f"{base}/api/cases/CASE-WEB-2/calibrations/draft",
                method="POST",
                payload={"photo_id": p1.photo_id, "plane_id": plane_id, "correspondences": corrs},
            )
            assert st in (400, 404)

            st, _ = _http_json(
                f"{base}/api/cases/CASE-WEB-1/planes",
                method="POST",
                payload={"name": "Evil", "width": 1.0, "length": 1.0, "unit": "m"},
                headers={"Origin": "https://evil.example"},
            )
            assert st == 403

            st, _ = _http_json(f"{base}/api/cases/..%2Fetc/photos")
            assert st == 400

            import http.client

            hconn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=10)
            hconn.putrequest("POST", "/api/cases/CASE-WEB-1/planes")
            hconn.putheader("Content-Type", "application/json")
            hconn.putheader("Content-Length", str(2_100_000))
            hconn.endheaders()
            hresp = hconn.getresponse()
            assert hresp.status == 413
            hconn.close()

            # Integrity blocking (S7.2): tamper with P2 on disk
            p2_abs = ws.assets.resolve_asset_path("CASE-WEB-1", p2.original_path)
            p2_abs.write_bytes(b"TAMPERED_BYTES")
            st, photos_after = _http_json(f"{base}/api/cases/CASE-WEB-1/photos")
            p2_entry = [ph for ph in photos_after["photos"] if ph["photo_id"] == p2.photo_id][0]
            assert p2_entry["integrity_ok"] is False

            st_img, _ = _http_bytes(f"{base}/api/cases/CASE-WEB-1/photos/{p2.photo_id}/image.png")
            assert st_img == 409

            st_cal_block, _ = _http_json(
                f"{base}/api/cases/CASE-WEB-1/calibrations/draft",
                method="POST",
                payload={"photo_id": p2.photo_id, "plane_id": plane_id, "correspondences": corrs},
            )
            assert st_cal_block == 409

    # Restart durability: reopen fresh workspace & server and verify all persisted records survive
    with InvestigationWorkspace(ws_root) as ws2:
        with SpatialWorkspaceServer(ws2, host="127.0.0.1", port=0) as srv2:
            base2 = srv2.base_url
            st, planes_persisted = _http_json(f"{base2}/api/cases/CASE-WEB-1/planes")
            assert st == 200 and len(planes_persisted["planes"]) == 2
            st, cals_persisted = _http_json(f"{base2}/api/cases/CASE-WEB-1/calibrations")
            assert st == 200 and len(cals_persisted["calibrations"][0]["revisions"][0]["checkpoints"]) == 1
            st, meas_persisted = _http_json(f"{base2}/api/cases/CASE-WEB-1/measurements")
            assert st == 200 and len(meas_persisted["measurements"]) == 1
            st_png2, png2 = _http_bytes(f"{base2}{asset_url}")
            assert st_png2 == 200 and png2[:4] == b"\x89PNG"


def test_s7_frontend_static_assets_include_loupe_checkpoints_toggles_and_seq_guard() -> None:
    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    canvas_js = (WEB_DIR / "canvas.js").read_text(encoding="utf-8")
    workspace_js = (WEB_DIR / "workspace.js").read_text(encoding="utf-8")

    for toggle_id in (
        "toggleBBoxes",
        "toggleMasks",
        "toggleLabels",
        "toggleUnreviewed",
        "toggleConfirmedPos",
        "toggleMeasurements",
        "toggleLoupe",
    ):
        assert toggle_id in html

    assert "drawPrecisionLoupe" in canvas_js
    assert "drawPrecisionLoupe" in workspace_js
    assert "checkpoints" in workspace_js
    assert "activeDraftSeq" in workspace_js

    # Verify all 11 toolbar buttons & 3 selectors are wired in workspace.js
    for ctrl_id in (
        "caseSelect",
        "photoSelect",
        "planeSelect",
        "createPlaneBtn",
        "confirmPlaneBtn",
        "addCheckpointBtn",
        "confirmCalBtn",
        "suggestPosBtn",
        "saveDraftPosBtn",
        "confirmPosBtn",
        "markOffPlaneBtn",
        "selectExportBtn",
        "measureBtn",
        "resetCornersBtn",
    ):
        assert ctrl_id in html
        assert ctrl_id in workspace_js, f"Missing JS wiring for {ctrl_id}"
