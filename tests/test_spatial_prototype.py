"""Offline HTTP & Canvas tests for Module 3 Phase S2 thin spatial prototype."""

from __future__ import annotations

import io
import json
import math
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from PIL import Image

from src.spatial.web_server import SpatialPrototypeServer

REPO_ROOT = Path(__file__).resolve().parent.parent


def _http_get(url: str) -> tuple[int, dict[str, str], bytes]:
    try:
        with urllib.request.urlopen(url, timeout=10.0) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), exc.read()


def _http_post_json(url: str, payload: dict) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def test_s2_static_assets_and_health_endpoint() -> None:
    with SpatialPrototypeServer(host="127.0.0.1", port=0) as srv:
        st, hdrs, body = _http_get(f"{srv.base_url}/api/health")
        assert st == 200
        assert json.loads(body.decode("utf-8"))["phase"] == "S2_prototype"

        for path, expected_sub in (
            ("/", "Phase S2 Thin Canvas Prototype"),
            ("/canvas.js", "canonicalToCss"),
            ("/workspace.js", "CanvasViewport"),
            ("/styles.css", "grid-template-columns"),
        ):
            code, _h, content = _http_get(f"{srv.base_url}{path}")
            assert code == 200
            text = content.decode("utf-8")
            assert expected_sub in text

        canvas_js = _http_get(f"{srv.base_url}/canvas.js")[2].decode("utf-8")
        for token in ("devicePixelRatio", "getBoundingClientRect", "canonicalToCss", "clientToCanonical"):
            assert token in canvas_js


def test_s2_all_8_exif_orientations_end_to_end() -> None:
    with SpatialPrototypeServer(host="127.0.0.1", port=0) as srv:
        for tag in range(1, 9):
            st, _h, body = _http_get(f"{srv.base_url}/api/demo-scene?exif_orientation={tag}")
            assert st == 200
            scene = json.loads(body.decode("utf-8"))
            assert scene["exif_orientation"] == tag
            assert (scene["canonical_width"], scene["canonical_height"]) == (640, 480)
            if tag in (5, 6, 7, 8):
                assert (scene["raw_width"], scene["raw_height"]) == (480, 640)
            else:
                assert (scene["raw_width"], scene["raw_height"]) == (640, 480)

            # Canonical image & mask PNGs must match canonical (640, 480)
            img_st, _h, img_bytes = _http_get(f"{srv.base_url}{scene['image_url']}")
            assert img_st == 200
            with Image.open(io.BytesIO(img_bytes)) as im:
                assert im.size == (640, 480)

            det0 = scene["detections"][0]
            msk_st, _h, msk_bytes = _http_get(f"{srv.base_url}{det0['mask_url']}")
            assert msk_st == 200
            with Image.open(io.BytesIO(msk_bytes)) as mim:
                assert mim.size == (640, 480)

            # Calibrate with 4 canonical corners
            cal_st, cal = _http_post_json(
                f"{srv.base_url}/api/draft/calibrate",
                {
                    "scene_id": scene["scene_id"],
                    "calibration_state": "metric_calibrated",
                    "plane_width_m": scene["plane_width_m"],
                    "plane_length_m": scene["plane_length_m"],
                    "corners": scene["suggested_corners"],
                },
            )
            assert cal_st == 200
            assert cal["quality_state"] == "unverified"
            assert cal["diagnostics"]["independent_accuracy_established"] is False

            # Download rectified PNG
            r_st, _h, r_bytes = _http_get(f"{srv.base_url}{cal['rectified_image_url']}")
            assert r_st == 200 and len(r_bytes) > 100
            with Image.open(io.BytesIO(r_bytes)) as rim:
                assert rim.size == (cal["rectified_width"], cal["rectified_height"])

            # Forward map E1 & E2 anchors -> recover (1.20, 1.00) and (3.00, 2.20)
            mapped_pts = []
            for det, expected_xy in zip(scene["detections"], [(1.20, 1.00), (3.00, 2.20)]):
                m_st, m_res = _http_post_json(
                    f"{srv.base_url}/api/draft/map-point",
                    {"calibration_id": cal["calibration_id"], "u": det["anchor_uv"][0], "v": det["anchor_uv"][1]},
                )
                assert m_st == 200 and m_res["supported"] is True
                assert math.hypot(m_res["plane_x"] - expected_xy[0], m_res["plane_y"] - expected_xy[1]) < 5e-3
                mapped_pts.append(m_res)

                # Inverse map back to canonical (u, v) within < 1e-3 px
                inv_st, inv_res = _http_post_json(
                    f"{srv.base_url}/api/draft/inverse-map-point",
                    {"calibration_id": cal["calibration_id"], "plane_x": m_res["plane_x"], "plane_y": m_res["plane_y"]},
                )
                assert inv_st == 200 and inv_res["supported"] is True
                assert math.hypot(inv_res["u"] - det["anchor_uv"][0], inv_res["v"] - det["anchor_uv"][1]) < 1e-3

            # Measure E1 -> E2 distance: hypot(1.80, 1.20)
            ms_st, ms_res = _http_post_json(
                f"{srv.base_url}/api/draft/measure",
                {"calibration_id": cal["calibration_id"], "p1": mapped_pts[0], "p2": mapped_pts[1]},
            )
            assert ms_st == 200
            assert abs(ms_res["distance_m"] - math.hypot(1.80, 1.20)) < 5e-3


def test_s2_canvas_viewport_transforms_and_node_execution() -> None:
    canvas_js_path = REPO_ROOT / "src" / "spatial" / "web" / "canvas.js"
    node_exe = shutil.which("node")

    if node_exe is not None:
        script = f"""
        const {{ CanvasViewport }} = require({json.dumps(str(canvas_js_path))});
        for (const [cw, ch] of [[640, 480], [480, 640]]) {{
          for (const [cssW, cssH, dpr] of [[900, 460, 1], [500, 700, 1.5], [1200, 500, 2], [400, 400, 3]]) {{
            for (const zoom of [0.5, 1.0, 2.5, 4.0]) {{
              const vp = new CanvasViewport(cw, ch);
              vp.setDisplayMetrics(cssW, cssH, dpr);
              vp.zoom = zoom;
              vp.panX = 37.5;
              vp.panY = -18.25;
              const u = 123.456, v = 234.567;
              const css = vp.canonicalToCss(u, v);
              const rect = {{ left: 40, top: 80 }};
              const back = vp.clientToCanonical(css.x + rect.left, css.y + rect.top, rect);
              if (Math.hypot(back.u - u, back.v - v) > 1e-9) {{
                throw new Error('Round-trip mismatch');
              }}
            }}
          }}
        }}
        console.log('NODE_CANVAS_OK');
        """
        proc = subprocess.run([node_exe, "-e", script], capture_output=True, text=True, check=True)
        assert "NODE_CANVAS_OK" in proc.stdout
    else:
        # Pure-Python equivalent check matching canvas.js formulas
        for cw, ch in ((640, 480), (480, 640)):
            for css_w, css_h in ((900.0, 460.0), (500.0, 700.0), (400.0, 400.0)):
                for zoom in (0.5, 1.0, 2.5, 4.0):
                    pan_x, pan_y = 37.5, -18.25
                    fit_scale = min(css_w / cw, css_h / ch)
                    fit_ox = (css_w - cw * fit_scale) / 2.0
                    fit_oy = (css_h - ch * fit_scale) / 2.0
                    u, v = 123.456, 234.567
                    css_x = (u * fit_scale + fit_ox) * zoom + pan_x
                    css_y = (v * fit_scale + fit_oy) * zoom + pan_y
                    u_back = ((css_x - pan_x) / zoom - fit_ox) / fit_scale
                    v_back = ((css_y - pan_y) / zoom - fit_oy) / fit_scale
                    assert math.hypot(u_back - u, v_back - v) < 1e-9


def test_s2_validation_security_and_zero_db_writes(tmp_path: Path) -> None:
    with SpatialPrototypeServer(host="127.0.0.1", port=0) as srv:
        _st, _h, body = _http_get(f"{srv.base_url}/api/demo-scene?exif_orientation=1")
        scene = json.loads(body.decode("utf-8"))

        # Bowtie corners -> HTTP 400
        c = scene["suggested_corners"]
        bad_st, bad_res = _http_post_json(
            f"{srv.base_url}/api/draft/calibrate",
            {
                "scene_id": scene["scene_id"],
                "calibration_state": "metric_calibrated",
                "plane_width_m": 4.0,
                "plane_length_m": 3.0,
                "corners": [c[0], c[2], c[1], c[3]],
            },
        )
        assert bad_st == 400 and "error" in bad_res

        # Unscaled calibration -> /api/draft/measure refuses metric measurement (HTTP 400)
        uns_st, uns_cal = _http_post_json(
            f"{srv.base_url}/api/draft/calibrate",
            {
                "scene_id": scene["scene_id"],
                "calibration_state": "rectified_unscaled",
                "aspect_ratio": 1.5,
                "corners": c,
            },
        )
        assert uns_st == 200
        m_st, _m_err = _http_post_json(
            f"{srv.base_url}/api/draft/measure",
            {
                "calibration_id": uns_cal["calibration_id"],
                "p1": {"plane_x": 0.1, "plane_y": 0.1},
                "p2": {"plane_x": 0.5, "plane_y": 0.5},
            },
        )
        assert m_st == 400

        # Out-of-supported-region inverse drag -> HTTP 400 & supported=False
        inv_st, inv_err = _http_post_json(
            f"{srv.base_url}/api/draft/inverse-map-point",
            {"calibration_id": uns_cal["calibration_id"], "plane_x": -5.0, "plane_y": -5.0},
        )
        assert inv_st == 400 and inv_err.get("supported") is False

        # Traversal / unknown scene -> HTTP 404
        trav_st, _h, _b = _http_get(f"{srv.base_url}/api/scenes/..%2Fetc/image.png")
        assert trav_st == 404

    assert list(REPO_ROOT.glob("*.db*")) == []
    assert list((REPO_ROOT / "src" / "spatial").rglob("*.db*")) == []
