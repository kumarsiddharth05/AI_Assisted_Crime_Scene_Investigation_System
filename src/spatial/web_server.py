"""Localhost-only stdlib HTTP servers for Module 3 (Phase S2 prototype & Phase S7 workspace)."""

from __future__ import annotations

import argparse
import io
import json
import math
import re
import threading
import uuid
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import cv2
import numpy as np
from PIL import Image

from src.case_context import CaseContextService, SQLiteYoloStore
from src.persistence import InvestigationWorkspace
from src.persistence.assets import compute_sha256_file
from src.persistence.exceptions import PersistenceError, RecordNotFoundError
from src.spatial.config import CORNER_LABELS, DEFAULT_RENDER_PX_PER_UNIT
from src.spatial.coordinates import (
    CanonicalImage,
    CanonicalImagePoint,
    Correspondence,
    PlanePoint,
    build_rectangular_plane_corners,
    load_canonical_image,
)
from src.spatial.exceptions import (
    CalibrationValidationError,
    RevisionConflictError,
    SpatialError,
    SpatialIntegrityError,
    SpatialPersistenceError,
)
from src.spatial.geometry import (
    HomographySolution,
    estimate_homography,
    image_to_plane,
    is_point_in_supported_region,
    plane_to_image,
)
from src.spatial.rectification import RectificationResult, rectify_planar_image
from src.spatial.service import SpatialMappingService
from src.spatial.uncertainty import UncertaintyConfig
from src.yolo.exceptions import IntegrityError as YoloIntegrityError, YoloModuleError

WEB_DIR = Path(__file__).resolve().parent / "web"
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

_INVERSE_EXIF_OPS: dict[int, int] = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_90,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_270,
}


@dataclass
class DraftDetection:
    det_id: str
    evidence_ref: str
    label: str
    bbox_xyxy: tuple[float, float, float, float]
    anchor_uv: tuple[float, float]
    true_plane_xy: tuple[float, float]
    mask: np.ndarray


@dataclass
class DraftScene:
    scene_id: str
    canonical_image: CanonicalImage
    png_bytes: bytes
    plane_width_m: float
    plane_length_m: float
    corners_uv: tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]
    detections: dict[str, DraftDetection] = field(default_factory=dict)


@dataclass
class DraftCalibration:
    calibration_id: str
    scene_id: str
    solution: HomographySolution
    rectification: RectificationResult
    plane_width: float
    plane_length: float


def _encode_png_rgb(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG", compress_level=6)
    return buf.getvalue()


def _encode_mask_rgba_png(mask: np.ndarray, rgba: tuple[int, int, int, int]) -> bytes:
    h, w = int(mask.shape[0]), int(mask.shape[1])
    out = np.zeros((h, w, 4), dtype=np.uint8)
    out[mask] = rgba
    buf = io.BytesIO()
    Image.fromarray(out, mode="RGBA").save(buf, format="PNG", compress_level=6)
    return buf.getvalue()


def build_synthetic_demo_scene(exif_orientation: int = 1, scene_id: str | None = None) -> DraftScene:
    """Build an in-memory 640x480 asymmetric synthetic scene tagged with exif_orientation (1..8)."""
    if not isinstance(exif_orientation, int) or exif_orientation < 1 or exif_orientation > 8:
        raise ValueError(f"exif_orientation must be an integer in 1..8, got {exif_orientation!r}")

    plane_w, plane_l = 4.0, 3.0
    # 400x300 card canvas representing 4.0m x 3.0m (100 px/m)
    card = np.full((300, 400, 3), 220, dtype=np.uint8)
    for gx in range(0, 401, 50):
        cv2.line(card, (gx, 0), (gx, 299), (185, 185, 185), 1)
    for gy in range(0, 301, 50):
        cv2.line(card, (0, gy), (399, gy), (185, 185, 185), 1)

    # Distinct asymmetric corner landmarks: TL=Red, TR=Green, BR=Blue, BL=Yellow
    card[0:45, 0:45] = [230, 40, 40]
    card[0:45, 355:400] = [40, 195, 65]
    card[255:300, 355:400] = [45, 95, 235]
    card[255:300, 0:45] = [235, 210, 40]
    # Asymmetric L-mark near TL
    card[65:155, 70:88] = [30, 30, 30]
    card[137:155, 70:145] = [30, 30, 30]

    card_corners = np.array([[0.0, 0.0], [400.0, 0.0], [400.0, 300.0], [0.0, 300.0]], dtype=np.float64)
    img_corners = np.array([[135.0, 95.0], [505.0, 115.0], [565.0, 415.0], [85.0, 385.0]], dtype=np.float64)
    H_card_to_img, _ = cv2.findHomography(card_corners, img_corners, method=0)

    display_rgb = cv2.warpPerspective(
        card, H_card_to_img, (640, 480), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(40, 44, 52)
    )

    # Exact projective mapping from physical plane (m) -> canonical display image (u, v)
    plane_corners_m = np.array([[0.0, 0.0], [plane_w, 0.0], [plane_w, plane_l], [0.0, plane_l]], dtype=np.float64)
    H_plane_to_img, _ = cv2.findHomography(plane_corners_m, img_corners, method=0)
    H_plane_to_img = np.asarray(H_plane_to_img, dtype=np.float64)

    def _proj_m_to_uv(xm: float, ym: float) -> tuple[float, float]:
        vec = H_plane_to_img @ np.array([xm, ym, 1.0], dtype=np.float64)
        return float(vec[0] / vec[2]), float(vec[1] / vec[2])

    ev_specs = [
        ("d1", "evidence.E1", "Knife (synthetic)", (1.20, 1.00), (220, 70, 70)),
        ("d2", "evidence.E2", "Wallet (synthetic)", (3.00, 2.20), (60, 170, 220)),
    ]
    detections: dict[str, DraftDetection] = {}
    for det_id, ev_ref, label, (xm, ym), color in ev_specs:
        u_c, v_c = _proj_m_to_uv(xm, ym)
        # Draw a small object marker in display_rgb above anchor (u_c, v_c) so bottom-center = anchor
        x1 = max(0, int(round(u_c - 18)))
        y1 = max(0, int(round(v_c - 28)))
        x2 = min(639, int(round(u_c + 18)))
        y2 = min(479, int(round(v_c)))
        display_rgb[y1 : y2 + 1, x1 : x2 + 1] = color
        mask = np.zeros((480, 640), dtype=bool)
        mask[y1 : y2 + 1, x1 : x2 + 1] = True
        detections[det_id] = DraftDetection(
            det_id=det_id,
            evidence_ref=ev_ref,
            label=label,
            bbox_xyxy=(float(x1), float(y1), float(x2), float(y2)),
            anchor_uv=(u_c, v_c),
            true_plane_xy=(xm, ym),
            mask=mask,
        )

    # Encode JPEG with inverse EXIF op so load_canonical_image() recovers display_rgb identically
    pil_disp = Image.fromarray(display_rgb, mode="RGB")
    op = _INVERSE_EXIF_OPS.get(exif_orientation)
    pil_raw = pil_disp.transpose(op) if op is not None else pil_disp
    exif = pil_raw.getexif()
    exif[0x0112] = exif_orientation
    jpg_buf = io.BytesIO()
    pil_raw.save(jpg_buf, format="JPEG", quality=95, exif=exif.tobytes())

    canon = load_canonical_image(jpg_buf.getvalue())
    png_bytes = _encode_png_rgb(canon.rgb)
    corners_tuple = (
        (float(img_corners[0, 0]), float(img_corners[0, 1])),
        (float(img_corners[1, 0]), float(img_corners[1, 1])),
        (float(img_corners[2, 0]), float(img_corners[2, 1])),
        (float(img_corners[3, 0]), float(img_corners[3, 1])),
    )
    sid = scene_id or f"demo_exif{exif_orientation}_{uuid.uuid4().hex[:8]}"
    return DraftScene(
        scene_id=sid,
        canonical_image=canon,
        png_bytes=png_bytes,
        plane_width_m=plane_w,
        plane_length_m=plane_l,
        corners_uv=corners_tuple,
        detections=detections,
    )


class PrototypeState:
    """In-memory draft-only state for the S2 prototype (zero SQLite persistence)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.scenes: dict[str, DraftScene] = {}
        self.calibrations: dict[str, DraftCalibration] = {}

    def add_scene(self, scene: DraftScene) -> None:
        with self._lock:
            self.scenes[scene.scene_id] = scene

    def get_scene(self, scene_id: str) -> DraftScene | None:
        if not _SAFE_ID_RE.match(scene_id):
            return None
        with self._lock:
            return self.scenes.get(scene_id)

    def add_calibration(self, cal: DraftCalibration) -> None:
        with self._lock:
            self.calibrations[cal.calibration_id] = cal

    def get_calibration(self, cal_id: str) -> DraftCalibration | None:
        if not _SAFE_ID_RE.match(cal_id):
            return None
        with self._lock:
            return self.calibrations.get(cal_id)


def _scene_payload(scene: DraftScene) -> dict[str, Any]:
    return {
        "scene_id": scene.scene_id,
        "draft_only": True,
        "exif_orientation": scene.canonical_image.exif_orientation,
        "raw_width": scene.canonical_image.raw_width,
        "raw_height": scene.canonical_image.raw_height,
        "canonical_width": scene.canonical_image.width,
        "canonical_height": scene.canonical_image.height,
        "source_sha256": scene.canonical_image.source_sha256,
        "plane_width_m": scene.plane_width_m,
        "plane_length_m": scene.plane_length_m,
        "suggested_corners": [
            {"label": CORNER_LABELS[i], "u": scene.corners_uv[i][0], "v": scene.corners_uv[i][1]}
            for i in range(4)
        ],
        "image_url": f"/api/scenes/{scene.scene_id}/image.png",
        "detections": [
            {
                "det_id": d.det_id,
                "evidence_ref": d.evidence_ref,
                "label": d.label,
                "bbox_xyxy": list(d.bbox_xyxy),
                "anchor_uv": list(d.anchor_uv),
                "true_plane_xy": list(d.true_plane_xy),
                "mask_url": f"/api/scenes/{scene.scene_id}/masks/{d.det_id}.png",
            }
            for d in scene.detections.values()
        ],
    }


def _make_handler(state: PrototypeState) -> type[BaseHTTPRequestHandler]:
    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            self._send_bytes(status, "application/json; charset=utf-8", json.dumps(payload).encode("utf-8"))

        def _read_json_body(self) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length", "0")
            try:
                length = int(raw_len)
            except ValueError as exc:
                raise ValueError("Invalid Content-Length header.") from exc
            if length <= 0 or length > 1_048_576:
                raise ValueError("Request JSON body must be between 1 byte and 1 MiB.")
            raw = self.rfile.read(length)
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object.")
            return data

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/" or path == "/index.html":
                self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", (WEB_DIR / "index.html").read_bytes())
                return
            if path == "/canvas.js":
                self._send_bytes(HTTPStatus.OK, "application/javascript; charset=utf-8", (WEB_DIR / "canvas.js").read_bytes())
                return
            if path == "/workspace.js":
                self._send_bytes(HTTPStatus.OK, "application/javascript; charset=utf-8", (WEB_DIR / "workspace.js").read_bytes())
                return
            if path == "/styles.css":
                self._send_bytes(HTTPStatus.OK, "text/css; charset=utf-8", (WEB_DIR / "styles.css").read_bytes())
                return
            if path == "/api/health":
                self._send_json(HTTPStatus.OK, {"status": "ok", "phase": "S2_prototype", "draft_only": True})
                return
            if path == "/api/demo-scene":
                qs = parse_qs(parsed.query)
                try:
                    exif_tag = int(qs.get("exif_orientation", ["1"])[0])
                    scene = build_synthetic_demo_scene(exif_orientation=exif_tag)
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                state.add_scene(scene)
                self._send_json(HTTPStatus.OK, _scene_payload(scene))
                return

            m_img = re.fullmatch(r"/api/scenes/([A-Za-z0-9_-]{1,64})/image\.png", path)
            if m_img:
                scene = state.get_scene(m_img.group(1))
                if scene is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Scene not found."})
                    return
                self._send_bytes(HTTPStatus.OK, "image/png", scene.png_bytes)
                return

            m_mask = re.fullmatch(r"/api/scenes/([A-Za-z0-9_-]{1,64})/masks/([A-Za-z0-9_-]{1,64})\.png", path)
            if m_mask:
                scene = state.get_scene(m_mask.group(1))
                if scene is None or m_mask.group(2) not in scene.detections:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Mask not found."})
                    return
                det = scene.detections[m_mask.group(2)]
                rgba = (230, 70, 70, 110) if det.det_id == "d1" else (60, 170, 220, 110)
                self._send_bytes(HTTPStatus.OK, "image/png", _encode_mask_rgba_png(det.mask, rgba))
                return

            m_rect = re.fullmatch(r"/api/calibrations/([A-Za-z0-9_-]{1,64})/rectified\.png", path)
            if m_rect:
                cal = state.get_calibration(m_rect.group(1))
                if cal is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Calibration not found."})
                    return
                self._send_bytes(HTTPStatus.OK, "image/png", cal.rectification.png_bytes)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found."})

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            try:
                body = self._read_json_body()
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON request: {exc}"})
                return

            if path == "/api/demo-scene":
                try:
                    exif_tag = int(body.get("exif_orientation", 1))
                    scene = build_synthetic_demo_scene(exif_orientation=exif_tag)
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                state.add_scene(scene)
                self._send_json(HTTPStatus.OK, _scene_payload(scene))
                return

            if path == "/api/draft/calibrate":
                self._handle_calibrate(body)
                return
            if path == "/api/draft/map-point":
                self._handle_map_point(body)
                return
            if path == "/api/draft/inverse-map-point":
                self._handle_inverse_map_point(body)
                return
            if path == "/api/draft/measure":
                self._handle_measure(body)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found."})

        def _handle_calibrate(self, body: dict[str, Any]) -> None:
            scene_id = str(body.get("scene_id", ""))
            scene = state.get_scene(scene_id)
            if scene is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Scene not found."})
                return

            cal_state = str(body.get("calibration_state", "metric_calibrated"))
            raw_corners = body.get("corners")
            if not isinstance(raw_corners, list) or len(raw_corners) != 4:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "corners must be a 4-element list."})
                return

            try:
                if cal_state == "metric_calibrated":
                    pw = float(body["plane_width_m"])
                    pl = float(body["plane_length_m"])
                    aspect = None
                    unit = "meters"
                    plane_corners = build_rectangular_plane_corners(pw, pl, unit="meters")
                elif cal_state == "rectified_unscaled":
                    aspect = float(body["aspect_ratio"])
                    if not math.isfinite(aspect) or aspect <= 0.0:
                        raise ValueError("aspect_ratio must be finite positive.")
                    pw, pl = aspect, 1.0
                    unit = "relative"
                    plane_corners = build_rectangular_plane_corners(pw, pl, unit="relative")
                else:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Unsupported calibration_state: {cal_state!r}"})
                    return

                corrs = []
                for idx, item in enumerate(raw_corners):
                    if not isinstance(item, dict):
                        raise ValueError("Each corner must be an object with u and v.")
                    corrs.append(
                        Correspondence(
                            image_point=CanonicalImagePoint(float(item["u"]), float(item["v"])),
                            plane_point=plane_corners[idx],
                            label=str(item.get("label", CORNER_LABELS[idx])),
                        )
                    )

                sol = estimate_homography(
                    corrs,
                    scene.canonical_image.width,
                    scene.canonical_image.height,
                    method="four_point",
                    calibration_state=cal_state,
                    plane_width=pw if cal_state == "metric_calibrated" else None,
                    plane_length=pl if cal_state == "metric_calibrated" else None,
                    aspect_ratio=aspect,
                )
                req_px = float(body.get("pixels_per_unit", DEFAULT_RENDER_PX_PER_UNIT))
                rect = rectify_planar_image(
                    scene.canonical_image,
                    sol.H,
                    plane_width=pw,
                    plane_length=pl,
                    unit=unit,
                    pixels_per_unit=req_px,
                    auto_clamp_resolution=True,
                )
            except (SpatialError, KeyError, TypeError, ValueError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            cal_id = f"cal_{uuid.uuid4().hex[:10]}"
            state.add_calibration(
                DraftCalibration(
                    calibration_id=cal_id,
                    scene_id=scene_id,
                    solution=sol,
                    rectification=rect,
                    plane_width=pw,
                    plane_length=pl,
                )
            )
            self._send_json(
                HTTPStatus.OK,
                {
                    "calibration_id": cal_id,
                    "scene_id": scene_id,
                    "draft_only": True,
                    "calibration_state": sol.calibration_state,
                    "unit": sol.unit,
                    "plane_width": pw,
                    "plane_length": pl,
                    "H_img_to_plane": sol.H.tolist(),
                    "H_plane_to_img": sol.H_inv.tolist(),
                    "quality_state": sol.quality_state,
                    "diagnostics": {
                        "normalized_condition_number": sol.normalized_condition_number,
                        "inverse_consistency_error": sol.inverse_consistency_error,
                        "round_trip_corner_error_px": sol.round_trip_corner_error_px,
                        "denominator_ratio": sol.denominator_ratio,
                        "perturbation_max_shift": sol.perturbation_max_shift,
                        "independent_accuracy_established": sol.checkpoint_evaluation.independent_accuracy_established,
                        "warnings": list(sol.warnings),
                    },
                    "rectified_width": rect.output_width,
                    "rectified_height": rect.output_height,
                    "pixels_per_unit": rect.effective_pixels_per_unit,
                    "rectified_image_url": f"/api/calibrations/{cal_id}/rectified.png",
                },
            )

        def _handle_map_point(self, body: dict[str, Any]) -> None:
            cal = state.get_calibration(str(body.get("calibration_id", "")))
            if cal is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Calibration not found."})
                return
            try:
                u = float(body["u"])
                v = float(body["v"])
                img_pt = CanonicalImagePoint(u, v)
                pln_pt = image_to_plane(cal.solution.H, img_pt, unit=cal.solution.unit)
                supported = is_point_in_supported_region(img_pt, cal.solution.supported_polygon_px)
            except (SpatialError, KeyError, TypeError, ValueError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._send_json(
                HTTPStatus.OK,
                {
                    "plane_x": pln_pt.x,
                    "plane_y": pln_pt.y,
                    "unit": pln_pt.unit,
                    "supported": supported,
                },
            )

        def _handle_inverse_map_point(self, body: dict[str, Any]) -> None:
            cal = state.get_calibration(str(body.get("calibration_id", "")))
            scene = state.get_scene(cal.scene_id) if cal else None
            if cal is None or scene is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Calibration not found."})
                return
            try:
                if "plane_x" in body and "plane_y" in body:
                    px, py = float(body["plane_x"]), float(body["plane_y"])
                elif "col" in body and "row" in body:
                    s = cal.rectification.effective_pixels_per_unit
                    px, py = float(body["col"]) / s, float(body["row"]) / s
                else:
                    raise ValueError("Provide either (plane_x, plane_y) or (col, row).")

                img_pt = plane_to_image(cal.solution.H_inv, PlanePoint(px, py, unit=cal.solution.unit))
                in_bounds = 0.0 <= img_pt.u <= float(scene.canonical_image.width) and 0.0 <= img_pt.v <= float(
                    scene.canonical_image.height
                )
                supported = in_bounds and is_point_in_supported_region(img_pt, cal.solution.supported_polygon_px)
                if not supported:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {
                            "error": "Point maps outside the supported calibrated region.",
                            "u": img_pt.u,
                            "v": img_pt.v,
                            "supported": False,
                        },
                    )
                    return
            except (SpatialError, KeyError, TypeError, ValueError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            self._send_json(
                HTTPStatus.OK,
                {
                    "u": img_pt.u,
                    "v": img_pt.v,
                    "supported": True,
                },
            )

        def _handle_measure(self, body: dict[str, Any]) -> None:
            cal = state.get_calibration(str(body.get("calibration_id", "")))
            if cal is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Calibration not found."})
                return
            if cal.solution.calibration_state != "metric_calibrated":
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "Metric distance measurement is disabled for unscaled calibrations."},
                )
                return
            try:
                p1 = body["p1"]
                p2 = body["p2"]
                x1, y1 = float(p1["plane_x"]), float(p1["plane_y"])
                x2, y2 = float(p2["plane_x"]), float(p2["plane_y"])
                if not all(math.isfinite(val) for val in (x1, y1, x2, y2)):
                    raise ValueError("Measurement coordinates must be finite.")
                dx = x2 - x1
                dy = y2 - y1
                dist = math.hypot(dx, dy)
            except (KeyError, TypeError, ValueError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._send_json(
                HTTPStatus.OK,
                {"distance_m": dist, "dx_m": dx, "dy_m": dy, "unit": "meters", "draft_only": True},
            )

    return _Handler


class SpatialPrototypeServer:
    """Thread-safe localhost-only HTTP server wrapper for Module 3 S2 prototype."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0) -> None:
        if host != "127.0.0.1":
            raise ValueError("SpatialPrototypeServer must bind strictly to 127.0.0.1.")
        self.host = host
        self.state = PrototypeState()
        self._httpd = ThreadingHTTPServer((host, port), _make_handler(self.state))
        self.port = int(self._httpd.server_address[1])
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start_in_background(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def serve_forever(self) -> None:
        self._httpd.serve_forever()

    def __enter__(self) -> SpatialPrototypeServer:
        self.start_in_background()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Module 3 Phase S2 Localhost Spatial Prototype")
    parser.add_argument("--port", type=int, default=8765, help="Localhost port (default: 8765)")
    args = parser.parse_args(argv)
    srv = SpatialPrototypeServer(host="127.0.0.1", port=args.port)
    print(f"Module 3 S2 Spatial Prototype listening on {srv.base_url} (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# ---------------------------------------------------------------------------
# Phase S7 — Unit Normalization, Security Guards & Persistent Workspace Server
# ---------------------------------------------------------------------------

_UNIT_TO_METERS: dict[str, float] = {
    "m": 1.0,
    "meter": 1.0,
    "meters": 1.0,
    "cm": 0.01,
    "centimeter": 0.01,
    "centimeters": 0.01,
    "mm": 0.001,
    "millimeter": 0.001,
    "millimeters": 0.001,
    "ft": 0.3048,
    "foot": 0.3048,
    "feet": 0.3048,
    "in": 0.0254,
    "inch": 0.0254,
    "inches": 0.0254,
}

_MAX_WORKSPACE_BODY_BYTES: int = 2_097_152  # 2 MiB
_SAFE_WORKSPACE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")


def normalize_length_to_meters(value: float, unit: str) -> float:
    """Explicitly convert a positive finite physical length into meters."""
    if not isinstance(unit, str) or not unit.strip():
        raise CalibrationValidationError("An explicit physical unit (e.g. 'm', 'cm', 'mm', 'ft', 'in') is required.")
    key = unit.strip().lower()
    factor = _UNIT_TO_METERS.get(key)
    if factor is None:
        raise CalibrationValidationError(
            f"Unsupported physical unit {unit!r}. Allowed: m, cm, mm, ft, in."
        )
    try:
        val = float(value)
    except (TypeError, ValueError) as exc:
        raise CalibrationValidationError(f"Length value must be numeric, got {value!r}.") from exc
    if not math.isfinite(val) or val <= 0.0:
        raise CalibrationValidationError(f"Length value must be finite and > 0, got {value!r}.")
    return float(val * factor)


def _validate_safe_id(raw: str, label: str = "identifier") -> str:
    if not isinstance(raw, str) or "\x00" in raw or ".." in raw or "/" in raw or "\\" in raw:
        raise CalibrationValidationError(f"Invalid {label}.")
    if not _SAFE_WORKSPACE_ID_RE.fullmatch(raw):
        raise CalibrationValidationError(f"Invalid {label}.")
    return raw


def _is_localhost_origin(origin: str) -> bool:
    parsed = urlparse(origin.strip())
    return parsed.scheme in ("http", "https") and (parsed.hostname or "").lower() in ("127.0.0.1", "localhost", "::1")


class _LRUCache:
    def __init__(self, max_entries: int = 64) -> None:
        self._max = max(4, int(max_entries))
        self._data: OrderedDict[tuple[Any, ...], bytes] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: tuple[Any, ...]) -> bytes | None:
        with self._lock:
            val = self._data.get(key)
            if val is not None:
                self._data.move_to_end(key)
            return val

    def put(self, key: tuple[Any, ...], value: bytes) -> None:
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self._max:
                self._data.popitem(last=False)


class SpatialWorkspaceServer:
    """Thread-safe localhost-only persistent SQLite HTTP server for Module 3 Phase S7."""

    def __init__(
        self,
        workspace: InvestigationWorkspace,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        actor: str = "investigator",
        max_cache_entries: int = 64,
    ) -> None:
        if host != "127.0.0.1":
            raise ValueError("SpatialWorkspaceServer must bind strictly to 127.0.0.1.")
        self.workspace = workspace
        self.host = host
        self.default_actor = actor
        from src.reporting.service import ReportGenerationService

        self.ctx_svc = CaseContextService(workspace)
        self.yolo_store = SQLiteYoloStore(workspace)
        self.spatial_svc = SpatialMappingService(workspace)
        self.report_svc = ReportGenerationService(workspace)
        self._cache = _LRUCache(max_entries=max_cache_entries)
        self._httpd = ThreadingHTTPServer((host, port), self._make_handler())
        self.port = int(self._httpd.server_address[1])
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start_in_background(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def serve_forever(self) -> None:
        self._httpd.serve_forever()

    def __enter__(self) -> SpatialWorkspaceServer:
        self.start_in_background()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    def _photo_integrity_ok(self, case_id: str, photo_rec: Any) -> bool:
        try:
            abs_path = self.workspace.assets.resolve_asset_path(case_id, photo_rec.original_path)
            if not abs_path.is_file():
                return False
            return compute_sha256_file(abs_path) == photo_rec.sha256
        except Exception:
            return False

    def _load_cached_canonical_png(self, case_id: str, photo_rec: Any) -> bytes:
        abs_path = self.workspace.assets.resolve_asset_path(case_id, photo_rec.original_path)
        if not abs_path.is_file():
            raise SpatialIntegrityError(f"Original photo '{photo_rec.photo_id}' is missing on disk.")
        actual_sha = compute_sha256_file(abs_path)
        if actual_sha != photo_rec.sha256:
            raise SpatialIntegrityError(
                f"SHA-256 mismatch for photo '{photo_rec.photo_id}'; authoritative mapping blocked."
            )
        key = ("img", case_id, photo_rec.photo_id, actual_sha)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        canonical = load_canonical_image(abs_path)
        png_bytes = _encode_png_rgb(canonical.rgb)
        self._cache.put(key, png_bytes)
        return png_bytes

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        srv = self

        class _WorkspaceHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_bytes(
                self,
                status: int,
                content_type: str,
                body: bytes,
                *,
                extra_headers: dict[str, str] | None = None,
            ) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                if extra_headers:
                    for hk, hv in extra_headers.items():
                        self.send_header(hk, hv)
                self.end_headers()
                self.wfile.write(body)

            def _send_json(self, status: int, payload: dict[str, Any]) -> None:
                self._send_bytes(status, "application/json; charset=utf-8", json.dumps(payload).encode("utf-8"))

            def _send_error_from_exc(self, exc: Exception) -> None:
                from src.reporting.exceptions import ReportIntegrityError, ReportingError

                if isinstance(exc, (SpatialIntegrityError, YoloIntegrityError, ReportIntegrityError)):
                    self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
                elif isinstance(exc, RevisionConflictError):
                    self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
                elif isinstance(exc, RecordNotFoundError):
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                elif isinstance(exc, SpatialPersistenceError):
                    msg = str(exc)
                    status = HTTPStatus.NOT_FOUND if "not found" in msg.lower() else HTTPStatus.BAD_REQUEST
                    self._send_json(status, {"error": msg})
                elif isinstance(exc, (SpatialError, YoloModuleError, ReportingError, PersistenceError, ValueError, KeyError, TypeError)):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                else:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Internal spatial workspace error."})

            def _check_origin_and_read_json(self) -> dict[str, Any] | None:
                origin = self.headers.get("Origin")
                if origin is not None and not _is_localhost_origin(origin):
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Non-localhost Origin rejected."})
                    return None
                raw_len = self.headers.get("Content-Length", "0")
                try:
                    length = int(raw_len)
                except ValueError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length header."})
                    return None
                if length > _MAX_WORKSPACE_BODY_BYTES:
                    self._send_json(
                        HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                        {"error": "Request body exceeds 2 MiB limit."},
                    )
                    return None
                if length <= 0:
                    return {}
                raw = self.rfile.read(length)
                try:
                    data = json.loads(raw.decode("utf-8"))
                except Exception:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON request body."})
                    return None
                if not isinstance(data, dict):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "JSON body must be an object."})
                    return None
                return data

            def do_GET(self) -> None:
                try:
                    self._handle_get()
                except Exception as exc:
                    self._send_error_from_exc(exc)

            def do_POST(self) -> None:
                body = self._check_origin_and_read_json()
                if body is None:
                    return
                try:
                    self._handle_post(body)
                except Exception as exc:
                    self._send_error_from_exc(exc)

            def do_PUT(self) -> None:
                body = self._check_origin_and_read_json()
                if body is None:
                    return
                self._send_json(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "Use POST endpoints."})

            def do_DELETE(self) -> None:
                body = self._check_origin_and_read_json()
                if body is None:
                    return
                self._send_json(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "Append-only spatial store forbids DELETE."})

            def _handle_get(self) -> None:
                path = unquote(urlparse(self.path).path)
                if path == "/" or path == "/index.html":
                    self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", (WEB_DIR / "index.html").read_bytes())
                    return
                if path == "/canvas.js":
                    self._send_bytes(HTTPStatus.OK, "application/javascript; charset=utf-8", (WEB_DIR / "canvas.js").read_bytes())
                    return
                if path == "/workspace.js":
                    self._send_bytes(HTTPStatus.OK, "application/javascript; charset=utf-8", (WEB_DIR / "workspace.js").read_bytes())
                    return
                if path == "/styles.css":
                    self._send_bytes(HTTPStatus.OK, "text/css; charset=utf-8", (WEB_DIR / "styles.css").read_bytes())
                    return
                if path == "/favicon.ico":
                    self._send_bytes(HTTPStatus.NO_CONTENT, "image/x-icon", b"")
                    return
                if path == "/api/health":
                    self._send_json(HTTPStatus.OK, {"status": "ok", "mode": "workspace_s7"})
                    return
                if path == "/api/cases":
                    cases = [
                        {
                            "case_id": c.case_id,
                            "title": c.title,
                            "status": c.status,
                            "created_at": c.created_at,
                        }
                        for c in srv.ctx_svc.list_cases(include_archived=True)
                    ]
                    self._send_json(HTTPStatus.OK, {"cases": cases})
                    return

                parts = [p for p in path.split("/") if p]
                if len(parts) < 3 or parts[0] != "api" or parts[1] != "cases":
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found."})
                    return

                case_id = _validate_safe_id(parts[2], "case_id")
                srv.spatial_svc.repo.require_case(case_id)
                tail = parts[3:]

                if tail == ["photos"]:
                    photos_out = []
                    for p in srv.yolo_store.list_photos(case_id):
                        cw, ch = (p.height, p.width) if p.exif_orientation in (5, 6, 7, 8) else (p.width, p.height)
                        photos_out.append(
                            {
                                "photo_id": p.photo_id,
                                "ref": p.ref,
                                "room": p.room,
                                "width": p.width,
                                "height": p.height,
                                "canonical_width": cw,
                                "canonical_height": ch,
                                "exif_orientation": p.exif_orientation,
                                "sha256": p.sha256,
                                "integrity_ok": srv._photo_integrity_ok(case_id, p),
                                "image_url": f"/api/cases/{case_id}/photos/{p.photo_id}/image.png",
                            }
                        )
                    self._send_json(HTTPStatus.OK, {"photos": photos_out})
                    return

                if len(tail) == 3 and tail[0] == "photos" and tail[2] == "image.png":
                    photo_id = _validate_safe_id(tail[1], "photo_id")
                    photo_rec = srv.yolo_store.get_photo(case_id, photo_id)
                    png_bytes = srv._load_cached_canonical_png(case_id, photo_rec)
                    self._send_bytes(HTTPStatus.OK, "image/png", png_bytes)
                    return

                if len(tail) == 3 and tail[0] == "photos" and tail[2] == "visual-context":
                    photo_id = _validate_safe_id(tail[1], "photo_id")
                    vctx = srv.spatial_svc.get_photo_visual_context(case_id, photo_id)
                    def _ser(seq: Any) -> list[Any]:
                        out = []
                        for item in seq:
                            if isinstance(item, dict):
                                out.append(item)
                            elif hasattr(item, "to_dict"):
                                out.append(item.to_dict())
                            else:
                                out.append(asdict(item))
                        return out

                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "case_id": vctx.case_id,
                            "photo_id": vctx.photo_id,
                            "canonical_width": vctx.canonical_width,
                            "canonical_height": vctx.canonical_height,
                            "exif_orientation": vctx.exif_orientation,
                            "photo_sha256": vctx.photo_sha256,
                            "confirmed_detections": _ser(vctx.confirmed_detections),
                            "unreviewed_detections": _ser(vctx.unreviewed_detections),
                            "dismissed_detections": _ser(vctx.dismissed_detections),
                            "eligible_evidence": _ser(vctx.eligible_evidence),
                        },
                    )
                    return

                if len(tail) == 4 and tail[0] == "photos" and tail[2] == "masks" and tail[3].endswith(".png"):
                    photo_id = _validate_safe_id(tail[1], "photo_id")
                    det_ref = _validate_safe_id(tail[3][:-4], "det_ref")
                    cands = [c for c in srv.yolo_store.list_candidates(case_id, photo_id=photo_id) if c.ref == det_ref]
                    if not cands:
                        raise SpatialPersistenceError(f"Detection '{det_ref}' not found on photo '{photo_id}'.")
                    cand = cands[0]
                    key = ("mask", case_id, det_ref, cand.mask_sha256 or "")
                    cached = srv._cache.get(key)
                    if cached is None:
                        mask = srv.yolo_store.load_candidate_mask(case_id, det_ref, verify_sha256=True)
                        if mask is None:
                            raise SpatialPersistenceError(f"Mask not available for '{det_ref}'.")
                        rgba = (46, 204, 113, 115) if cand.disposition == "confirmed" else (245, 166, 35, 100)
                        cached = _encode_mask_rgba_png(mask, rgba)
                        srv._cache.put(key, cached)
                    self._send_bytes(HTTPStatus.OK, "image/png", cached)
                    return

                if tail == ["planes"]:
                    planes = []
                    for pl in srv.spatial_svc.repo.list_planes(case_id):
                        revs = [r.to_dict() for r in srv.spatial_svc.repo.list_plane_revisions(case_id, pl.plane_id)]
                        planes.append({"plane": pl.to_dict(), "revisions": revs})
                    self._send_json(HTTPStatus.OK, {"planes": planes})
                    return

                if tail == ["calibrations"]:
                    cals = []
                    for cal in srv.spatial_svc.repo.list_calibrations(case_id):
                        revs_out = []
                        for r in srv.spatial_svc.repo.list_calibration_revisions(case_id, cal.calibration_id):
                            st = srv.spatial_svc.evaluate_calibration_status(case_id, r.calibration_revision_id)
                            cps = [cp.to_dict() for cp in srv.spatial_svc.repo.list_control_points(case_id, r.calibration_revision_id)]
                            ckpts = [ck.to_dict() for ck in srv.spatial_svc.repo.list_checkpoints(case_id, r.calibration_revision_id)]
                            revs_out.append(
                                {
                                    "revision": r.to_dict(),
                                    "status": st.to_dict(),
                                    "control_points": cps,
                                    "checkpoints": ckpts,
                                }
                            )
                        cals.append({"calibration": cal.to_dict(), "revisions": revs_out})
                    self._send_json(HTTPStatus.OK, {"calibrations": cals})
                    return

                if len(tail) == 3 and tail[0] == "calibrations" and tail[2] == "draft-rectified.png":
                    cal_rev_id = _validate_safe_id(tail[1], "calibration_revision_id")
                    cached = srv._cache.get(("draft_rect", case_id, cal_rev_id))
                    if cached is None:
                        raise SpatialPersistenceError(f"Draft rectified preview for '{cal_rev_id}' not found.")
                    self._send_bytes(HTTPStatus.OK, "image/png", cached)
                    return

                if len(tail) == 2 and tail[0] == "assets" and tail[1].endswith(".png"):
                    asset_id = _validate_safe_id(tail[1][:-4], "asset_id")
                    assets = [a for a in srv.spatial_svc.repo.list_spatial_assets(case_id) if a.asset_id == asset_id]
                    if not assets:
                        raise SpatialPersistenceError(f"Spatial asset '{asset_id}' not found in case '{case_id}'.")
                    asset = assets[0]
                    abs_path = srv.workspace.assets.resolve_asset_path(case_id, asset.relpath)
                    if not abs_path.is_file():
                        raise SpatialIntegrityError(f"Spatial asset '{asset_id}' missing on disk.")
                    if compute_sha256_file(abs_path) != asset.sha256:
                        raise SpatialIntegrityError(f"Spatial asset '{asset_id}' SHA-256 mismatch.")
                    self._send_bytes(HTTPStatus.OK, "image/png", abs_path.read_bytes())
                    return

                if tail == ["positions"]:
                    positions = []
                    for pos in srv.spatial_svc.repo.list_positions(case_id):
                        revs_out = []
                        for r in srv.spatial_svc.repo.list_position_revisions(case_id, pos.position_id):
                            st = srv.spatial_svc.evaluate_position_status(case_id, r.position_revision_id)
                            revs_out.append({"revision": r.to_dict(), "status": st.to_dict()})
                        positions.append({"position": pos.to_dict(), "revisions": revs_out})
                    self._send_json(HTTPStatus.OK, {"positions": positions})
                    return

                if tail == ["measurements"]:
                    meas_out = []
                    for m in srv.spatial_svc.repo.list_measurements(case_id):
                        st = srv.spatial_svc.evaluate_measurement_status(case_id, m.measurement_id)
                        meas_out.append({"measurement": m.to_dict(), "status": st.to_dict()})
                    self._send_json(HTTPStatus.OK, {"measurements": meas_out})
                    return

                if len(tail) == 3 and tail[0] == "planes" and tail[2] == "multiphoto":
                    plane_id = _validate_safe_id(tail[1], "plane_id")
                    summary = srv.spatial_svc.get_plane_multiphoto_summary(case_id, plane_id)
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "case_id": summary["case_id"],
                            "plane_id": summary["plane_id"],
                            "calibrated_photos": summary["calibrated_photos"],
                            "observations_by_evidence": summary["observations_by_evidence"],
                            "cross_photo_discrepancies": [d.to_dict() for d in summary["cross_photo_discrepancies"]],
                            "export_resolutions": {k: v.to_dict() for k, v in summary["export_resolutions"].items()},
                        },
                    )
                    return

                if tail == ["integrity"]:
                    sp_diag = srv.spatial_svc.diagnose_spatial_integrity(case_id)
                    ws_diag = srv.workspace.verify_workspace_integrity(raise_on_error=False)
                    self._send_json(
                        HTTPStatus.OK,
                        {"spatial": sp_diag.to_dict(), "workspace": ws_diag},
                    )
                    return

                if tail == ["reports"]:
                    reports_out = []
                    for rpt in srv.report_svc.list_reports(case_id):
                        revs_out = []
                        for rev in rpt.revisions:
                            rd = rev.to_dict()
                            rd.pop("snapshot", None)
                            rd["preview_url"] = f"/api/cases/{case_id}/reports/{rev.report_revision_id}/pdf"
                            rd["download_url"] = f"/api/cases/{case_id}/reports/{rev.report_revision_id}/pdf?download=1"
                            revs_out.append(rd)
                        reports_out.append(
                            {
                                "case_id": rpt.case_id,
                                "report_id": rpt.report_id,
                                "title": rpt.title,
                                "current_revision_id": rpt.current_revision_id,
                                "created_by": rpt.created_by,
                                "created_at": rpt.created_at,
                                "updated_at": rpt.updated_at,
                                "revisions": revs_out,
                            }
                        )
                    self._send_json(HTTPStatus.OK, {"reports": reports_out})
                    return

                if len(tail) == 3 and tail[0] == "reports" and tail[2] == "pdf":
                    rev_id = _validate_safe_id(tail[1], "report_revision_id")
                    pdf_bytes, rev = srv.report_svc.read_report_pdf_bytes(case_id, rev_id)
                    qs = parse_qs(urlparse(self.path).query)
                    as_attachment = qs.get("download", ["0"])[0] in ("1", "true", "yes")
                    disp = "attachment" if as_attachment else "inline"
                    self._send_bytes(
                        HTTPStatus.OK,
                        "application/pdf",
                        pdf_bytes,
                        extra_headers={"Content-Disposition": f'{disp}; filename="{rev.report_revision_id}.pdf"'},
                    )
                    return

                if len(tail) == 3 and tail[0] == "reports" and tail[2] == "integrity":
                    rev_id = _validate_safe_id(tail[1], "report_revision_id")
                    diag = srv.report_svc.verify_report_integrity(case_id, rev_id)
                    self._send_json(HTTPStatus.OK, diag)
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found."})

            def _handle_post(self, body: dict[str, Any]) -> None:
                path = unquote(urlparse(self.path).path)
                parts = [p for p in path.split("/") if p]
                if len(parts) < 4 or parts[0] != "api" or parts[1] != "cases":
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found."})
                    return

                case_id = _validate_safe_id(parts[2], "case_id")
                srv.spatial_svc.repo.require_case(case_id)
                tail = parts[3:]
                actor = str(body.get("actor") or srv.default_actor)

                if tail == ["planes"]:
                    cal_state = str(body.get("calibration_state") or "metric_calibrated")
                    width_m: float | None = None
                    length_m: float | None = None
                    if cal_state == "metric_calibrated":
                        if "unit" in body:
                            unit = str(body["unit"])
                            w_raw = body.get("width", body.get("width_m"))
                            l_raw = body.get("length", body.get("length_m"))
                            width_m = normalize_length_to_meters(w_raw, unit)
                            length_m = normalize_length_to_meters(l_raw, unit)
                        elif "width_m" in body and "length_m" in body:
                            width_m = normalize_length_to_meters(body["width_m"], "m")
                            length_m = normalize_length_to_meters(body["length_m"], "m")
                        else:
                            raise CalibrationValidationError(
                                "metric_calibrated plane requires explicit 'unit' with 'width' and 'length'."
                            )
                    pl, pl_rev = srv.spatial_svc.create_plane(
                        case_id,
                        name=str(body["name"]),
                        surface_type=str(body.get("surface_type") or "floor"),
                        room=body.get("room"),
                        description=body.get("description"),
                        calibration_state=cal_state,
                        width_m=width_m,
                        length_m=length_m,
                        aspect_ratio=float(body["aspect_ratio"]) if body.get("aspect_ratio") is not None else None,
                        origin_description=body.get("origin_description"),
                        axes_description=body.get("axes_description"),
                        actor=actor,
                        confirm=bool(body.get("confirm", False)),
                    )
                    self._send_json(HTTPStatus.OK, {"plane": pl.to_dict(), "revision": pl_rev.to_dict()})
                    return

                if len(tail) == 3 and tail[0] == "planes" and tail[2] == "revisions":
                    plane_id = _validate_safe_id(tail[1], "plane_id")
                    cal_state = str(body.get("calibration_state") or "metric_calibrated")
                    width_m = None
                    length_m = None
                    if cal_state == "metric_calibrated":
                        unit = str(body.get("unit") or ("m" if "width_m" in body else ""))
                        w_raw = body.get("width", body.get("width_m"))
                        l_raw = body.get("length", body.get("length_m"))
                        width_m = normalize_length_to_meters(w_raw, unit)
                        length_m = normalize_length_to_meters(l_raw, unit)
                    pl_rev = srv.spatial_svc.create_plane_revision(
                        case_id,
                        plane_id,
                        calibration_state=cal_state,
                        width_m=width_m,
                        length_m=length_m,
                        aspect_ratio=float(body["aspect_ratio"]) if body.get("aspect_ratio") is not None else None,
                        actor=actor,
                        confirm=bool(body.get("confirm", False)),
                    )
                    self._send_json(HTTPStatus.OK, {"revision": pl_rev.to_dict()})
                    return

                if len(tail) == 5 and tail[0] == "planes" and tail[2] == "revisions" and tail[4] == "confirm":
                    rev_id = _validate_safe_id(tail[3], "plane_revision_id")
                    pl_rev = srv.spatial_svc.confirm_plane_revision(case_id, rev_id)
                    self._send_json(HTTPStatus.OK, {"revision": pl_rev.to_dict()})
                    return

                if tail == ["calibrations", "draft"]:
                    photo_id = _validate_safe_id(str(body["photo_id"]), "photo_id")
                    plane_id = _validate_safe_id(str(body["plane_id"]), "plane_id")
                    photo_rec = srv.yolo_store.get_photo(case_id, photo_id)
                    if not srv._photo_integrity_ok(case_id, photo_rec):
                        raise SpatialIntegrityError(
                            f"Photo '{photo_id}' failed SHA-256 integrity check; cannot create calibration draft."
                        )
                    plane_rec = srv.spatial_svc.repo.get_plane(case_id, plane_id)
                    plane_revs = srv.spatial_svc.repo.list_plane_revisions(case_id, plane_id)
                    active_plane_rev = [r for r in plane_revs if r.plane_revision_id == plane_rec.current_revision_id][0]
                    raw_corrs = body["correspondences"]
                    corrs = [
                        Correspondence(
                            image_point=CanonicalImagePoint(float(c["u"]), float(c["v"])),
                            plane_point=PlanePoint(float(c["x"]), float(c["y"]), unit=active_plane_rev.unit),
                            label=str(c.get("label") or ""),
                        )
                        for c in raw_corrs
                    ]
                    cal, cal_rev = srv.spatial_svc.create_calibration_draft(
                        case_id,
                        photo_id=photo_id,
                        plane_id=plane_id,
                        correspondences=corrs,
                        method=str(body.get("method") or "four_point"),
                        calibration_id=body.get("calibration_id"),
                        actor=actor,
                    )
                    # Render in-memory draft rectified preview
                    abs_photo = srv.workspace.assets.resolve_asset_path(case_id, photo_rec.original_path)
                    canonical = load_canonical_image(abs_photo)
                    pw = active_plane_rev.width_m if active_plane_rev.calibration_state == "metric_calibrated" else (active_plane_rev.aspect_ratio or 1.0)
                    pl_len = active_plane_rev.length_m if active_plane_rev.calibration_state == "metric_calibrated" else 1.0
                    sol = estimate_homography(
                        corrs,
                        canonical.width,
                        canonical.height,
                        method=cal_rev.method,
                        calibration_state=active_plane_rev.calibration_state,
                        plane_width=pw,
                        plane_length=pl_len,
                    )
                    rect = rectify_planar_image(
                        canonical,
                        sol.H,
                        plane_width=float(pw),
                        plane_length=float(pl_len),
                        unit=active_plane_rev.unit,
                        pixels_per_unit=float(body.get("pixels_per_unit") or 100.0),
                    )
                    srv._cache.put(("draft_rect", case_id, cal_rev.calibration_revision_id), rect.png_bytes)
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "calibration": cal.to_dict(),
                            "revision": cal_rev.to_dict(),
                            "diagnostics": cal_rev.diagnostics,
                            "draft_rectified_url": f"/api/cases/{case_id}/calibrations/{cal_rev.calibration_revision_id}/draft-rectified.png",
                        },
                    )
                    return

                if len(tail) == 3 and tail[0] == "calibrations" and tail[2] == "checkpoints":
                    cal_rev_id = _validate_safe_id(tail[1], "calibration_revision_id")
                    cal_revs = [
                        r
                        for c in srv.spatial_svc.repo.list_calibrations(case_id)
                        for r in srv.spatial_svc.repo.list_calibration_revisions(case_id, c.calibration_id)
                        if r.calibration_revision_id == cal_rev_id
                    ]
                    if not cal_revs:
                        raise SpatialPersistenceError(f"Calibration revision '{cal_rev_id}' not found.")
                    plane_revs = [
                        r
                        for p in srv.spatial_svc.repo.list_planes(case_id)
                        for r in srv.spatial_svc.repo.list_plane_revisions(case_id, p.plane_id)
                        if r.plane_revision_id == cal_revs[0].plane_revision_id
                    ]
                    unit = plane_revs[0].unit
                    cp = Correspondence(
                        image_point=CanonicalImagePoint(float(body["u"]), float(body["v"])),
                        plane_point=PlanePoint(float(body["x"]), float(body["y"]), unit=unit),
                        label=str(body.get("label") or ""),
                    )
                    updated_rev = srv.spatial_svc.add_checkpoint_to_draft(case_id, cal_rev_id, cp, actor=actor)
                    ckpts = [ck.to_dict() for ck in srv.spatial_svc.repo.list_checkpoints(case_id, cal_rev_id)]
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "revision": updated_rev.to_dict(),
                            "checkpoints": ckpts,
                            "control_points_count": len(srv.spatial_svc.repo.list_control_points(case_id, cal_rev_id)),
                        },
                    )
                    return

                if len(tail) == 3 and tail[0] == "calibrations" and tail[2] == "confirm":
                    cal_rev_id = _validate_safe_id(tail[1], "calibration_revision_id")
                    rev, asset = srv.spatial_svc.confirm_calibration_revision(
                        case_id,
                        cal_rev_id,
                        actor=actor,
                        pixels_per_unit=float(body.get("pixels_per_unit") or DEFAULT_RENDER_PX_PER_UNIT),
                    )
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "revision": rev.to_dict(),
                            "asset": asset.to_dict(),
                            "asset_url": f"/api/cases/{case_id}/assets/{asset.asset_id}.png",
                        },
                    )
                    return

                if tail == ["positions", "suggest"]:
                    photo_id = _validate_safe_id(str(body["photo_id"]), "photo_id")
                    cal_rev_id = _validate_safe_id(str(body["calibration_revision_id"]), "calibration_revision_id")
                    sug = srv.spatial_svc.suggest_evidence_position(
                        case_id,
                        photo_id,
                        cal_rev_id,
                        evidence_id=body.get("evidence_id"),
                        det_ref=body.get("det_ref"),
                        method=str(body.get("method") or "mask_centroid"),
                    )
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "evidence_id": body.get("evidence_id"),
                            "photo_id": photo_id,
                            "calibration_revision_id": cal_rev_id,
                            "eligible_for_confirmation": sug.eligible_for_confirmation,
                            "warnings": list(sug.warnings),
                            "in_supported_region": sug.in_supported_region,
                            "plane_point": {"x": sug.plane_point.x, "y": sug.plane_point.y, "unit": sug.plane_point.unit},
                            "suggestion": {
                                "u": sug.suggestion.image_point.u,
                                "v": sug.suggestion.image_point.v,
                                "method": sug.suggestion.method,
                                "source_det_ref": sug.suggestion.source_det_ref,
                                "mask_used": sug.suggestion.mask_used,
                                "disclaimer": sug.suggestion.disclaimer,
                            },
                        },
                    )
                    return

                if tail == ["positions", "draft"]:
                    pos, rev = srv.spatial_svc.create_position_draft(
                        case_id,
                        evidence_id=str(body["evidence_id"]),
                        calibration_revision_id=_validate_safe_id(str(body["calibration_revision_id"]), "calibration_revision_id"),
                        image_u=float(body["image_u"]),
                        image_v=float(body["image_v"]),
                        det_ref=body.get("det_ref"),
                        positioning_method=str(body.get("positioning_method") or "manual"),
                        plane_membership_confirmed=bool(body.get("plane_membership_confirmed", True)),
                        off_plane_flag=bool(body.get("off_plane_flag", False)),
                        notes=body.get("notes"),
                        position_id=body.get("position_id"),
                        actor=actor,
                    )
                    self._send_json(HTTPStatus.OK, {"position": pos.to_dict(), "revision": rev.to_dict()})
                    return

                if len(tail) == 3 and tail[0] == "positions" and tail[2] == "confirm":
                    pos_rev_id = _validate_safe_id(tail[1], "position_revision_id")
                    if body.get("plane_membership_confirmed") is False:
                        raise RevisionConflictError(
                            "Investigator must explicitly confirm plane membership before confirming a position."
                        )
                    rev = srv.spatial_svc.confirm_position_revision(case_id, pos_rev_id, actor=actor)
                    self._send_json(HTTPStatus.OK, {"revision": rev.to_dict()})
                    return

                if tail == ["positions", "off-plane"]:
                    rev = srv.spatial_svc.mark_evidence_off_plane(
                        case_id,
                        str(body["evidence_id"]),
                        _validate_safe_id(str(body["photo_id"]), "photo_id"),
                        _validate_safe_id(str(body["calibration_revision_id"]), "calibration_revision_id"),
                        reason=str(body.get("reason") or ""),
                        actor=actor,
                        det_ref=body.get("det_ref"),
                        position_id=body.get("position_id"),
                    )
                    self._send_json(HTTPStatus.OK, {"revision": rev.to_dict()})
                    return

                if tail == ["measurements"]:
                    ucfg = None
                    if body.get("include_uncertainty", True):
                        uc = body.get("uncertainty_config") or {}
                        ucfg = UncertaintyConfig(
                            n_samples=int(uc.get("n_samples", 200)),
                            seed=int(uc.get("seed", 42)),
                            distribution=str(uc.get("distribution", "uniform")),
                            click_error_px=float(uc.get("click_error_px", 2.0)),
                            dimension_uncertainty_m=(
                                (float(uc["dimension_uncertainty_m"][0]), float(uc["dimension_uncertainty_m"][1]))
                                if uc.get("dimension_uncertainty_m") is not None
                                else None
                            ),
                        )
                    res = srv.spatial_svc.measure_positions(
                        case_id,
                        _validate_safe_id(str(body["position_revision_id_a"]), "position_revision_id_a"),
                        _validate_safe_id(str(body["position_revision_id_b"]), "position_revision_id_b"),
                        actor=actor,
                        measurement_type=str(body.get("measurement_type") or "planar_distance"),
                        include_uncertainty=bool(body.get("include_uncertainty", True)),
                        uncertainty_config=ucfg,
                        save=bool(body.get("save", True)),
                    )
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "measurement": res["measurement"].to_dict(),
                            "uncertainty": res["uncertainty"].to_dict() if res["uncertainty"] is not None else None,
                            "persisted_record": res["persisted_record"].to_dict() if res["persisted_record"] is not None else None,
                        },
                    )
                    return

                if tail == ["export-selections"]:
                    sel = srv.spatial_svc.select_export_position(
                        case_id,
                        str(body["evidence_id"]),
                        _validate_safe_id(str(body["position_revision_id"]), "position_revision_id"),
                        actor=actor,
                    )
                    self._send_json(HTTPStatus.OK, {"selection": asdict(sel)})
                    return

                if tail == ["multiphoto", "discrepancy"]:
                    res = srv.spatial_svc.compare_evidence_observations(
                        case_id,
                        _validate_safe_id(str(body["position_revision_id_a"]), "position_revision_id_a"),
                        _validate_safe_id(str(body["position_revision_id_b"]), "position_revision_id_b"),
                        actor=actor,
                        include_uncertainty=bool(body.get("include_uncertainty", True)),
                        save=bool(body.get("save", True)),
                    )
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "discrepancy": res["discrepancy"].to_dict(),
                            "persisted_record": res["persisted_record"].to_dict() if res["persisted_record"] is not None else None,
                        },
                    )
                    return

                if tail == ["reports", "generate"]:
                    from src.reporting.config import ReportConfig

                    cfg_raw = body.get("config") if isinstance(body.get("config"), dict) else body
                    cfg = ReportConfig(
                        include_executive_summary=bool(cfg_raw.get("include_executive_summary", True)),
                        include_notes_section=bool(cfg_raw.get("include_notes_section", True)),
                        include_original_notes_appendix=bool(cfg_raw.get("include_original_notes_appendix", True)),
                        include_confirmed_context_section=bool(cfg_raw.get("include_confirmed_context_section", True)),
                        include_evidence_section=bool(cfg_raw.get("include_evidence_section", True)),
                        include_visual_figures=bool(cfg_raw.get("include_visual_figures", True)),
                        include_timeline_section=bool(cfg_raw.get("include_timeline_section", True)),
                        include_spatial_section=bool(cfg_raw.get("include_spatial_section", True)),
                        include_analytical_section=bool(cfg_raw.get("include_analytical_section", True)),
                        include_disclosures_section=bool(cfg_raw.get("include_disclosures_section", True)),
                        include_historical_analyses=bool(cfg_raw.get("include_historical_analyses", False)),
                        include_unreviewed_detections_appendix=bool(cfg_raw.get("include_unreviewed_detections_appendix", False)),
                    )
                    rpt_id = _validate_safe_id(str(body["report_id"]), "report_id") if body.get("report_id") else None
                    res = srv.report_svc.generate_report(
                        case_id,
                        config=cfg,
                        report_id=rpt_id,
                        title=str(body["title"]) if body.get("title") else None,
                        actor=actor,
                    )
                    rev_dict = res.revision.to_dict()
                    rev_dict.pop("snapshot", None)
                    rev_dict["preview_url"] = f"/api/cases/{case_id}/reports/{res.revision.report_revision_id}/pdf"
                    rev_dict["download_url"] = f"/api/cases/{case_id}/reports/{res.revision.report_revision_id}/pdf?download=1"
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "report": {
                                "case_id": res.report.case_id,
                                "report_id": res.report.report_id,
                                "title": res.report.title,
                                "current_revision_id": res.report.current_revision_id,
                            },
                            "revision": rev_dict,
                        },
                    )
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found."})

        return _WorkspaceHandler

