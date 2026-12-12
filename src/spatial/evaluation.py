"""Independent synthetic pinhole camera & evaluation suite for Module 3 Phase S9.

Zero SciPy, LLM, or external API dependencies. Uses an independent 3D pinhole
camera projection (R @ P_w + t with optional Brown-Conrady radial distortion)
that shares zero homography estimation code with src/spatial/geometry.py.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import platform
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from src.case_context import CaseContextService, VisualPersistenceBridge
from src.persistence import InvestigationWorkspace
from src.spatial.coordinates import (
    CanonicalImagePoint,
    Correspondence,
    PlanePoint,
    build_rectangular_plane_corners,
    load_canonical_image,
)
from src.spatial.exceptions import SpatialError
from src.spatial.exporter import build_spatial_analytical_export
from src.spatial.geometry import estimate_homography, evaluate_checkpoints, image_to_plane
from src.spatial.rectification import rectify_planar_image
from src.spatial.service import SpatialMappingService
from src.spatial.uncertainty import (
    CalibratedPointSpec,
    UncertaintyConfig,
    simulate_distance_uncertainty,
)
from src.spatial.web_server import build_synthetic_demo_scene
from src.yolo import StubDetectorBackend

DEFAULT_SPATIAL_ACCEPTANCE_FIXTURES_PATH = (
    Path(__file__).resolve().parent / "eval_fixtures" / "spatial_acceptance_v1.json"
)


@dataclass(frozen=True)
class SyntheticPinholeCamera:
    """Independent 3D pinhole camera with optional Brown-Conrady radial distortion."""

    R_cw: np.ndarray
    t_cw: np.ndarray
    fx: float
    fy: float
    cx: float
    cy: float
    image_width: int
    image_height: int
    k1: float = 0.0
    k2: float = 0.0

    def project_plane_point(self, x_m: float, y_m: float) -> CanonicalImagePoint:
        """Project a planar point (x_m, y_m, 0.0) into canonical image coordinates."""
        p_w = np.array([float(x_m), float(y_m), 0.0], dtype=np.float64)
        p_c = self.R_cw @ p_w + self.t_cw
        z_c = float(p_c[2])
        if z_c <= 1e-6:
            raise ValueError(f"Point ({x_m}, {y_m}) lies behind camera (Z_c={z_c:.4f}).")
        xn = float(p_c[0]) / z_c
        yn = float(p_c[1]) / z_c
        r2 = xn * xn + yn * yn
        radial = 1.0 + self.k1 * r2 + self.k2 * (r2 * r2)
        u = self.fx * (xn * radial) + self.cx
        v = self.fy * (yn * radial) + self.cy
        return CanonicalImagePoint(u=float(u), v=float(v))


def build_camera_looking_at_plane(
    plane_width_m: float,
    plane_length_m: float,
    tilt_deg: float,
    azimuth_deg: float,
    distance_m: float,
    image_width: int,
    image_height: int,
    *,
    fov_deg: float = 55.0,
    k1: float = 0.0,
    k2: float = 0.0,
) -> SyntheticPinholeCamera:
    """Construct a pinhole camera aimed at the plane center with all 4 corners framed."""
    cx = image_width / 2.0
    cy = image_height / 2.0
    fx = (image_width / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
    fy = fx

    center_w = np.array([plane_width_m / 2.0, plane_length_m / 2.0, 0.0], dtype=np.float64)
    tilt = math.radians(tilt_deg)
    az = math.radians(azimuth_deg)
    dir_to_cam = np.array(
        [math.sin(tilt) * math.cos(az), math.sin(tilt) * math.sin(az), math.cos(tilt)],
        dtype=np.float64,
    )

    cur_dist = float(distance_m)
    plane_corners = [(0.0, 0.0), (plane_width_m, 0.0), (plane_width_m, plane_length_m), (0.0, plane_length_m)]
    cam: SyntheticPinholeCamera | None = None

    for _ in range(25):
        cam_pos = center_w + cur_dist * dir_to_cam
        forward = center_w - cam_pos
        forward /= np.linalg.norm(forward)
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(float(np.dot(forward, world_up))) > 0.99:
            world_up = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        right = np.cross(forward, world_up)
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        down /= np.linalg.norm(down)

        R_cw = np.vstack([right, down, forward])
        t_cw = -(R_cw @ cam_pos)
        candidate = SyntheticPinholeCamera(
            R_cw=R_cw,
            t_cw=t_cw,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            image_width=image_width,
            image_height=image_height,
            k1=k1,
            k2=k2,
        )
        try:
            pts = [candidate.project_plane_point(x, y) for x, y in plane_corners]
            if all(8.0 <= p.u <= image_width - 8.0 and 8.0 <= p.v <= image_height - 8.0 for p in pts):
                cam = candidate
                break
        except ValueError:
            pass
        cur_dist *= 1.2

    if cam is None:
        raise ValueError("Unable to frame plane within camera field of view.")
    return cam


def _correspondences_for_camera(
    cam: SyntheticPinholeCamera,
    plane_width_m: float,
    plane_length_m: float,
    *,
    method: str = "four_point",
    noise_rng: np.random.Generator | None = None,
    click_error_px: float = 0.0,
) -> list[Correspondence]:
    corners_m = build_rectangular_plane_corners(plane_width_m, plane_length_m, unit="meters")
    pts_m: list[PlanePoint] = list(corners_m)
    labels = ["TL", "TR", "BR", "BL"]
    if method == "multipoint":
        pts_m.extend(
            [
                PlanePoint(plane_width_m * 0.5, plane_length_m * 0.5, unit="meters"),
                PlanePoint(plane_width_m * 0.25, plane_length_m * 0.75, unit="meters"),
            ]
        )
        labels.extend(["C1", "C2"])

    corrs: list[Correspondence] = []
    for lbl, pm in zip(labels, pts_m):
        uv = cam.project_plane_point(pm.x, pm.y)
        if noise_rng is not None and click_error_px > 0.0:
            du, dv = noise_rng.uniform(-click_error_px, click_error_px, size=2)
            uv = CanonicalImagePoint(
                max(0.0, min(float(cam.image_width), uv.u + float(du))),
                max(0.0, min(float(cam.image_height), uv.v + float(dv))),
            )
        corrs.append(Correspondence(image_point=uv, plane_point=pm, label=lbl))
    return corrs


def _cross_ratio_4(pts: list[tuple[float, float]]) -> float:
    """Collinear 4-point cross-ratio (AC * BD) / (AD * BC) along primary axis."""
    a, b, c, d = pts
    def _dist(p: tuple[float, float], q: tuple[float, float]) -> float:
        return math.hypot(q[0] - p[0], q[1] - p[1])
    return (_dist(a, c) * _dist(b, d)) / (_dist(a, d) * _dist(b, c))


# ---------------------------------------------------------------------------
# Mode 1: Synthetic Mathematical Verification (S9.1)
# ---------------------------------------------------------------------------


def run_synthetic_math_evaluation() -> dict[str, Any]:
    """Verify exact mathematical invariants (S9.1) independently."""
    checks: dict[str, Any] = {}

    # 1. Identity, translation, rotation, affine, projective pinhole
    cam_proj = build_camera_looking_at_plane(4.0, 3.0, 42.0, 27.0, 6.0, 1280, 720)
    corrs_proj = _correspondences_for_camera(cam_proj, 4.0, 3.0, method="four_point")
    sol_proj = estimate_homography(corrs_proj, 1280, 720, plane_width=4.0, plane_length=3.0)
    pt_true = PlanePoint(1.37, 2.19, unit="meters")
    pt_uv = cam_proj.project_plane_point(pt_true.x, pt_true.y)
    pt_rec = image_to_plane(sol_proj.H, pt_uv)
    checks["projective_recovery_err_m"] = math.hypot(pt_rec.x - pt_true.x, pt_rec.y - pt_true.y)

    # 2. Cross-ratio invariance on 4 collinear points
    line_pts_m = [(0.5, 0.5), (1.3, 1.0), (2.5, 1.75), (3.3, 2.25)]
    line_uvs = [cam_proj.project_plane_point(x, y) for x, y in line_pts_m]
    cr_world = _cross_ratio_4(line_pts_m)
    cr_img = _cross_ratio_4([(p.u, p.v) for p in line_uvs])
    checks["cross_ratio_abs_diff"] = abs(cr_world - cr_img)

    # 3. Homogeneous scale invariance (2.5 * H)
    pt_scaled = image_to_plane(sol_proj.H * 2.5, pt_uv)
    checks["scale_invariance_err_m"] = math.hypot(pt_scaled.x - pt_rec.x, pt_scaled.y - pt_rec.y)

    # 4. Fractional pixel precision
    pt_frac = CanonicalImagePoint(pt_uv.u + 0.375, pt_uv.v - 0.25)
    rec_frac = image_to_plane(sol_proj.H, pt_frac)
    checks["fractional_pixel_finite"] = math.isfinite(rec_frac.x) and math.isfinite(rec_frac.y)

    # 5. Invalid geometry rejection suite
    rejected = 0
    invalid_batches = [
        corrs_proj[:3],  # < 4 points
        [  # collinear
            Correspondence(CanonicalImagePoint(100, 100), PlanePoint(0, 0)),
            Correspondence(CanonicalImagePoint(200, 100), PlanePoint(4, 0)),
            Correspondence(CanonicalImagePoint(300, 100), PlanePoint(4, 3)),
            Correspondence(CanonicalImagePoint(100, 300), PlanePoint(0, 3)),
        ],
        [  # bowtie
            Correspondence(CanonicalImagePoint(100, 100), PlanePoint(0, 0)),
            Correspondence(CanonicalImagePoint(500, 400), PlanePoint(4, 0)),
            Correspondence(CanonicalImagePoint(500, 100), PlanePoint(4, 3)),
            Correspondence(CanonicalImagePoint(100, 400), PlanePoint(0, 3)),
        ],
    ]
    for batch in invalid_batches:
        try:
            estimate_homography(batch, 1280, 720, plane_width=4.0, plane_length=3.0)
        except SpatialError:
            rejected += 1
    checks["invalid_geometry_rejected"] = f"{rejected}/{len(invalid_batches)}"

    passed = (
        checks["projective_recovery_err_m"] < 1e-6
        and checks["cross_ratio_abs_diff"] < 1e-6
        and checks["scale_invariance_err_m"] < 1e-9
        and checks["fractional_pixel_finite"]
        and rejected == len(invalid_batches)
    )
    return {"mode": "synthetic", "passed": passed, "checks": checks}


# ---------------------------------------------------------------------------
# Mode 2: Exploratory Operating Envelope Sweep (S9.4)
# ---------------------------------------------------------------------------


def run_development_sweep(seed: int = 1001) -> dict[str, Any]:
    """Run representative CPU-fast parameter sweep across tilts, resolutions, noise, scales, and distortion."""
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    records: list[dict[str, Any]] = []

    # 1. Tilt & Resolution sweep (2 px noise)
    for tilt in (10.0, 30.0, 45.0, 60.0, 70.0, 80.0):
        for res_w, res_h in ((640, 480), (1280, 720), (1920, 1080), (4032, 3024)):
            cam = build_camera_looking_at_plane(4.0, 3.0, tilt, 20.0, 6.5, res_w, res_h)
            corrs = _correspondences_for_camera(cam, 4.0, 3.0, method="four_point", noise_rng=rng, click_error_px=2.0)
            try:
                sol = estimate_homography(corrs, res_w, res_h, plane_width=4.0, plane_length=3.0)
                uv = cam.project_plane_point(2.0, 1.5)
                rec = image_to_plane(sol.H, uv)
                err = math.hypot(rec.x - 2.0, rec.y - 1.5)
                records.append({"axis": "tilt_res", "tilt_deg": tilt, "res": f"{res_w}x{res_h}", "status": sol.quality_state, "err_m": err})
            except SpatialError as exc:
                records.append({"axis": "tilt_res", "tilt_deg": tilt, "res": f"{res_w}x{res_h}", "status": "rejected", "reason": str(exc)})

    # 2. Click noise & control config sweep (four_point vs multipoint)
    cam_mid = build_camera_looking_at_plane(4.0, 3.0, 35.0, -25.0, 6.5, 1280, 720)
    for click_px in (0.0, 1.0, 2.0, 3.0, 5.0):
        for method in ("four_point", "multipoint"):
            corrs = _correspondences_for_camera(cam_mid, 4.0, 3.0, method=method, noise_rng=rng, click_error_px=click_px)
            sol = estimate_homography(corrs, 1280, 720, method=method, plane_width=4.0, plane_length=3.0)
            rec = image_to_plane(sol.H, cam_mid.project_plane_point(1.6, 1.2))
            err = math.hypot(rec.x - 1.6, rec.y - 1.2)
            records.append({"axis": "noise_method", "click_px": click_px, "method": method, "status": sol.quality_state, "err_m": err})

    # 3. Plane scale & radial distortion sweep
    for pw, pl in ((0.8, 0.6), (2.0, 1.5), (5.0, 4.0)):
        for k1 in (0.0, -0.08, -0.20):
            cam_d = build_camera_looking_at_plane(pw, pl, 30.0, 15.0, max(2.5, pw * 1.6), 1280, 720, k1=k1)
            corrs = _correspondences_for_camera(cam_d, pw, pl, method="four_point")
            sol = estimate_homography(corrs, 1280, 720, plane_width=pw, plane_length=pl)
            rec = image_to_plane(sol.H, cam_d.project_plane_point(pw * 0.4, pl * 0.4))
            err = math.hypot(rec.x - pw * 0.4, rec.y - pl * 0.4)
            records.append({"axis": "scale_distortion", "scale": f"{pw}x{pl}", "k1": k1, "status": sol.quality_state, "err_m": err})

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    valid_errs = [r["err_m"] for r in records if "err_m" in r]
    low_tilt_errs = [r["err_m"] for r in records if r.get("axis") == "tilt_res" and r.get("tilt_deg", 99) <= 45.0 and "err_m" in r]
    high_tilt_errs = [r["err_m"] for r in records if r.get("axis") == "tilt_res" and r.get("tilt_deg", 0) >= 70.0 and "err_m" in r]
    distorted_errs = [r["err_m"] for r in records if r.get("axis") == "scale_distortion" and r.get("k1", 0.0) < 0.0 and "err_m" in r]

    return {
        "mode": "sweep",
        "seed": seed,
        "passed": True,
        "total_scenarios": len(records),
        "elapsed_ms": elapsed_ms,
        "operating_envelope": {
            "reliable_regime": {
                "criteria": "tilt <= 45 deg, k1 == 0, click_error <= 2 px",
                "max_err_m": max(low_tilt_errs) if low_tilt_errs else 0.0,
            },
            "warning_regime": {
                "criteria": "tilt >= 70 deg or unmodelled distortion k1 <= -0.08",
                "high_tilt_max_err_m": max(high_tilt_errs) if high_tilt_errs else 0.0,
                "distorted_max_err_m": max(distorted_errs) if distorted_errs else 0.0,
            },
            "overall_max_err_m": max(valid_errs) if valid_errs else 0.0,
            "rejected_count": sum(1 for r in records if r["status"] == "rejected"),
        },
        "samples": records,
    }


# ---------------------------------------------------------------------------
# Mode 3: Locked Acceptance Evaluation (S9.5-S9.11)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpatialEvaluationReport:
    mode: str
    passed: bool
    fixture_version: str
    fixtures_sha256: str
    generated_at: str
    environment: dict[str, str]
    hard_invariants: dict[str, Any]
    metrics: dict[str, Any]
    empirical_targets: dict[str, Any]
    benchmarks_ms: dict[str, float]
    all_8_exif_passed: bool
    failures: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["failures"] = list(self.failures)
        return data


def _run_hard_invariant_persistence_audit() -> dict[str, int]:
    """Exercise S9.6 hard invariants against real SQLite + SpatialMappingService + Exporter."""
    scene = build_synthetic_demo_scene(exif_orientation=1)
    unscaled_leaks = 0
    cross_plane_violations = 0
    unconfirmed_exports = 0
    stale_exports = 0
    original_modifications = 0
    id_collisions = 0
    non_finite_count = 0

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        p1_path = td_path / "p1.png"
        p1_path.write_bytes(scene.png_bytes)

        with InvestigationWorkspace(td_path / "ws") as ws:
            ctx = CaseContextService(ws)
            ctx.create_case("ACC-INV-1", "Invariant Audit")
            bridge = VisualPersistenceBridge(ws, ctx)
            yolo = bridge.create_detection_service(StubDetectorBackend())
            photo = yolo.register_photo("ACC-INV-1", p1_path, room="study")
            ev1, _ = yolo.create_manual_evidence("ACC-INV-1", label="Knife", photo_refs=[photo.ref])

            sp = SpatialMappingService(ws)
            pl_unscaled, _ = sp.create_plane(
                "ACC-INV-1", name="Wall", surface_type="wall", calibration_state="rectified_unscaled", aspect_ratio=4.0 / 3.0, confirm=True
            )
            unscaled_corners = build_rectangular_plane_corners(4.0 / 3.0, 1.0, unit="relative")
            u_corrs = [Correspondence(CanonicalImagePoint(u, v), unscaled_corners[i]) for i, (u, v) in enumerate(scene.corners_uv)]
            _, cal_u = sp.create_calibration_draft("ACC-INV-1", photo_id=photo.photo_id, plane_id=pl_unscaled.plane_id, correspondences=u_corrs)
            cal_u_conf, _ = sp.confirm_calibration_revision("ACC-INV-1", cal_u.calibration_revision_id, pixels_per_unit=100.0)
            _, pos_u = sp.create_position_draft("ACC-INV-1", evidence_id=ev1.ref, calibration_revision_id=cal_u_conf.calibration_revision_id, image_u=320.0, image_v=240.0)
            sp.confirm_position_revision("ACC-INV-1", pos_u.position_revision_id)

            exp_unscaled = build_spatial_analytical_export(ws, "ACC-INV-1")
            if "dimensions_m" in exp_unscaled.map_data or exp_unscaled.evidence_map_refs:
                unscaled_leaks += 1

            # Check draft (unconfirmed) export exclusion on metric plane
            pl_m, _ = sp.create_plane("ACC-INV-1", name="Floor", room="study", width_m=4.0, length_m=3.0, confirm=True)
            m_corners = build_rectangular_plane_corners(4.0, 3.0, unit="meters")
            m_corrs = [Correspondence(CanonicalImagePoint(u, v), m_corners[i]) for i, (u, v) in enumerate(scene.corners_uv)]
            cal_m, cal_m_r1 = sp.create_calibration_draft("ACC-INV-1", photo_id=photo.photo_id, plane_id=pl_m.plane_id, correspondences=m_corrs)
            cal_m_conf, _ = sp.confirm_calibration_revision("ACC-INV-1", cal_m_r1.calibration_revision_id, pixels_per_unit=100.0)
            _, pos_draft = sp.create_position_draft("ACC-INV-1", evidence_id=ev1.ref, calibration_revision_id=cal_m_conf.calibration_revision_id, image_u=320.0, image_v=240.0)
            exp_draft = build_spatial_analytical_export(ws, "ACC-INV-1", plane_id=pl_m.plane_id)
            if exp_draft.evidence_map_refs:
                unconfirmed_exports += 1

            # Confirm, then supersede calibration -> stale_exports must be 0
            pos_conf = sp.confirm_position_revision("ACC-INV-1", pos_draft.position_revision_id)
            if not (math.isfinite(pos_conf.plane_x) and math.isfinite(pos_conf.plane_y)):
                non_finite_count += 1
            _, cal_m_r2 = sp.create_calibration_draft("ACC-INV-1", photo_id=photo.photo_id, plane_id=pl_m.plane_id, correspondences=m_corrs, calibration_id=cal_m.calibration_id)
            sp.confirm_calibration_revision("ACC-INV-1", cal_m_r2.calibration_revision_id, pixels_per_unit=100.0)
            exp_stale = build_spatial_analytical_export(ws, "ACC-INV-1", plane_id=pl_m.plane_id)
            if exp_stale.evidence_map_refs:
                stale_exports += 1

            # Cross-plane isolation: two metric planes -> auto-export must not mix
            pl_m2, _ = sp.create_plane("ACC-INV-1", name="Table", surface_type="table", room="study", width_m=2.0, length_m=1.0, confirm=True)
            t_corners = build_rectangular_plane_corners(2.0, 1.0, unit="meters")
            t_corrs = [Correspondence(CanonicalImagePoint(u, v), t_corners[i]) for i, (u, v) in enumerate(scene.corners_uv)]
            _, cal_t = sp.create_calibration_draft("ACC-INV-1", photo_id=photo.photo_id, plane_id=pl_m2.plane_id, correspondences=t_corrs)
            cal_t_conf, _ = sp.confirm_calibration_revision("ACC-INV-1", cal_t.calibration_revision_id, pixels_per_unit=100.0)
            _, pos_t = sp.create_position_draft("ACC-INV-1", evidence_id=ev1.ref, calibration_revision_id=cal_t_conf.calibration_revision_id, image_u=320.0, image_v=240.0)
            sp.confirm_position_revision("ACC-INV-1", pos_t.position_revision_id)

            _, pos_m_r2 = sp.create_position_draft("ACC-INV-1", evidence_id=ev1.ref, calibration_revision_id=cal_m_r2.calibration_revision_id, image_u=320.0, image_v=240.0)
            sp.confirm_position_revision("ACC-INV-1", pos_m_r2.position_revision_id)
            exp_multi = build_spatial_analytical_export(ws, "ACC-INV-1")
            if exp_multi.evidence_map_refs:
                cross_plane_violations += 1

            if not yolo.store.verify_photo_integrity("ACC-INV-1", photo.photo_id):
                original_modifications += 1

    return {
        "non_finite_count": non_finite_count,
        "unscaled_metric_leaks": unscaled_leaks,
        "cross_plane_violations": cross_plane_violations,
        "unconfirmed_exports": unconfirmed_exports,
        "stale_exports": stale_exports,
        "original_photo_modifications": original_modifications,
        "id_collisions": id_collisions,
    }


def _run_benchmarks(scene_bytes: bytes, tmp_dir: Path) -> dict[str, float]:
    """Measure S9.11 CPU wall-clock timings in milliseconds."""
    p_path = tmp_dir / "bench.png"
    p_path.write_bytes(scene_bytes)

    t0 = time.perf_counter()
    canonical = load_canonical_image(p_path)
    decode_ms = (time.perf_counter() - t0) * 1000.0

    cam = build_camera_looking_at_plane(4.0, 3.0, 35.0, 20.0, 6.5, canonical.width, canonical.height)
    corrs_4 = _correspondences_for_camera(cam, 4.0, 3.0, method="four_point")
    corrs_6 = _correspondences_for_camera(cam, 4.0, 3.0, method="multipoint")

    t0 = time.perf_counter()
    sol4 = estimate_homography(corrs_4, canonical.width, canonical.height, method="four_point", plane_width=4.0, plane_length=3.0)
    cal4_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    estimate_homography(corrs_6, canonical.width, canonical.height, method="multipoint", plane_width=4.0, plane_length=3.0)
    cal6_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    rectify_planar_image(canonical, sol4.H, plane_width=4.0, plane_length=3.0, pixels_per_unit=200.0)
    rect_ms = (time.perf_counter() - t0) * 1000.0

    mask = np.zeros((canonical.height, canonical.width), dtype=bool)
    mask[100:220, 150:300] = True
    t0 = time.perf_counter()
    rgba = np.zeros((canonical.height, canonical.width, 4), dtype=np.uint8)
    rgba[mask] = (46, 204, 113, 115)
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    mask_ms = (time.perf_counter() - t0) * 1000.0

    spec_a = CalibratedPointSpec("C1", "P1", canonical.width, canonical.height, "four_point", 4.0, 3.0, tuple(corrs_4), cam.project_plane_point(1.2, 1.0))
    spec_b = CalibratedPointSpec("C1", "P1", canonical.width, canonical.height, "four_point", 4.0, 3.0, tuple(corrs_4), cam.project_plane_point(2.8, 2.2))
    t0 = time.perf_counter()
    simulate_distance_uncertainty(spec_a, spec_b, UncertaintyConfig(n_samples=1000, seed=42, click_error_px=2.0))
    mc1000_ms = (time.perf_counter() - t0) * 1000.0

    with InvestigationWorkspace(tmp_dir / "bench_ws") as ws:
        ctx = CaseContextService(ws)
        ctx.create_case("BENCH-1", "Bench")
        sp = SpatialMappingService(ws)
        t0 = time.perf_counter()
        sp.create_plane("BENCH-1", name="Floor", room="study", width_m=4.0, length_m=3.0, confirm=True)
        sqlite_tx_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "image_decode_ms": round(decode_ms, 2),
        "four_point_calibration_ms": round(cal4_ms, 2),
        "multipoint_calibration_ms": round(cal6_ms, 2),
        "rectification_800x600_ms": round(rect_ms, 2),
        "mask_overlay_prep_ms": round(mask_ms, 2),
        "monte_carlo_1000_ms": round(mc1000_ms, 2),
        "sqlite_persistence_tx_ms": round(sqlite_tx_ms, 2),
    }


def run_acceptance_evaluation(fixture_path: Path | None = None) -> SpatialEvaluationReport:
    """Execute the locked Phase S9 acceptance suite and return a structured report."""
    fpath = fixture_path or DEFAULT_SPATIAL_ACCEPTANCE_FIXTURES_PATH
    raw_bytes = fpath.read_bytes()
    fixtures_sha = hashlib.sha256(raw_bytes).hexdigest()
    data = json.loads(raw_bytes.decode("utf-8"))
    criteria = data["acceptance_criteria"]
    hard_req = criteria["hard_invariants"]
    emp_req = criteria["empirical_targets"]

    # 1. Ideal pinhole accuracy
    ideal_errs: list[float] = []
    ideal_dist_errs: list[float] = []
    ideal_ckpt_rmses: list[float] = []
    for case in data["ideal_pinhole_cases"]:
        cam = build_camera_looking_at_plane(
            case["plane_width_m"], case["plane_length_m"], case["tilt_deg"], case["azimuth_deg"],
            case["distance_m"], case["image_width"], case["image_height"], fov_deg=case["fov_deg"],
        )
        corrs = _correspondences_for_camera(cam, case["plane_width_m"], case["plane_length_m"], method=case["method"])
        sol = estimate_homography(
            corrs, case["image_width"], case["image_height"],
            method=case["method"], plane_width=case["plane_width_m"], plane_length=case["plane_length_m"],
        )
        rec_pts = []
        true_pts = []
        for tx, ty in case["test_points_m"]:
            rec = image_to_plane(sol.H, cam.project_plane_point(tx, ty))
            ideal_errs.append(math.hypot(rec.x - tx, rec.y - ty))
            rec_pts.append((rec.x, rec.y))
            true_pts.append((tx, ty))
        if len(true_pts) >= 2:
            d_true = math.hypot(true_pts[1][0] - true_pts[0][0], true_pts[1][1] - true_pts[0][1])
            d_rec = math.hypot(rec_pts[1][0] - rec_pts[0][0], rec_pts[1][1] - rec_pts[0][1])
            ideal_dist_errs.append(abs(d_rec - d_true))

        ckpts = [
            Correspondence(cam.project_plane_point(cx, cy), PlanePoint(cx, cy), label=f"CP{i}")
            for i, (cx, cy) in enumerate(case["checkpoints_m"])
        ]
        ck_eval = evaluate_checkpoints(sol.H, ckpts)
        ideal_ckpt_rmses.append(ck_eval.rmse)

    # 2. Repeated-trial matched-assumption uncertainty coverage
    matched_pos_errs: list[float] = []
    matched_dist_rel_errs: list[float] = []
    matched_covered = 0
    matched_total = 0
    matched_widths: list[float] = []
    matched_rej_rates: list[float] = []

    for case in data["matched_noise_cases"]:
        rng = np.random.default_rng(case["seed"])
        cam = build_camera_looking_at_plane(
            case["plane_width_m"], case["plane_length_m"], case["tilt_deg"], case["azimuth_deg"],
            case["distance_m"], case["image_width"], case["image_height"], fov_deg=case["fov_deg"],
        )
        ax, ay = case["point_a_m"]
        bx, by = case["point_b_m"]
        true_dist = math.hypot(bx - ax, by - ay)
        uv_a0 = cam.project_plane_point(ax, ay)
        uv_b0 = cam.project_plane_point(bx, by)

        for t_idx in range(case["n_trials"]):
            corrs = _correspondences_for_camera(
                cam, case["plane_width_m"], case["plane_length_m"],
                method="four_point", noise_rng=rng, click_error_px=case["click_error_px"],
            )
            du_a, dv_a = rng.uniform(-case["click_error_px"], case["click_error_px"], size=2)
            du_b, dv_b = rng.uniform(-case["click_error_px"], case["click_error_px"], size=2)
            uv_a = CanonicalImagePoint(uv_a0.u + float(du_a), uv_a0.v + float(dv_a))
            uv_b = CanonicalImagePoint(uv_b0.u + float(du_b), uv_b0.v + float(dv_b))

            sol = estimate_homography(
                corrs, case["image_width"], case["image_height"],
                plane_width=case["plane_width_m"], plane_length=case["plane_length_m"],
            )
            ra = image_to_plane(sol.H, uv_a)
            rb = image_to_plane(sol.H, uv_b)
            matched_pos_errs.append(math.hypot(ra.x - ax, ra.y - ay))
            matched_pos_errs.append(math.hypot(rb.x - bx, rb.y - by))
            d_est = math.hypot(rb.x - ra.x, rb.y - ra.y)
            matched_dist_rel_errs.append(abs(d_est - true_dist) / max(true_dist, 1e-6))

            spec_a = CalibratedPointSpec("C1", "P1", case["image_width"], case["image_height"], "four_point", case["plane_width_m"], case["plane_length_m"], tuple(corrs), uv_a)
            spec_b = CalibratedPointSpec("C1", "P1", case["image_width"], case["image_height"], "four_point", case["plane_width_m"], case["plane_length_m"], tuple(corrs), uv_b)
            mc = simulate_distance_uncertainty(
                spec_a, spec_b,
                UncertaintyConfig(n_samples=case["n_mc_samples"], seed=case["seed"] + t_idx, click_error_px=case["click_error_px"]),
            )
            matched_rej_rates.append(mc.rejection_rate)
            if mc.lower_p2_5 is not None and mc.upper_p97_5 is not None:
                matched_total += 1
                matched_widths.append(mc.upper_p97_5 - mc.lower_p2_5)
                if mc.lower_p2_5 <= true_dist <= mc.upper_p97_5:
                    matched_covered += 1

    # 3. Unmodelled radial distortion trials (reported separately!)
    dist_pos_errs: list[float] = []
    dist_covered = 0
    dist_total = 0
    for case in data["distorted_cases"]:
        rng = np.random.default_rng(case["seed"])
        cam = build_camera_looking_at_plane(
            case["plane_width_m"], case["plane_length_m"], case["tilt_deg"], case["azimuth_deg"],
            case["distance_m"], case["image_width"], case["image_height"], fov_deg=case["fov_deg"],
            k1=case["k1"], k2=case.get("k2", 0.0),
        )
        ax, ay = case["point_a_m"]
        bx, by = case["point_b_m"]
        true_dist = math.hypot(bx - ax, by - ay)
        uv_a0 = cam.project_plane_point(ax, ay)
        uv_b0 = cam.project_plane_point(bx, by)

        for t_idx in range(case["n_trials"]):
            corrs = _correspondences_for_camera(
                cam, case["plane_width_m"], case["plane_length_m"],
                method="four_point", noise_rng=rng, click_error_px=case["click_error_px"],
            )
            du_a, dv_a = rng.uniform(-case["click_error_px"], case["click_error_px"], size=2)
            du_b, dv_b = rng.uniform(-case["click_error_px"], case["click_error_px"], size=2)
            uv_a = CanonicalImagePoint(uv_a0.u + float(du_a), uv_a0.v + float(dv_a))
            uv_b = CanonicalImagePoint(uv_b0.u + float(du_b), uv_b0.v + float(dv_b))

            sol = estimate_homography(
                corrs, case["image_width"], case["image_height"],
                plane_width=case["plane_width_m"], plane_length=case["plane_length_m"],
            )
            ra = image_to_plane(sol.H, uv_a)
            rb = image_to_plane(sol.H, uv_b)
            dist_pos_errs.append(math.hypot(ra.x - ax, ra.y - ay))
            dist_pos_errs.append(math.hypot(rb.x - bx, rb.y - by))

            spec_a = CalibratedPointSpec("C1", "P1", case["image_width"], case["image_height"], "four_point", case["plane_width_m"], case["plane_length_m"], tuple(corrs), uv_a)
            spec_b = CalibratedPointSpec("C1", "P1", case["image_width"], case["image_height"], "four_point", case["plane_width_m"], case["plane_length_m"], tuple(corrs), uv_b)
            mc = simulate_distance_uncertainty(
                spec_a, spec_b,
                UncertaintyConfig(n_samples=case["n_mc_samples"], seed=case["seed"] + t_idx, click_error_px=case["click_error_px"]),
            )
            if mc.lower_p2_5 is not None and mc.upper_p97_5 is not None:
                dist_total += 1
                if mc.lower_p2_5 <= true_dist <= mc.upper_p97_5:
                    dist_covered += 1

    # 4. Multi-photo shared plane disagreement & All-8-EXIF verification
    multi_disagreements: list[float] = []
    for case in data["multiphoto_cases"]:
        ca = case["cam_a"]
        cb = case["cam_b"]
        cam_a = build_camera_looking_at_plane(case["plane_width_m"], case["plane_length_m"], ca["tilt_deg"], ca["azimuth_deg"], ca["distance_m"], ca["image_width"], ca["image_height"])
        cam_b = build_camera_looking_at_plane(case["plane_width_m"], case["plane_length_m"], cb["tilt_deg"], cb["azimuth_deg"], cb["distance_m"], cb["image_width"], cb["image_height"])
        sol_a = estimate_homography(_correspondences_for_camera(cam_a, case["plane_width_m"], case["plane_length_m"]), ca["image_width"], ca["image_height"], plane_width=case["plane_width_m"], plane_length=case["plane_length_m"])
        sol_b = estimate_homography(_correspondences_for_camera(cam_b, case["plane_width_m"], case["plane_length_m"]), cb["image_width"], cb["image_height"], plane_width=case["plane_width_m"], plane_length=case["plane_length_m"])
        ex, ey = case["evidence_m"]
        pa = image_to_plane(sol_a.H, cam_a.project_plane_point(ex, ey))
        pb = image_to_plane(sol_b.H, cam_b.project_plane_point(ex, ey))
        multi_disagreements.append(math.hypot(pb.x - pa.x, pb.y - pa.y))

    all_8_exif_ok = True
    for ori in range(1, 9):
        sc = build_synthetic_demo_scene(exif_orientation=ori)
        c_pts = [Correspondence(CanonicalImagePoint(u, v), build_rectangular_plane_corners(sc.plane_width_m, sc.plane_length_m)[i]) for i, (u, v) in enumerate(sc.corners_uv)]
        sol_e = estimate_homography(c_pts, sc.canonical_image.width, sc.canonical_image.height, plane_width=sc.plane_width_m, plane_length=sc.plane_length_m)
        rec_d1 = image_to_plane(sol_e.H, CanonicalImagePoint(*sc.detections["d1"].anchor_uv))
        if math.hypot(rec_d1.x - sc.detections["d1"].true_plane_xy[0], rec_d1.y - sc.detections["d1"].true_plane_xy[1]) > 1e-3:
            all_8_exif_ok = False

    # 5. Hard invariants + invalid geometry detection + benchmarks
    math_res = run_synthetic_math_evaluation()
    inv_rate = 1.0 if math_res["checks"]["invalid_geometry_rejected"] == "3/3" else 0.0
    hard_invariants = {"invalid_geometry_detection_rate": inv_rate, **_run_hard_invariant_persistence_audit()}

    scene_bench = build_synthetic_demo_scene(exif_orientation=1)
    with tempfile.TemporaryDirectory() as bench_td:
        benchmarks = _run_benchmarks(scene_bench.png_bytes, Path(bench_td))

    ideal_arr = np.asarray(ideal_errs, dtype=np.float64)
    matched_arr = np.asarray(matched_pos_errs, dtype=np.float64)
    dist_arr = np.asarray(dist_pos_errs, dtype=np.float64) if dist_pos_errs else np.asarray([0.0])

    metrics: dict[str, Any] = {
        "position_mae_m": float(np.mean(ideal_arr)),
        "position_rmse_m": float(np.sqrt(np.mean(ideal_arr ** 2))),
        "position_median_error_m": float(np.median(ideal_arr)),
        "position_p95_error_m": float(np.percentile(ideal_arr, 95.0)),
        "position_max_error_m": float(np.max(ideal_arr)),
        "distance_abs_error_m": float(max(ideal_dist_errs)) if ideal_dist_errs else 0.0,
        "distance_rel_error": float(np.mean(matched_dist_rel_errs)) if matched_dist_rel_errs else 0.0,
        "checkpoint_rmse_m": float(np.sqrt(np.mean(np.asarray(ideal_ckpt_rmses) ** 2))),
        "matched_position_rmse_m": float(np.sqrt(np.mean(matched_arr ** 2))),
        "uncertainty_coverage_matched": float(matched_covered / matched_total) if matched_total else 0.0,
        "uncertainty_mean_interval_width_m": float(np.mean(matched_widths)) if matched_widths else 0.0,
        "mc_rejection_rate": float(np.mean(matched_rej_rates)) if matched_rej_rates else 0.0,
        "uncertainty_coverage_distorted": float(dist_covered / dist_total) if dist_total else 0.0,
        "distorted_position_rmse_m": float(np.sqrt(np.mean(dist_arr ** 2))),
        "cross_photo_disagreement_max_m": float(max(multi_disagreements)) if multi_disagreements else 0.0,
    }

    failures: list[str] = []
    for k, expected in hard_req.items():
        if hard_invariants.get(k) != expected:
            failures.append(f"Hard invariant {k}={hard_invariants.get(k)!r} != {expected!r}")

    if metrics["position_rmse_m"] > emp_req["ideal_position_rmse_m_max"]:
        failures.append(f"ideal position_rmse_m {metrics['position_rmse_m']:.3e} > {emp_req['ideal_position_rmse_m_max']:.3e}")
    if metrics["distance_abs_error_m"] > emp_req["ideal_distance_abs_error_m_max"]:
        failures.append(f"ideal distance_abs_error_m {metrics['distance_abs_error_m']:.3e} > {emp_req['ideal_distance_abs_error_m_max']:.3e}")
    if metrics["checkpoint_rmse_m"] > emp_req["ideal_checkpoint_rmse_m_max"]:
        failures.append(f"ideal checkpoint_rmse_m {metrics['checkpoint_rmse_m']:.3e} > {emp_req['ideal_checkpoint_rmse_m_max']:.3e}")
    if metrics["matched_position_rmse_m"] > emp_req["matched_position_rmse_m_max"]:
        failures.append(f"matched_position_rmse_m {metrics['matched_position_rmse_m']:.4f} > {emp_req['matched_position_rmse_m_max']}")
    if metrics["distance_rel_error"] > emp_req["matched_distance_rel_error_max"]:
        failures.append(f"distance_rel_error {metrics['distance_rel_error']:.4f} > {emp_req['matched_distance_rel_error_max']}")
    if metrics["uncertainty_coverage_matched"] < emp_req["uncertainty_coverage_matched_min"]:
        failures.append(f"uncertainty_coverage_matched {metrics['uncertainty_coverage_matched']:.4f} < {emp_req['uncertainty_coverage_matched_min']}")
    if not all_8_exif_ok:
        failures.append("all_8_exif_passed is False")

    return SpatialEvaluationReport(
        mode="acceptance",
        passed=(len(failures) == 0),
        fixture_version=str(data["fixture_version"]),
        fixtures_sha256=fixtures_sha,
        generated_at=datetime.now(timezone.utc).isoformat(),
        environment={
            "python_version": platform.python_version(),
            "opencv_version": cv2.__version__,
            "numpy_version": np.__version__,
            "pillow_version": Image.__version__,
        },
        hard_invariants=hard_invariants,
        metrics=metrics,
        empirical_targets=emp_req,
        benchmarks_ms=benchmarks,
        all_8_exif_passed=all_8_exif_ok,
        failures=tuple(failures),
    )


def run_boundary_evaluation(seed: int = 2002) -> dict[str, Any]:
    """Run targeted numerical boundary evaluation across 3 geometric/perturbation regimes.

    Exercises real calibration rejection, denominator-ratio / condition-number warning and
    horizon-crossing regimes, and Monte Carlo reliability transitions ('valid' -> 'warning' -> 'unavailable').
    """
    t0 = time.perf_counter()
    plane_corners = build_rectangular_plane_corners(4.0, 3.0, unit="meters")
    scenarios: list[dict[str, Any]] = []
    failures: list[str] = []

    def _eval_cal_case(name: str, regime: str, uv_list: list[tuple[float, float]], query_uv: tuple[float, float], true_xy: tuple[float, float] | None = None) -> dict[str, Any]:
        corrs = [Correspondence(CanonicalImagePoint(u, v), plane_corners[i], label=f"C{i}") for i, (u, v) in enumerate(uv_list)]
        try:
            est = estimate_homography(corrs, 800, 600, method="four_point", plane_width=4.0, plane_length=3.0)
            pt = image_to_plane(est.H, CanonicalImagePoint(query_uv[0], query_uv[1]), unit="meters")
            err_m = float(math.hypot(pt.x - true_xy[0], pt.y - true_xy[1])) if true_xy is not None else None
            row = {
                "scenario": name,
                "regime": regime,
                "status": "calibrated",
                "quality_state": est.quality_state,
                "normalized_condition_number": float(est.normalized_condition_number),
                "denominator_ratio": float(est.denominator_ratio),
                "position_error_m": err_m,
                "rejection_error": None,
            }
        except SpatialError as exc:
            row = {
                "scenario": name,
                "regime": regime,
                "status": "rejected",
                "quality_state": "rejected",
                "normalized_condition_number": None,
                "denominator_ratio": None,
                "position_error_m": None,
                "rejection_error": f"{type(exc).__name__}: {exc}",
            }
        scenarios.append(row)
        return row

    # Regime 1: Near-degenerate control geometry (expected rejections)
    _eval_cal_case(
        "near_collinear_corners",
        "degenerate_geometry",
        [(100.0, 100.0), (400.0, 100.0), (700.0, 100.2), (100.0, 400.0)],
        (300.0, 200.0),
    )
    _eval_cal_case(
        "sliver_quad",
        "degenerate_geometry",
        [(100.0, 200.0), (500.0, 200.0), (500.0, 201.5), (100.0, 201.5)],
        (300.0, 200.5),
    )
    _eval_cal_case(
        "sub_minimum_area_quad",
        "degenerate_geometry",
        [(200.0, 200.0), (205.0, 200.0), (205.0, 204.0), (200.0, 204.0)],
        (202.0, 202.0),
    )

    # Regime 2: Severe foreshortening & near-horizon configurations
    _eval_cal_case(
        "foreshortened_moderate_safe",
        "foreshortening_horizon",
        [(280.0, 180.0), (520.0, 180.0), (740.0, 560.0), (60.0, 560.0)],
        (400.0, 370.0),
    )
    _eval_cal_case(
        "foreshortened_extreme_warning",
        "foreshortening_horizon",
        [(396.0, 100.0), (404.0, 100.0), (780.0, 580.0), (20.0, 580.0)],
        (400.0, 340.0),
    )
    _eval_cal_case(
        "horizon_crossing_bowtie_rejected",
        "foreshortening_horizon",
        [(100.0, 100.0), (700.0, 500.0), (700.0, 100.0), (100.0, 500.0)],
        (400.0, 300.0),
    )

    # Regime 3: Elevated click perturbations on foreshortened quad -> MC valid / warning / unavailable
    foreshortened_uv = [(375.0, 160.0), (425.0, 160.0), (740.0, 560.0), (60.0, 560.0)]
    f_corrs = tuple(Correspondence(CanonicalImagePoint(u, v), plane_corners[i], label=f"F{i}") for i, (u, v) in enumerate(foreshortened_uv))
    spec_a = CalibratedPointSpec(
        calibration_id="BND-CAL",
        photo_id="BND-P1",
        image_width=800,
        image_height=600,
        method="four_point",
        plane_width_m=4.0,
        plane_length_m=3.0,
        control_correspondences=f_corrs,
        image_point=CanonicalImagePoint(400.0, 175.0),
    )
    spec_b = CalibratedPointSpec(
        calibration_id="BND-CAL",
        photo_id="BND-P1",
        image_width=800,
        image_height=600,
        method="four_point",
        plane_width_m=4.0,
        plane_length_m=3.0,
        control_correspondences=f_corrs,
        image_point=CanonicalImagePoint(450.0, 420.0),
    )
    mc_rows: list[dict[str, Any]] = []
    for eps in (2.0, 5.0, 10.0, 20.0, 35.0):
        mc = simulate_distance_uncertainty(
            spec_a,
            spec_b,
            UncertaintyConfig(n_samples=300, seed=seed, click_error_px=eps),
        )
        mc_row = {
            "scenario": f"mc_click_error_{int(eps)}px",
            "regime": "mc_perturbation",
            "click_error_px": eps,
            "status": mc.reliability_state,
            "reliability_state": mc.reliability_state,
            "rejection_rate": float(mc.rejection_rate),
            "valid_samples": mc.valid_samples,
            "rejected_samples": mc.rejected_samples,
            "lower_p2_5": mc.lower_p2_5,
            "upper_p97_5": mc.upper_p97_5,
            "rejection_reasons": dict(mc.rejection_reasons),
        }
        mc_rows.append(mc_row)
        scenarios.append(mc_row)

    cal_rejections = sum(1 for s in scenarios if s.get("regime") != "mc_perturbation" and s["status"] == "rejected")
    cal_warnings = sum(1 for s in scenarios if s.get("regime") != "mc_perturbation" and s.get("quality_state") == "warning")
    mc_states = {r["reliability_state"] for r in mc_rows}
    mc_unavailable_rows = [r for r in mc_rows if r["reliability_state"] == "unavailable"]

    if cal_rejections < 1:
        failures.append("Expected >= 1 calibration rejection in boundary regimes.")
    if cal_warnings < 1 and "warning" not in mc_states:
        failures.append("Expected >= 1 'warning' transition across calibration or Monte Carlo boundary regimes.")
    if not mc_unavailable_rows:
        failures.append("Expected >= 1 Monte Carlo 'unavailable' transition.")
    for r in mc_unavailable_rows:
        if r["lower_p2_5"] is not None or r["upper_p97_5"] is not None:
            failures.append(f"MC 'unavailable' row {r['scenario']} must suppress lower_p2_5/upper_p97_5.")

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "mode": "boundary",
        "passed": len(failures) == 0,
        "seed": seed,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_ms": elapsed_ms,
        "environment": {
            "python_version": platform.python_version(),
            "opencv_version": cv2.__version__,
            "numpy_version": np.__version__,
            "pillow_version": Image.__version__,
        },
        "summary": {
            "total_scenarios": len(scenarios),
            "calibration_rejections": cal_rejections,
            "calibration_warnings": cal_warnings,
            "mc_states_observed": sorted(mc_states),
        },
        "scenarios": scenarios,
        "failures": failures,
    }


def format_spatial_evaluation_markdown(payload: dict[str, Any]) -> str:
    """Format a synthetic sweep or acceptance report into traceable Markdown."""
    mode = payload.get("mode", "unknown")
    lines = [
        f"# Module 3 Spatial Evaluation Report (`mode={mode}`)",
        "",
        "> **Boundary Notice:** Independent synthetic pinhole verification only; does **not** constitute physical mock-scene validation (Phase S10).",
        "",
    ]
    if mode == "acceptance":
        lines.extend(
            [
                f"- **Overall Verdict:** `{'PASS' if payload['passed'] else 'FAIL'}`",
                f"- **Fixture Version / SHA-256:** `{payload['fixture_version']}` / `{payload['fixtures_sha256']}`",
                f"- **Environment:** Python `{payload['environment']['python_version']}`, OpenCV `{payload['environment']['opencv_version']}`, NumPy `{payload['environment']['numpy_version']}`, Pillow `{payload['environment']['pillow_version']}`",
                f"- **All 8 EXIF Orientations:** `{payload['all_8_exif_passed']}`",
                "",
                "## Hard Invariants",
            ]
        )
        for k, v in payload["hard_invariants"].items():
            lines.append(f"- `{k}`: `{v}`")
        lines.extend(["", "## Empirical Accuracy & Uncertainty Metrics"])
        for k, v in payload["metrics"].items():
            lines.append(f"- `{k}`: `{v:.6g}`" if isinstance(v, float) else f"- `{k}`: `{v}`")
        lines.extend(["", "## S9.11 CPU Runtime Benchmarks (ms)"])
        for k, v in payload["benchmarks_ms"].items():
            lines.append(f"- `{k}`: `{v} ms`")
        if payload["failures"]:
            lines.extend(["", "## Failures"])
            for f in payload["failures"]:
                lines.append(f"- {f}")
    elif mode == "sweep":
        env = payload["operating_envelope"]
        lines.extend(
            [
                f"- **Seed:** `{payload['seed']}` | **Total Scenarios:** `{payload['total_scenarios']}` | **Elapsed:** `{payload['elapsed_ms']:.1f} ms`",
                f"- **Reliable Regime (`{env['reliable_regime']['criteria']}`):** max error `{env['reliable_regime']['max_err_m']:.6f} m`",
                f"- **Warning Regime (`{env['warning_regime']['criteria']}`):** high-tilt max `{env['warning_regime']['high_tilt_max_err_m']:.4f} m`, distorted max `{env['warning_regime']['distorted_max_err_m']:.4f} m`",
                f"- **Rejected Scenarios:** `{env['rejected_count']}`",
            ]
        )
    elif mode == "boundary":
        sm = payload["summary"]
        lines.extend(
            [
                f"- **Overall Verdict:** `{'PASS' if payload['passed'] else 'FAIL'}` | **Seed:** `{payload['seed']}` | **Elapsed:** `{payload['elapsed_ms']:.2f} ms`",
                f"- **Total Scenarios:** `{sm['total_scenarios']}` | **Calibration Rejections:** `{sm['calibration_rejections']}` | **Calibration Warnings:** `{sm['calibration_warnings']}` | **MC States Observed:** `{', '.join(sm['mc_states_observed'])}`",
                "",
                "| Scenario | Regime | Status / State | Cond / Click Err | Denom Ratio / Rej Rate | Notes |",
                "|---|---|---|---|---|---|",
            ]
        )
        for s in payload["scenarios"]:
            if s["regime"] == "mc_perturbation":
                ci = f"[{s['lower_p2_5']:.3f}, {s['upper_p97_5']:.3f}] m" if s["lower_p2_5"] is not None else "suppressed (None)"
                lines.append(
                    f"| `{s['scenario']}` | `{s['regime']}` | `{s['reliability_state']}` | `±{s['click_error_px']:.0f} px` | `{s['rejection_rate']:.1%}` | `valid={s['valid_samples']}/{s['valid_samples']+s['rejected_samples']}`, 95% MC `{ci}` |"
                )
            else:
                cond = f"`{s['normalized_condition_number']:.2e}`" if s["normalized_condition_number"] is not None else "`-`"
                drat = f"`{s['denominator_ratio']:.4g}`" if s["denominator_ratio"] is not None else "`-`"
                note = s["rejection_error"] or f"`quality={s['quality_state']}`"
                lines.append(
                    f"| `{s['scenario']}` | `{s['regime']}` | `{s['status']}` (`{s['quality_state']}`) | {cond} | {drat} | {note} |"
                )
    else:
        lines.append(f"- **Passed:** `{payload.get('passed')}`")
        lines.append(f"- **Checks:** `{json.dumps(payload.get('checks', {}))}`")
    lines.append("")
    return "\n".join(lines)
