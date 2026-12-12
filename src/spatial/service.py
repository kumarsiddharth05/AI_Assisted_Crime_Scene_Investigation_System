"""Service layer orchestrating Module 3 spatial planes, calibrations, positions, and assets."""

from __future__ import annotations

import json
import math
from typing import Any, Sequence

import numpy as np

from src.persistence.assets import compute_sha256_bytes, compute_sha256_file
from src.persistence.workspace import InvestigationWorkspace
from src.spatial.config import CALIBRATION_STATES, DEFAULT_RENDER_PX_PER_UNIT
from src.spatial.coordinates import (
    CanonicalImage,
    CanonicalImagePoint,
    Correspondence,
    PlanePoint,
    load_canonical_image,
)
from src.spatial.measurements import (
    MEASUREMENT_TYPES,
    UNMODELLED_ERROR_LIMITATIONS,
    LandmarkMeasurement,
    MetricPositionInput,
    PairwiseMeasurement,
    compute_landmark_distance,
    compute_pairwise_measurement,
)
from src.spatial.multiphoto import (
    CROSS_PHOTO_NON_ADJUDICATION_NOTICE,
    CROSS_PHOTO_POSSIBLE_EXPLANATIONS,
    EXPORT_RESOLUTION_STATUSES,
    AnalyticalSelectionResolution,
    ComparabilityResult,
    CrossPhotoDiscrepancy,
    compute_cross_photo_discrepancy,
    evaluate_position_comparability,
    resolve_analytical_selection,
)
from src.spatial.uncertainty import (
    CalibratedPointSpec,
    DistanceUncertaintyResult,
    PositionUncertaintyResult,
    UncertaintyConfig,
    simulate_distance_uncertainty,
    simulate_landmark_distance_uncertainty,
    simulate_position_uncertainty,
)
from src.spatial.exceptions import (
    CalibrationValidationError,
    RevisionConflictError,
    SpatialIntegrityError,
    SpatialPersistenceError,
)
from src.spatial.geometry import (
    estimate_homography,
    evaluate_checkpoints,
    image_to_plane,
    is_point_in_supported_region,
)
from src.spatial.models import (
    DependencyStatus,
    SpatialAssetRecord,
    SpatialCalibrationRecord,
    SpatialCalibrationRevision,
    SpatialExportSelection,
    SpatialIntegrityDiagnostics,
    SpatialMeasurementRecord,
    SpatialPlaneRecord,
    SpatialPlaneRevision,
    SpatialPositionRecord,
    SpatialPositionRevision,
)
from src.spatial.positioning import (
    PhotoVisualContext,
    PositionSuggestion,
    SuggestedEvidencePosition,
    suggest_contact_point,
    suggest_mask_centroid,
)
from src.spatial.rectification import rectify_planar_image
from src.spatial.repository import SpatialRepository, utc_now_iso


class SpatialMappingService:
    """High-level spatial mapping service with append-only revisions and atomic rollback."""

    def __init__(self, workspace: InvestigationWorkspace) -> None:
        self.workspace = workspace
        self.repo = SpatialRepository(workspace)

    # ------------------------------------------------------------------
    # Planes & Revisions
    # ------------------------------------------------------------------

    def create_plane(
        self,
        case_id: str,
        *,
        name: str,
        surface_type: str = "floor",
        room: str | None = None,
        description: str | None = None,
        calibration_state: str = "metric_calibrated",
        width_m: float | None = None,
        length_m: float | None = None,
        aspect_ratio: float | None = None,
        origin_description: str | None = None,
        axes_description: str | None = None,
        assumptions: dict[str, Any] | None = None,
        actor: str = "investigator",
        confirm: bool = False,
    ) -> tuple[SpatialPlaneRecord, SpatialPlaneRevision]:
        self.repo.require_case(case_id)
        if calibration_state not in CALIBRATION_STATES:
            raise SpatialPersistenceError(f"Invalid calibration_state: {calibration_state!r}")
        unit = "meters" if calibration_state == "metric_calibrated" else "relative"
        now = utc_now_iso()
        status = "confirmed" if confirm else "draft"

        with self.workspace.db.transaction(immediate=True) as conn:
            plane_id = self.workspace.db.allocate_ref(conn, case_id, "spatial_plane", "PL")
            rev_id = f"{plane_id}.R1"
            conn.execute(
                """
                INSERT INTO spatial_planes (
                    case_id, plane_id, name, surface_type, room, description,
                    current_revision_id, created_by, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (case_id, plane_id, name, surface_type, room, description, rev_id if confirm else None, actor, now, now),
            )
            conn.execute(
                """
                INSERT INTO spatial_plane_revisions (
                    case_id, plane_revision_id, plane_id, revision_number, calibration_state,
                    width_m, length_m, aspect_ratio, unit, origin_description, axes_description,
                    assumptions_json, status, created_by, created_at
                ) VALUES (?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    case_id,
                    rev_id,
                    plane_id,
                    calibration_state,
                    width_m,
                    length_m,
                    aspect_ratio,
                    unit,
                    origin_description,
                    axes_description,
                    json.dumps(assumptions or {}, ensure_ascii=False),
                    status,
                    actor,
                    now,
                ),
            )

        plane = self.repo.get_plane(case_id, plane_id)
        rev = self.repo.list_plane_revisions(case_id, plane_id)[-1]
        return plane, rev

    def create_plane_revision(
        self,
        case_id: str,
        plane_id: str,
        *,
        calibration_state: str,
        width_m: float | None = None,
        length_m: float | None = None,
        aspect_ratio: float | None = None,
        origin_description: str | None = None,
        axes_description: str | None = None,
        assumptions: dict[str, Any] | None = None,
        actor: str = "investigator",
        confirm: bool = False,
    ) -> SpatialPlaneRevision:
        self.repo.require_case(case_id)
        if calibration_state not in CALIBRATION_STATES:
            raise SpatialPersistenceError(f"Invalid calibration_state: {calibration_state!r}")
        unit = "meters" if calibration_state == "metric_calibrated" else "relative"
        now = utc_now_iso()
        status = "confirmed" if confirm else "draft"

        with self.workspace.db.transaction(immediate=True) as conn:
            plane_row = conn.execute(
                "SELECT * FROM spatial_planes WHERE case_id = ? AND plane_id = ?", (case_id, plane_id)
            ).fetchone()
            if plane_row is None:
                raise SpatialPersistenceError(f"Plane '{plane_id}' not found in case '{case_id}'.")
            max_row = conn.execute(
                "SELECT COALESCE(MAX(revision_number), 0) AS mx FROM spatial_plane_revisions WHERE case_id = ? AND plane_id = ?",
                (case_id, plane_id),
            ).fetchone()
            next_num = int(max_row["mx"]) + 1
            rev_id = f"{plane_id}.R{next_num}"
            if confirm and plane_row["current_revision_id"]:
                conn.execute(
                    "UPDATE spatial_plane_revisions SET status = 'superseded' WHERE case_id = ? AND plane_revision_id = ?",
                    (case_id, plane_row["current_revision_id"]),
                )
            conn.execute(
                """
                INSERT INTO spatial_plane_revisions (
                    case_id, plane_revision_id, plane_id, revision_number, calibration_state,
                    width_m, length_m, aspect_ratio, unit, origin_description, axes_description,
                    assumptions_json, status, created_by, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    case_id,
                    rev_id,
                    plane_id,
                    next_num,
                    calibration_state,
                    width_m,
                    length_m,
                    aspect_ratio,
                    unit,
                    origin_description,
                    axes_description,
                    json.dumps(assumptions or {}, ensure_ascii=False),
                    status,
                    actor,
                    now,
                ),
            )
            if confirm:
                conn.execute(
                    "UPDATE spatial_planes SET current_revision_id = ?, updated_at = ? WHERE case_id = ? AND plane_id = ?",
                    (rev_id, now, case_id, plane_id),
                )

        return [r for r in self.repo.list_plane_revisions(case_id, plane_id) if r.plane_revision_id == rev_id][0]

    def confirm_plane_revision(self, case_id: str, plane_revision_id: str) -> SpatialPlaneRevision:
        self.repo.require_case(case_id)
        now = utc_now_iso()
        with self.workspace.db.transaction(immediate=True) as conn:
            rev_row = conn.execute(
                "SELECT * FROM spatial_plane_revisions WHERE case_id = ? AND plane_revision_id = ?",
                (case_id, plane_revision_id),
            ).fetchone()
            if rev_row is None:
                raise SpatialPersistenceError(f"Plane revision '{plane_revision_id}' not found.")
            if rev_row["status"] != "draft":
                raise RevisionConflictError(
                    f"Plane revision '{plane_revision_id}' is '{rev_row['status']}', not 'draft'."
                )
            plane_id = str(rev_row["plane_id"])
            conn.execute(
                """
                UPDATE spatial_plane_revisions
                SET status = 'superseded'
                WHERE case_id = ? AND plane_id = ? AND status = 'confirmed' AND plane_revision_id != ?
                """,
                (case_id, plane_id, plane_revision_id),
            )
            cur = conn.execute(
                """
                UPDATE spatial_plane_revisions
                SET status = 'confirmed'
                WHERE case_id = ? AND plane_revision_id = ? AND status = 'draft'
                """,
                (case_id, plane_revision_id),
            )
            if cur.rowcount != 1:
                raise RevisionConflictError(
                    f"Plane revision '{plane_revision_id}' could not be confirmed atomically."
                )
            conn.execute(
                "UPDATE spatial_planes SET current_revision_id = ?, updated_at = ? WHERE case_id = ? AND plane_id = ?",
                (plane_revision_id, now, case_id, plane_id),
            )
        return [r for r in self.repo.list_plane_revisions(case_id, plane_id) if r.plane_revision_id == plane_revision_id][0]

    # ------------------------------------------------------------------
    # Calibrations & Checkpoints
    # ------------------------------------------------------------------

    def _load_and_verify_photo(self, conn: sqlite3.Connection, case_id: str, photo_ref_or_id: str) -> tuple[str, str, CanonicalImage]:
        p_row = self.repo.resolve_photo_row(conn, case_id, photo_ref_or_id)
        photo_id = str(p_row["photo_id"])
        expected_sha = str(p_row["sha256"])
        relpath = str(p_row["original_relpath"])
        try:
            self.workspace.assets.verify_asset(case_id, relpath, expected_sha)
            img_path = self.workspace.assets.resolve_asset_path(case_id, relpath)
        except Exception as exc:
            raise SpatialIntegrityError(f"Source photo integrity check failed for '{photo_id}': {exc}") from exc
        canon = load_canonical_image(img_path)
        return photo_id, expected_sha, canon

    def create_calibration_draft(
        self,
        case_id: str,
        *,
        photo_id: str,
        plane_id: str,
        correspondences: Sequence[Correspondence],
        method: str = "four_point",
        checkpoints: Sequence[Correspondence] = (),
        calibration_id: str | None = None,
        actor: str = "investigator",
    ) -> tuple[SpatialCalibrationRecord, SpatialCalibrationRevision]:
        self.repo.require_case(case_id)
        now = utc_now_iso()

        with self.workspace.db.transaction(immediate=True) as conn:
            resolved_photo_id, photo_sha256, canon = self._load_and_verify_photo(conn, case_id, photo_id)
            plane_row = conn.execute(
                "SELECT * FROM spatial_planes WHERE case_id = ? AND plane_id = ?", (case_id, plane_id)
            ).fetchone()
            if plane_row is None:
                raise SpatialPersistenceError(f"Plane '{plane_id}' not found in case '{case_id}'.")
            if not plane_row["current_revision_id"]:
                raise RevisionConflictError(f"Plane '{plane_id}' has no confirmed revision.")
            plane_rev_row = conn.execute(
                "SELECT * FROM spatial_plane_revisions WHERE case_id = ? AND plane_revision_id = ?",
                (case_id, plane_row["current_revision_id"]),
            ).fetchone()
            if plane_rev_row is None or plane_rev_row["status"] != "confirmed":
                raise RevisionConflictError(f"Plane '{plane_id}' current revision is not confirmed.")

            cal_state = str(plane_rev_row["calibration_state"])
            pw = float(plane_rev_row["width_m"]) if plane_rev_row["width_m"] is not None else None
            pl = float(plane_rev_row["length_m"]) if plane_rev_row["length_m"] is not None else None
            ar = float(plane_rev_row["aspect_ratio"]) if plane_rev_row["aspect_ratio"] is not None else None

            sol = estimate_homography(
                correspondences,
                canon.width,
                canon.height,
                method=method,
                calibration_state=cal_state,
                plane_width=pw,
                plane_length=pl,
                aspect_ratio=ar,
                checkpoints=checkpoints,
            )

            if calibration_id is None:
                cal_id = self.workspace.db.allocate_ref(conn, case_id, "spatial_calibration", "CAL")
                rev_num = 1
                conn.execute(
                    """
                    INSERT INTO spatial_calibrations (
                        case_id, calibration_id, photo_id, plane_id, current_revision_id,
                        created_by, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, NULL, ?, ?, ?)
                    """,
                    (case_id, cal_id, resolved_photo_id, plane_id, actor, now, now),
                )
            else:
                cal_id = calibration_id
                cal_row = conn.execute(
                    "SELECT * FROM spatial_calibrations WHERE case_id = ? AND calibration_id = ?",
                    (case_id, cal_id),
                ).fetchone()
                if cal_row is None:
                    raise SpatialPersistenceError(f"Calibration '{cal_id}' not found in case '{case_id}'.")
                if cal_row["photo_id"] != resolved_photo_id or cal_row["plane_id"] != plane_id:
                    raise RevisionConflictError("Calibration revision must target same photo and plane.")
                mx = conn.execute(
                    "SELECT COALESCE(MAX(revision_number), 0) AS mx FROM spatial_calibration_revisions WHERE case_id = ? AND calibration_id = ?",
                    (case_id, cal_id),
                ).fetchone()
                rev_num = int(mx["mx"]) + 1

            cal_rev_id = f"{cal_id}.R{rev_num}"
            diag_payload = {
                "normalized_condition_number": sol.normalized_condition_number,
                "inverse_consistency_error": sol.inverse_consistency_error,
                "round_trip_corner_error_px": sol.round_trip_corner_error_px,
                "denominator_ratio": sol.denominator_ratio,
                "perturbation_max_shift": sol.perturbation_max_shift,
                "fitting_residuals": {
                    "rmse": sol.fitting_residuals.rmse,
                    "max_error": sol.fitting_residuals.max_error,
                    "loo_rmse": sol.fitting_residuals.loo_rmse,
                    "is_independent_accuracy": False,
                },
                "checkpoint_evaluation": {
                    "checkpoint_count": sol.checkpoint_evaluation.checkpoint_count,
                    "rmse": sol.checkpoint_evaluation.rmse,
                    "max_error": sol.checkpoint_evaluation.max_error,
                    "independent_accuracy_established": sol.checkpoint_evaluation.independent_accuracy_established,
                },
                "warnings": list(sol.warnings),
            }
            conn.execute(
                """
                INSERT INTO spatial_calibration_revisions (
                    case_id, calibration_revision_id, calibration_id, revision_number,
                    photo_id, photo_sha256, plane_revision_id, method, calibration_state,
                    h_img_to_plane_json, h_plane_to_img_json, diagnostics_json,
                    quality_state, confirmation_status, confirmed_by, confirmed_at,
                    created_by, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'draft', NULL, NULL, ?, ?)
                """,
                (
                    case_id,
                    cal_rev_id,
                    cal_id,
                    rev_num,
                    resolved_photo_id,
                    photo_sha256,
                    plane_rev_row["plane_revision_id"],
                    sol.method,
                    sol.calibration_state,
                    json.dumps(sol.H.tolist()),
                    json.dumps(sol.H_inv.tolist()),
                    json.dumps(diag_payload, ensure_ascii=False),
                    sol.quality_state,
                    actor,
                    now,
                ),
            )
            for idx, c in enumerate(correspondences):
                cp_id = self.workspace.db.allocate_ref(conn, case_id, "spatial_cp", "CP")
                conn.execute(
                    """
                    INSERT INTO spatial_control_points (
                        case_id, control_point_id, calibration_revision_id, point_index,
                        label, image_u, image_v, plane_x, plane_y, unit
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        case_id,
                        cp_id,
                        cal_rev_id,
                        idx,
                        c.label or f"P{idx+1}",
                        c.image_point.u,
                        c.image_point.v,
                        c.plane_point.x,
                        c.plane_point.y,
                        c.plane_point.unit,
                    ),
                )
            for idx, ck in enumerate(checkpoints):
                ck_id = self.workspace.db.allocate_ref(conn, case_id, "spatial_chk", "CHK")
                err = sol.checkpoint_evaluation.per_point_errors[idx]
                conn.execute(
                    """
                    INSERT INTO spatial_checkpoints (
                        case_id, checkpoint_id, calibration_revision_id, label,
                        image_u, image_v, plane_x, plane_y, unit, residual_error,
                        created_by, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        case_id,
                        ck_id,
                        cal_rev_id,
                        ck.label or f"CK{idx+1}",
                        ck.image_point.u,
                        ck.image_point.v,
                        ck.plane_point.x,
                        ck.plane_point.y,
                        ck.plane_point.unit,
                        err,
                        actor,
                        now,
                    ),
                )

        cal_rec = self.repo.get_calibration(case_id, cal_id)
        cal_rev = [r for r in self.repo.list_calibration_revisions(case_id, cal_id) if r.calibration_revision_id == cal_rev_id][0]
        return cal_rec, cal_rev

    def add_checkpoint_to_draft(
        self,
        case_id: str,
        calibration_revision_id: str,
        checkpoint: Correspondence,
        *,
        actor: str = "investigator",
    ) -> SpatialCalibrationRevision:
        self.repo.require_case(case_id)
        now = utc_now_iso()
        with self.workspace.db.transaction(immediate=True) as conn:
            rev_row = conn.execute(
                "SELECT * FROM spatial_calibration_revisions WHERE case_id = ? AND calibration_revision_id = ?",
                (case_id, calibration_revision_id),
            ).fetchone()
            if rev_row is None:
                raise SpatialPersistenceError(f"Calibration revision '{calibration_revision_id}' not found.")
            if rev_row["confirmation_status"] != "draft":
                raise RevisionConflictError(
                    f"Cannot mutate confirmed/superseded calibration revision '{calibration_revision_id}'."
                )
            H = np.asarray(json.loads(rev_row["h_img_to_plane_json"]), dtype=np.float64)
            unit = "meters" if rev_row["calibration_state"] == "metric_calibrated" else "relative"
            ev = evaluate_checkpoints(H, [checkpoint], unit=unit)
            ck_id = self.workspace.db.allocate_ref(conn, case_id, "spatial_chk", "CHK")
            conn.execute(
                """
                INSERT INTO spatial_checkpoints (
                    case_id, checkpoint_id, calibration_revision_id, label,
                    image_u, image_v, plane_x, plane_y, unit, residual_error,
                    created_by, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    case_id,
                    ck_id,
                    calibration_revision_id,
                    checkpoint.label or ck_id,
                    checkpoint.image_point.u,
                    checkpoint.image_point.v,
                    checkpoint.plane_point.x,
                    checkpoint.plane_point.y,
                    checkpoint.plane_point.unit,
                    ev.per_point_errors[0],
                    actor,
                    now,
                ),
            )
            cal_id = str(rev_row["calibration_id"])
        return [r for r in self.repo.list_calibration_revisions(case_id, cal_id) if r.calibration_revision_id == calibration_revision_id][0]

    def confirm_calibration_revision(
        self,
        case_id: str,
        calibration_revision_id: str,
        *,
        actor: str = "investigator",
        pixels_per_unit: float = DEFAULT_RENDER_PX_PER_UNIT,
    ) -> tuple[SpatialCalibrationRevision, SpatialAssetRecord]:
        """Verify photo SHA-256, rectify PNG, persist asset & confirm revision atomically."""
        self.repo.require_case(case_id)
        now = utc_now_iso()

        # Pre-check & generate rectified PNG before write transaction
        conn_ro = self.workspace.db.connect()
        try:
            rev_row = conn_ro.execute(
                "SELECT * FROM spatial_calibration_revisions WHERE case_id = ? AND calibration_revision_id = ?",
                (case_id, calibration_revision_id),
            ).fetchone()
            if rev_row is None:
                raise SpatialPersistenceError(f"Calibration revision '{calibration_revision_id}' not found.")
            if rev_row["confirmation_status"] != "draft":
                raise RevisionConflictError(
                    f"Calibration revision '{calibration_revision_id}' is '{rev_row['confirmation_status']}', not 'draft'."
                )
            plane_rev = conn_ro.execute(
                "SELECT * FROM spatial_plane_revisions WHERE case_id = ? AND plane_revision_id = ?",
                (case_id, rev_row["plane_revision_id"]),
            ).fetchone()
            if plane_rev is None or plane_rev["status"] != "confirmed":
                raise RevisionConflictError("Cannot confirm calibration against an unconfirmed or missing plane revision.")

            resolved_photo_id, actual_sha, canon = self._load_and_verify_photo(
                conn_ro, case_id, str(rev_row["photo_id"])
            )
            if actual_sha.lower() != str(rev_row["photo_sha256"]).lower():
                raise SpatialIntegrityError("Source photo SHA-256 changed since calibration draft was created.")

            H = np.asarray(json.loads(rev_row["h_img_to_plane_json"]), dtype=np.float64)
            if rev_row["calibration_state"] == "metric_calibrated":
                pw = float(plane_rev["width_m"])
                pl = float(plane_rev["length_m"])
                unit = "meters"
            else:
                ar = float(plane_rev["aspect_ratio"])
                pw, pl = ar, 1.0
                unit = "relative"

            rect = rectify_planar_image(
                canon,
                H,
                plane_width=pw,
                plane_length=pl,
                unit=unit,
                pixels_per_unit=pixels_per_unit,
                auto_clamp_resolution=True,
            )
            cal_id = str(rev_row["calibration_id"])
        finally:
            self.workspace.db._release_connection(conn_ro)

        self.workspace.assets.ensure_case_dirs(case_id)
        filename = f"{calibration_revision_id}_rectified.png"
        newly_written: list[str] = []

        try:
            with self.workspace.db.transaction(immediate=True) as conn:
                tx_rev = conn.execute(
                    "SELECT * FROM spatial_calibration_revisions WHERE case_id = ? AND calibration_revision_id = ?",
                    (case_id, calibration_revision_id),
                ).fetchone()
                if tx_rev is None:
                    raise SpatialPersistenceError(f"Calibration revision '{calibration_revision_id}' not found.")
                if tx_rev["confirmation_status"] != "draft":
                    raise RevisionConflictError(
                        f"Calibration revision '{calibration_revision_id}' is '{tx_rev['confirmation_status']}', not 'draft'."
                    )
                tx_plane_rev = conn.execute(
                    "SELECT * FROM spatial_plane_revisions WHERE case_id = ? AND plane_revision_id = ?",
                    (case_id, tx_rev["plane_revision_id"]),
                ).fetchone()
                if tx_plane_rev is None or tx_plane_rev["status"] != "confirmed":
                    raise RevisionConflictError(
                        "Cannot confirm calibration against an unconfirmed, superseded, or missing plane revision."
                    )

                target_path = self.workspace.assets.resolve_asset_path(case_id, f"spatial/rectified/{filename}")
                existed = target_path.exists()
                res = self.workspace.assets.write_asset(
                    case_id, "spatial/rectified", filename, rect.png_bytes
                )
                if not existed:
                    newly_written.append(res.relpath)

                # Verify written asset hash on disk matches expected PNG sha256
                on_disk_sha = compute_sha256_file(res.full_path)
                if on_disk_sha != rect.derived_sha256:
                    raise SpatialIntegrityError("Written rectified asset SHA-256 verification failed.")
                conn.execute(
                    """
                    UPDATE spatial_calibration_revisions
                    SET confirmation_status = 'superseded'
                    WHERE case_id = ? AND calibration_id = ? AND confirmation_status = 'confirmed' AND calibration_revision_id != ?
                    """,
                    (case_id, cal_id, calibration_revision_id),
                )
                cur = conn.execute(
                    """
                    UPDATE spatial_calibration_revisions
                    SET confirmation_status = 'confirmed', confirmed_by = ?, confirmed_at = ?
                    WHERE case_id = ? AND calibration_revision_id = ? AND confirmation_status = 'draft'
                    """,
                    (actor, now, case_id, calibration_revision_id),
                )
                if cur.rowcount != 1:
                    raise RevisionConflictError(
                        f"Calibration revision '{calibration_revision_id}' could not be confirmed atomically."
                    )
                conn.execute(
                    "UPDATE spatial_calibrations SET current_revision_id = ?, updated_at = ? WHERE case_id = ? AND calibration_id = ?",
                    (calibration_revision_id, now, case_id, cal_id),
                )
                asset_id = self.workspace.db.allocate_ref(conn, case_id, "spatial_asset", "SPA")
                params = {
                    "output_width": rect.output_width,
                    "output_height": rect.output_height,
                    "effective_pixels_per_unit": rect.effective_pixels_per_unit,
                    "resolution_clamped": rect.resolution_clamped,
                    "valid_pixel_fraction": rect.valid_pixel_fraction,
                }
                conn.execute(
                    """
                    INSERT INTO spatial_assets (
                        case_id, asset_id, asset_type, source_photo_id, calibration_revision_id,
                        position_revision_id, relpath, sha256, size_bytes, params_json, created_at
                    ) VALUES (?, ?, 'rectified', ?, ?, NULL, ?, ?, ?, ?, ?)
                    """,
                    (
                        case_id,
                        asset_id,
                        resolved_photo_id,
                        calibration_revision_id,
                        res.relpath,
                        res.sha256,
                        res.size_bytes,
                        json.dumps(params, ensure_ascii=False),
                        now,
                    ),
                )
        except Exception:
            committed_relpaths = {a.relpath for a in self.repo.list_spatial_assets(case_id)}
            safe_to_clean = [rp for rp in newly_written if rp not in committed_relpaths]
            self.repo.cleanup_new_relpaths(case_id, safe_to_clean)
            raise

        cal_rev = [r for r in self.repo.list_calibration_revisions(case_id, cal_id) if r.calibration_revision_id == calibration_revision_id][0]
        asset_rec = [a for a in self.repo.list_spatial_assets(case_id) if a.asset_id == asset_id][0]
        return cal_rev, asset_rec

    # ------------------------------------------------------------------
    # Positions & Recalculation Drafts
    # ------------------------------------------------------------------

    def create_position_draft(
        self,
        case_id: str,
        *,
        evidence_id: str,
        calibration_revision_id: str,
        image_u: float,
        image_v: float,
        det_ref: str | None = None,
        positioning_method: str = "manual",
        plane_membership_confirmed: bool = True,
        off_plane_flag: bool = False,
        uncertainty_assumptions: dict[str, Any] | None = None,
        notes: str | None = None,
        position_id: str | None = None,
        actor: str = "investigator",
    ) -> tuple[SpatialPositionRecord, SpatialPositionRevision]:
        self.repo.require_case(case_id)
        now = utc_now_iso()

        with self.workspace.db.transaction(immediate=True) as conn:
            ev_row = self.repo.resolve_evidence_row(conn, case_id, evidence_id)
            resolved_ev_id = str(ev_row["evidence_id"])
            cal_rev_row = conn.execute(
                "SELECT * FROM spatial_calibration_revisions WHERE case_id = ? AND calibration_revision_id = ?",
                (case_id, calibration_revision_id),
            ).fetchone()
            if cal_rev_row is None:
                raise SpatialPersistenceError(f"Calibration revision '{calibration_revision_id}' not found.")
            cal_status = self.repo.evaluate_calibration_status_conn(conn, case_id, calibration_revision_id)
            if not cal_status.is_current:
                raise RevisionConflictError(
                    f"Calibration revision '{calibration_revision_id}' is not current: {cal_status.stale_reasons}"
                )

            photo_id = str(cal_rev_row["photo_id"])
            cal_id = str(cal_rev_row["calibration_id"])
            plane_rev_id = str(cal_rev_row["plane_revision_id"])
            H = np.asarray(json.loads(cal_rev_row["h_img_to_plane_json"]), dtype=np.float64)
            unit = "meters" if cal_rev_row["calibration_state"] == "metric_calibrated" else "relative"

            if det_ref is not None:
                from src.case_context.yolo_store import SQLiteYoloStore

                yolo_store = SQLiteYoloStore(self.workspace)
                try:
                    cand = yolo_store.get_candidate(case_id, det_ref)
                except Exception as exc:
                    raise SpatialPersistenceError(f"Detection '{det_ref}' not found in case '{case_id}'.") from exc
                if f"{case_id}::{cand.photo_id}" != photo_id and cand.photo_id != photo_id:
                    raise RevisionConflictError(f"Detection '{det_ref}' does not belong to calibration photo '{photo_id}'.")
                if cand.disposition != "confirmed":
                    raise RevisionConflictError(
                        f"Detection '{det_ref}' has disposition '{cand.disposition}'; only 'confirmed' detections can be positioned."
                    )

            cp_rows = conn.execute(
                "SELECT image_u, image_v FROM spatial_control_points WHERE case_id = ? AND calibration_revision_id = ? ORDER BY point_index ASC",
                (case_id, calibration_revision_id),
            ).fetchall()
            poly = [CanonicalImagePoint(float(r["image_u"]), float(r["image_v"])) for r in cp_rows]
            img_pt = CanonicalImagePoint(image_u, image_v)
            pln_pt = image_to_plane(H, img_pt, unit=unit)
            in_region = is_point_in_supported_region(img_pt, poly)

            if position_id is None:
                pos_id = self.workspace.db.allocate_ref(conn, case_id, "spatial_position", "POS")
                rev_num = 1
                conn.execute(
                    """
                    INSERT INTO spatial_positions (
                        case_id, position_id, evidence_id, photo_id, calibration_id,
                        current_revision_id, created_by, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, NULL, ?, ?, ?)
                    """,
                    (case_id, pos_id, resolved_ev_id, photo_id, cal_id, actor, now, now),
                )
            else:
                pos_id = position_id
                pos_row = conn.execute(
                    "SELECT * FROM spatial_positions WHERE case_id = ? AND position_id = ?",
                    (case_id, pos_id),
                ).fetchone()
                if pos_row is None:
                    raise SpatialPersistenceError(f"Position '{pos_id}' not found in case '{case_id}'.")
                mx = conn.execute(
                    "SELECT COALESCE(MAX(revision_number), 0) AS mx FROM spatial_position_revisions WHERE case_id = ? AND position_id = ?",
                    (case_id, pos_id),
                ).fetchone()
                rev_num = int(mx["mx"]) + 1

            pos_rev_id = f"{pos_id}.R{rev_num}"
            conn.execute(
                """
                INSERT INTO spatial_position_revisions (
                    case_id, position_revision_id, position_id, revision_number,
                    evidence_id, photo_id, plane_revision_id, calibration_revision_id,
                    det_ref, image_u, image_v, plane_x, plane_y, unit, positioning_method,
                    plane_membership_confirmed, off_plane_flag, in_supported_region,
                    confirmation_status, uncertainty_assumptions_json, notes,
                    confirmed_by, confirmed_at, created_by, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'draft', ?, ?, NULL, NULL, ?, ?)
                """,
                (
                    case_id,
                    pos_rev_id,
                    pos_id,
                    rev_num,
                    resolved_ev_id,
                    photo_id,
                    plane_rev_id,
                    calibration_revision_id,
                    det_ref,
                    img_pt.u,
                    img_pt.v,
                    pln_pt.x,
                    pln_pt.y,
                    unit,
                    positioning_method,
                    1 if plane_membership_confirmed else 0,
                    1 if off_plane_flag else 0,
                    1 if in_region else 0,
                    json.dumps(uncertainty_assumptions or {}, ensure_ascii=False),
                    notes,
                    actor,
                    now,
                ),
            )

        pos_rec = self.repo.get_position(case_id, pos_id)
        pos_rev = [r for r in self.repo.list_position_revisions(case_id, pos_id) if r.position_revision_id == pos_rev_id][0]
        return pos_rec, pos_rev

    def confirm_position_revision(
        self,
        case_id: str,
        position_revision_id: str,
        *,
        actor: str = "investigator",
    ) -> SpatialPositionRevision:
        self.repo.require_case(case_id)
        now = utc_now_iso()
        with self.workspace.db.transaction(immediate=True) as conn:
            rev_row = conn.execute(
                "SELECT * FROM spatial_position_revisions WHERE case_id = ? AND position_revision_id = ?",
                (case_id, position_revision_id),
            ).fetchone()
            if rev_row is None:
                raise SpatialPersistenceError(f"Position revision '{position_revision_id}' not found.")
            if rev_row["confirmation_status"] != "draft":
                raise RevisionConflictError(
                    f"Position revision '{position_revision_id}' is '{rev_row['confirmation_status']}', not 'draft'."
                )
            if not bool(rev_row["plane_membership_confirmed"]) or bool(rev_row["off_plane_flag"]):
                raise RevisionConflictError("Cannot confirm off-plane or unconfirmed plane-membership position.")
            if not bool(rev_row["in_supported_region"]):
                raise RevisionConflictError("Cannot confirm position outside the calibrated supported region.")
            cal_status = self.repo.evaluate_calibration_status_conn(
                conn, case_id, str(rev_row["calibration_revision_id"])
            )
            if not cal_status.is_current:
                raise RevisionConflictError(
                    f"Calibration revision '{rev_row['calibration_revision_id']}' is stale: {cal_status.stale_reasons}"
                )

            pos_id = str(rev_row["position_id"])
            conn.execute(
                """
                UPDATE spatial_position_revisions
                SET confirmation_status = 'superseded'
                WHERE case_id = ? AND position_id = ? AND confirmation_status = 'confirmed' AND position_revision_id != ?
                """,
                (case_id, pos_id, position_revision_id),
            )
            cur = conn.execute(
                """
                UPDATE spatial_position_revisions
                SET confirmation_status = 'confirmed', confirmed_by = ?, confirmed_at = ?
                WHERE case_id = ? AND position_revision_id = ? AND confirmation_status = 'draft'
                """,
                (actor, now, case_id, position_revision_id),
            )
            if cur.rowcount != 1:
                raise RevisionConflictError(
                    f"Position revision '{position_revision_id}' could not be confirmed atomically."
                )
            conn.execute(
                "UPDATE spatial_positions SET current_revision_id = ?, updated_at = ? WHERE case_id = ? AND position_id = ?",
                (position_revision_id, now, case_id, pos_id),
            )

        return [r for r in self.repo.list_position_revisions(case_id, pos_id) if r.position_revision_id == position_revision_id][0]

    def create_recalculation_draft(
        self,
        case_id: str,
        position_id: str,
        new_calibration_revision_id: str,
        *,
        actor: str = "investigator",
    ) -> SpatialPositionRevision:
        """Create an unconfirmed draft position revision using previous image (u, v) and new calibration."""
        self.repo.require_case(case_id)
        revs = self.repo.list_position_revisions(case_id, position_id)
        if not revs:
            raise SpatialPersistenceError(f"Position '{position_id}' has no revisions.")
        latest = revs[-1]
        _, new_rev = self.create_position_draft(
            case_id,
            evidence_id=latest.evidence_id,
            calibration_revision_id=new_calibration_revision_id,
            image_u=latest.image_u,
            image_v=latest.image_v,
            det_ref=latest.det_ref,
            positioning_method=latest.positioning_method,
            plane_membership_confirmed=latest.plane_membership_confirmed,
            off_plane_flag=latest.off_plane_flag,
            uncertainty_assumptions=latest.uncertainty_assumptions,
            notes=f"Recalculation draft from {latest.position_revision_id}",
            position_id=position_id,
            actor=actor,
        )
        return new_rev

    # ------------------------------------------------------------------
    # Measurements & Export Selections
    # ------------------------------------------------------------------

    def save_measurement(
        self,
        case_id: str,
        pos_revision_id_1: str,
        pos_revision_id_2: str,
        *,
        measurement_type: str = "euclidean_distance",
        actor: str = "investigator",
    ) -> SpatialMeasurementRecord:
        self.repo.require_case(case_id)
        now = utc_now_iso()
        with self.workspace.db.transaction(immediate=True) as conn:
            s1 = self.repo.evaluate_position_status_conn(conn, case_id, pos_revision_id_1)
            s2 = self.repo.evaluate_position_status_conn(conn, case_id, pos_revision_id_2)
            if not s1.is_current or not s2.is_current:
                raise RevisionConflictError(
                    f"Measurements require current confirmed positions: s1={s1.stale_reasons}, s2={s2.stale_reasons}"
                )
            r1 = conn.execute(
                "SELECT * FROM spatial_position_revisions WHERE case_id = ? AND position_revision_id = ?",
                (case_id, pos_revision_id_1),
            ).fetchone()
            r2 = conn.execute(
                "SELECT * FROM spatial_position_revisions WHERE case_id = ? AND position_revision_id = ?",
                (case_id, pos_revision_id_2),
            ).fetchone()
            assert r1 is not None and r2 is not None
            if r1["plane_revision_id"] != r2["plane_revision_id"]:
                raise RevisionConflictError("Cannot measure distance across different plane revisions.")
            if r1["unit"] != "meters" or r2["unit"] != "meters":
                raise RevisionConflictError("Metric distance measurement requires metric_calibrated positions.")

            dist = math.hypot(float(r2["plane_x"]) - float(r1["plane_x"]), float(r2["plane_y"]) - float(r1["plane_y"]))
            meas_id = self.workspace.db.allocate_ref(conn, case_id, "spatial_meas", "MEAS")
            conn.execute(
                """
                INSERT INTO spatial_measurements (
                    case_id, measurement_id, measurement_type, plane_revision_id,
                    source_position_revisions_json, nominal_value, unit,
                    uncertainty_json, provenance_json, created_by, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'meters', '{}', ?, ?, ?)
                """,
                (
                    case_id,
                    meas_id,
                    measurement_type,
                    r1["plane_revision_id"],
                    json.dumps([pos_revision_id_1, pos_revision_id_2]),
                    dist,
                    json.dumps({"dx_m": float(r2["plane_x"]) - float(r1["plane_x"]), "dy_m": float(r2["plane_y"]) - float(r1["plane_y"])}),
                    actor,
                    now,
                ),
            )
        return [m for m in self.repo.list_measurements(case_id) if m.measurement_id == meas_id][0]

    def select_export_position(
        self,
        case_id: str,
        evidence_id: str,
        position_revision_id: str,
        *,
        actor: str = "investigator",
    ) -> SpatialExportSelection:
        self.repo.require_case(case_id)
        now = utc_now_iso()
        with self.workspace.db.transaction(immediate=True) as conn:
            ev_row = self.repo.resolve_evidence_row(conn, case_id, evidence_id)
            resolved_ev_id = str(ev_row["evidence_id"])
            status = self.repo.evaluate_position_status_conn(conn, case_id, position_revision_id)
            if not status.is_current:
                raise RevisionConflictError(
                    f"Export selection requires current confirmed position: {status.stale_reasons}"
                )
            rev_row = conn.execute(
                """
                SELECT pr.position_id, pl.plane_id
                FROM spatial_position_revisions pr
                JOIN spatial_plane_revisions pl ON pl.case_id = pr.case_id AND pl.plane_revision_id = pr.plane_revision_id
                WHERE pr.case_id = ? AND pr.position_revision_id = ?
                """,
                (case_id, position_revision_id),
            ).fetchone()
            assert rev_row is not None
            conn.execute(
                """
                INSERT INTO spatial_export_selections (
                    case_id, evidence_id, plane_id, position_id, position_revision_id,
                    selected_by, selected_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(case_id, evidence_id) DO UPDATE SET
                    plane_id = excluded.plane_id,
                    position_id = excluded.position_id,
                    position_revision_id = excluded.position_revision_id,
                    selected_by = excluded.selected_by,
                    selected_at = excluded.selected_at
                """,
                (
                    case_id,
                    resolved_ev_id,
                    rev_row["plane_id"],
                    rev_row["position_id"],
                    position_revision_id,
                    actor,
                    now,
                ),
            )
        return [s for s in self.repo.list_export_selections(case_id) if s.evidence_id == resolved_ev_id][0]

    # ------------------------------------------------------------------
    # Convenience Pass-Throughs
    # ------------------------------------------------------------------

    def evaluate_calibration_status(self, case_id: str, calibration_revision_id: str) -> DependencyStatus:
        return self.repo.evaluate_calibration_status(case_id, calibration_revision_id)

    def evaluate_position_status(self, case_id: str, position_revision_id: str) -> DependencyStatus:
        return self.repo.evaluate_position_status(case_id, position_revision_id)

    def evaluate_measurement_status(self, case_id: str, measurement_id: str) -> DependencyStatus:
        return self.repo.evaluate_measurement_status(case_id, measurement_id)

    def diagnose_spatial_integrity(self, case_id: str) -> SpatialIntegrityDiagnostics:
        return self.repo.diagnose_spatial_integrity(case_id)

    # ------------------------------------------------------------------
    # S4 — Read-Only Visual Retrieval, Positioning Suggestions & Off-Plane
    # ------------------------------------------------------------------

    def get_photo_visual_context(self, case_id: str, photo_id: str) -> PhotoVisualContext:
        """Read-only retrieval of photo metadata, disposition-partitioned detections, and evidence."""
        from src.case_context.yolo_store import SQLiteYoloStore

        self.repo.require_case(case_id)
        yolo_store = SQLiteYoloStore(self.workspace)
        try:
            photo = yolo_store.get_photo(case_id, photo_id)
        except Exception as exc:
            raise SpatialPersistenceError(f"Photo '{photo_id}' not found in case '{case_id}'.") from exc

        disp_w, disp_h = (
            (photo.height, photo.width) if photo.exif_orientation in (5, 6, 7, 8) else (photo.width, photo.height)
        )
        candidates = yolo_store.list_candidates(case_id, photo_id=photo.photo_id)
        confirmed: list[dict[str, Any]] = []
        unreviewed: list[dict[str, Any]] = []
        dismissed: list[dict[str, Any]] = []
        for c in candidates:
            entry = c.to_dict()
            if c.disposition == "confirmed":
                confirmed.append(entry)
            elif c.disposition == "dismissed":
                dismissed.append(entry)
            else:
                unreviewed.append(entry)

        ev_rows = yolo_store.list_evidence(case_id)
        eligible = tuple(
            {
                "evidence_id": e.evidence_id,
                "ref": e.ref,
                "label": e.label,
                "creation_source": e.creation_source,
                "photo_refs": list(e.photo_refs),
                "det_refs": list(e.det_refs),
                "linked_to_photo": photo.ref in e.photo_refs,
            }
            for e in ev_rows
        )
        return PhotoVisualContext(
            case_id=case_id,
            photo_id=photo.photo_id,
            canonical_width=disp_w,
            canonical_height=disp_h,
            exif_orientation=photo.exif_orientation,
            photo_sha256=photo.sha256,
            confirmed_detections=tuple(confirmed),
            unreviewed_detections=tuple(unreviewed),
            dismissed_detections=tuple(dismissed),
            eligible_evidence=eligible,
        )

    def suggest_evidence_position(
        self,
        case_id: str,
        photo_id: str,
        calibration_revision_id: str,
        *,
        evidence_id: str | None = None,
        det_ref: str | None = None,
        method: str = "mask_centroid",
    ) -> SuggestedEvidencePosition:
        """Compute read-only positioning suggestion from SAM 3 mask or bbox with authority checks."""
        from src.case_context.yolo_store import SQLiteYoloStore

        self.repo.require_case(case_id)
        if method not in ("mask_centroid", "contact_point"):
            raise CalibrationValidationError(f"Unsupported suggestion method: {method!r}")

        yolo_store = SQLiteYoloStore(self.workspace)
        try:
            photo = yolo_store.get_photo(case_id, photo_id)
        except Exception as exc:
            raise SpatialPersistenceError(f"Photo '{photo_id}' not found in case '{case_id}'.") from exc
        disp_w, disp_h = (
            (photo.height, photo.width) if photo.exif_orientation in (5, 6, 7, 8) else (photo.width, photo.height)
        )

        conn = self.workspace.db.connect()
        try:
            cal_rev_row = conn.execute(
                "SELECT * FROM spatial_calibration_revisions WHERE case_id = ? AND calibration_revision_id = ?",
                (case_id, calibration_revision_id),
            ).fetchone()
            if cal_rev_row is None:
                raise SpatialPersistenceError(f"Calibration revision '{calibration_revision_id}' not found.")
            cp_rows = conn.execute(
                "SELECT image_u, image_v FROM spatial_control_points WHERE case_id = ? AND calibration_revision_id = ? ORDER BY point_index ASC",
                (case_id, calibration_revision_id),
            ).fetchall()
            if evidence_id is not None:
                self.repo.resolve_evidence_row(conn, case_id, evidence_id)
        finally:
            self.workspace.db._release_connection(conn)

        H = np.asarray(json.loads(cal_rev_row["h_img_to_plane_json"]), dtype=np.float64)
        unit = "meters" if cal_rev_row["calibration_state"] == "metric_calibrated" else "relative"
        poly = [CanonicalImagePoint(float(r["image_u"]), float(r["image_v"])) for r in cp_rows]

        resolved_det_ref = det_ref
        if resolved_det_ref is None and evidence_id is not None:
            ev = yolo_store.get_evidence(case_id, evidence_id)
            prefix = f"photos.{photo.photo_id}."
            for dr in ev.det_refs:
                if dr.startswith(prefix):
                    resolved_det_ref = dr
                    break
            if resolved_det_ref is None and ev.det_refs:
                resolved_det_ref = ev.det_refs[0]

        if resolved_det_ref is None:
            raise CalibrationValidationError(
                "No detection reference available for mask/contact suggestion; use manual positioning."
            )

        try:
            cand = yolo_store.get_candidate(case_id, resolved_det_ref)
        except Exception as exc:
            raise SpatialPersistenceError(f"Detection '{resolved_det_ref}' not found in case '{case_id}'.") from exc
        if cand.photo_id != photo.photo_id:
            raise CalibrationValidationError(f"Detection '{resolved_det_ref}' does not belong to photo '{photo.photo_id}'.")
        if cand.disposition == "dismissed":
            raise CalibrationValidationError(f"Dismissed detection '{cand.ref}' cannot be positioned.")

        is_unreviewed = cand.disposition == "unreviewed"
        mask_arr = yolo_store.load_candidate_mask(case_id, cand.ref, verify_sha256=True) if cand.mask_ref else None

        if method == "mask_centroid":
            if mask_arr is None:
                raise CalibrationValidationError(f"Detection '{cand.ref}' has no mask for mask_centroid.")
            suggestion = suggest_mask_centroid(mask_arr, disp_w, disp_h, source_det_ref=cand.ref)
        else:
            suggestion = suggest_contact_point(
                mask=mask_arr,
                bbox_xyxy=cand.bbox_xyxy,
                canonical_width=disp_w,
                canonical_height=disp_h,
                source_det_ref=cand.ref,
            )

        pln_pt = image_to_plane(H, suggestion.image_point, unit=unit)
        in_region = is_point_in_supported_region(suggestion.image_point, poly)

        warnings: list[str] = []
        if is_unreviewed:
            warnings.append("Unreviewed machine detection cannot be confirmed as an authoritative evidence position.")
        if not in_region:
            warnings.append("Suggested point lies outside the calibrated supported region and cannot be confirmed.")
        if evidence_id is None:
            warnings.append("No confirmed evidence record specified; only promoted/manual evidence can be confirmed.")

        return SuggestedEvidencePosition(
            suggestion=suggestion,
            plane_point=pln_pt,
            in_supported_region=in_region,
            eligible_for_confirmation=bool(evidence_id is not None and not is_unreviewed and in_region),
            warnings=tuple(warnings),
        )

    def mark_evidence_off_plane(
        self,
        case_id: str,
        evidence_id: str,
        photo_id: str,
        calibration_revision_id: str,
        *,
        reason: str,
        actor: str = "investigator",
        image_point: CanonicalImagePoint | None = None,
        det_ref: str | None = None,
        position_id: str | None = None,
    ) -> SpatialPositionRevision:
        """Record an evidence item as off-plane (never confirmable, always stale/unconfirmed)."""
        if not isinstance(reason, str) or not reason.strip():
            raise CalibrationValidationError("A non-empty reason is required to mark evidence off-plane.")
        ctx = self.get_photo_visual_context(case_id, photo_id)
        pt = image_point or CanonicalImagePoint(ctx.canonical_width / 2.0, ctx.canonical_height / 2.0)
        _, rev = self.create_position_draft(
            case_id,
            evidence_id=evidence_id,
            calibration_revision_id=calibration_revision_id,
            image_u=pt.u,
            image_v=pt.v,
            det_ref=det_ref,
            positioning_method="manual",
            plane_membership_confirmed=False,
            off_plane_flag=True,
            notes=reason.strip(),
            position_id=position_id,
            actor=actor,
        )
        return rev

    # ------------------------------------------------------------------
    # Phase S5 — Spatial Measurements & Uncertainty
    # ------------------------------------------------------------------

    def _build_metric_position_and_spec(
        self,
        conn: Any,
        case_id: str,
        position_revision_id: str,
    ) -> tuple[MetricPositionInput, CalibratedPointSpec]:
        pos_row = conn.execute(
            "SELECT * FROM spatial_position_revisions WHERE case_id = ? AND position_revision_id = ?",
            (case_id, position_revision_id),
        ).fetchone()
        if pos_row is None:
            raise SpatialPersistenceError(
                f"Position revision '{position_revision_id}' not found in case '{case_id}'."
            )

        status = self.repo.evaluate_position_status_conn(conn, case_id, position_revision_id)
        cal_row = conn.execute(
            "SELECT * FROM spatial_calibration_revisions WHERE case_id = ? AND calibration_revision_id = ?",
            (case_id, pos_row["calibration_revision_id"]),
        ).fetchone()
        plane_row = conn.execute(
            "SELECT * FROM spatial_plane_revisions WHERE case_id = ? AND plane_revision_id = ?",
            (case_id, pos_row["plane_revision_id"]),
        ).fetchone()
        photo_row = conn.execute(
            "SELECT width, height, exif_orientation FROM photos WHERE case_id = ? AND photo_id = ?",
            (case_id, pos_row["photo_id"]),
        ).fetchone()
        if cal_row is None or plane_row is None or photo_row is None:
            raise SpatialPersistenceError(
                f"Missing calibration, plane, or photo dependency for {position_revision_id}."
            )

        raw_w = int(photo_row["width"])
        raw_h = int(photo_row["height"])
        exif_ori = photo_row["exif_orientation"]
        if exif_ori in (5, 6, 7, 8):
            disp_w, disp_h = raw_h, raw_w
        else:
            disp_w, disp_h = raw_w, raw_h

        cp_rows = conn.execute(
            """
            SELECT * FROM spatial_control_points
            WHERE case_id = ? AND calibration_revision_id = ?
            ORDER BY point_index ASC
            """,
            (case_id, cal_row["calibration_revision_id"]),
        ).fetchall()
        plane_unit = str(plane_row["unit"])
        correspondences = tuple(
            Correspondence(
                image_point=CanonicalImagePoint(float(cp["image_u"]), float(cp["image_v"])),
                plane_point=PlanePoint(float(cp["plane_x"]), float(cp["plane_y"]), unit=plane_unit),
                label=str(cp["label"] or ""),
            )
            for cp in cp_rows
        )

        metric_input = MetricPositionInput(
            position_id=str(pos_row["position_id"]),
            position_revision_id=str(pos_row["position_revision_id"]),
            evidence_id=str(pos_row["evidence_id"]),
            photo_id=str(pos_row["photo_id"]),
            plane_id=str(plane_row["plane_id"]),
            plane_revision_id=str(pos_row["plane_revision_id"]),
            calibration_id=str(cal_row["calibration_id"]),
            calibration_revision_id=str(pos_row["calibration_revision_id"]),
            plane_point=PlanePoint(
                float(pos_row["plane_x"]),
                float(pos_row["plane_y"]),
                unit=str(pos_row["unit"]),
            ),
            calibration_state=str(plane_row["calibration_state"]),
            is_confirmed=(str(pos_row["confirmation_status"]) == "confirmed"),
            is_current=status.is_current,
            is_off_plane=bool(pos_row["off_plane_flag"]),
            in_supported_region=bool(pos_row["in_supported_region"]),
        )
        spec = CalibratedPointSpec(
            calibration_id=str(cal_row["calibration_id"]),
            photo_id=str(pos_row["photo_id"]),
            image_width=disp_w,
            image_height=disp_h,
            method=str(cal_row["method"]),
            plane_width_m=float(plane_row["width_m"] or 0.0),
            plane_length_m=float(plane_row["length_m"] or 0.0),
            control_correspondences=correspondences,
            image_point=CanonicalImagePoint(float(pos_row["image_u"]), float(pos_row["image_v"])),
        )
        return metric_input, spec

    def measure_positions(
        self,
        case_id: str,
        position_revision_id_a: str,
        position_revision_id_b: str,
        *,
        actor: str = "investigator",
        measurement_type: str = "planar_distance",
        include_uncertainty: bool = True,
        uncertainty_config: UncertaintyConfig | None = None,
        save: bool = True,
    ) -> dict[str, Any]:
        """Compute deterministic pairwise measurement + optional Monte Carlo uncertainty, optionally persisting."""
        self.repo.require_case(case_id)
        conn = self.workspace.db.connect()
        try:
            pos_a, spec_a = self._build_metric_position_and_spec(conn, case_id, position_revision_id_a)
            pos_b, spec_b = self._build_metric_position_and_spec(conn, case_id, position_revision_id_b)
        finally:
            self.workspace.db._release_connection(conn)

        measurement = compute_pairwise_measurement(pos_a, pos_b, measurement_type=measurement_type)
        uncertainty: DistanceUncertaintyResult | None = None
        if include_uncertainty:
            uncertainty = simulate_distance_uncertainty(spec_a, spec_b, uncertainty_config)

        persisted: SpatialMeasurementRecord | None = None
        if save:
            now = utc_now_iso()
            provenance = {
                "dx_m": measurement.dx_m,
                "dy_m": measurement.dy_m,
                "angle_deg": measurement.angle_deg,
                "axis_direction_label": measurement.axis_direction_label,
                "plane_id": measurement.plane_id,
                "plane_revision_id": measurement.plane_revision_id,
                "calibration_revisions": [pos_a.calibration_revision_id, pos_b.calibration_revision_id],
                "limitations": list(UNMODELLED_ERROR_LIMITATIONS),
            }
            uncertainty_dict = uncertainty.to_dict() if uncertainty is not None else {}
            with self.workspace.db.transaction(immediate=True) as wconn:
                meas_id = self.workspace.db.allocate_ref(wconn, case_id, "spatial_meas", "MEAS")
                wconn.execute(
                    """
                    INSERT INTO spatial_measurements (
                        case_id, measurement_id, measurement_type, plane_revision_id,
                        source_position_revisions_json, nominal_value, unit,
                        uncertainty_json, provenance_json, created_by, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 'meters', ?, ?, ?, ?)
                    """,
                    (
                        case_id,
                        meas_id,
                        measurement.measurement_type,
                        measurement.plane_revision_id,
                        json.dumps(list(measurement.source_position_revisions)),
                        measurement.distance_m,
                        json.dumps(uncertainty_dict),
                        json.dumps(provenance),
                        actor,
                        now,
                    ),
                )
            persisted = [m for m in self.repo.list_measurements(case_id) if m.measurement_id == meas_id][0]

        return {
            "measurement": measurement,
            "uncertainty": uncertainty,
            "persisted_record": persisted,
        }

    def measure_position_to_landmark(
        self,
        case_id: str,
        position_revision_id: str,
        landmark_xy_m: tuple[float, float],
        landmark_label: str,
        *,
        actor: str = "investigator",
        include_uncertainty: bool = True,
        uncertainty_config: UncertaintyConfig | None = None,
        save: bool = True,
    ) -> dict[str, Any]:
        """Compute deterministic distance to a physical landmark + optional uncertainty, optionally persisting."""
        self.repo.require_case(case_id)
        conn = self.workspace.db.connect()
        try:
            pos, spec = self._build_metric_position_and_spec(conn, case_id, position_revision_id)
        finally:
            self.workspace.db._release_connection(conn)

        measurement = compute_landmark_distance(pos, landmark_xy_m, landmark_label)
        uncertainty: DistanceUncertaintyResult | None = None
        if include_uncertainty:
            uncertainty = simulate_landmark_distance_uncertainty(
                spec, measurement.landmark_xy_m, uncertainty_config
            )

        persisted: SpatialMeasurementRecord | None = None
        if save:
            now = utc_now_iso()
            provenance = {
                "dx_m": measurement.dx_m,
                "dy_m": measurement.dy_m,
                "angle_deg": measurement.angle_deg,
                "axis_direction_label": measurement.axis_direction_label,
                "landmark_label": measurement.landmark_label,
                "landmark_xy_m": list(measurement.landmark_xy_m),
                "plane_id": measurement.plane_id,
                "plane_revision_id": measurement.plane_revision_id,
                "calibration_revisions": [pos.calibration_revision_id],
                "limitations": list(UNMODELLED_ERROR_LIMITATIONS),
            }
            uncertainty_dict = uncertainty.to_dict() if uncertainty is not None else {}
            with self.workspace.db.transaction(immediate=True) as wconn:
                meas_id = self.workspace.db.allocate_ref(wconn, case_id, "spatial_meas", "MEAS")
                wconn.execute(
                    """
                    INSERT INTO spatial_measurements (
                        case_id, measurement_id, measurement_type, plane_revision_id,
                        source_position_revisions_json, nominal_value, unit,
                        uncertainty_json, provenance_json, created_by, created_at
                    ) VALUES (?, ?, 'reference_point_distance', ?, ?, ?, 'meters', ?, ?, ?, ?)
                    """,
                    (
                        case_id,
                        meas_id,
                        measurement.plane_revision_id,
                        json.dumps([pos.position_revision_id]),
                        measurement.distance_m,
                        json.dumps(uncertainty_dict),
                        json.dumps(provenance),
                        actor,
                        now,
                    ),
                )
            persisted = [m for m in self.repo.list_measurements(case_id) if m.measurement_id == meas_id][0]

        return {
            "measurement": measurement,
            "uncertainty": uncertainty,
            "persisted_record": persisted,
        }

    def estimate_position_uncertainty(
        self,
        case_id: str,
        position_revision_id: str,
        *,
        uncertainty_config: UncertaintyConfig | None = None,
    ) -> PositionUncertaintyResult:
        """Compute 2D planar uncertainty for a confirmed metric position."""
        self.repo.require_case(case_id)
        conn = self.workspace.db.connect()
        try:
            pos, spec = self._build_metric_position_and_spec(conn, case_id, position_revision_id)
        finally:
            self.workspace.db._release_connection(conn)

        from src.spatial.measurements import validate_metric_position

        validate_metric_position(pos)
        return simulate_position_uncertainty(spec, uncertainty_config)

    # ------------------------------------------------------------------
    # Phase S6 — Multi-Photograph Comparability & Analytical Selection
    # ------------------------------------------------------------------

    def check_position_comparability(
        self,
        case_id: str,
        position_revision_id_a: str,
        position_revision_id_b: str,
    ) -> ComparabilityResult:
        """Evaluate S6.2 comparability between two persisted position revisions at read time."""
        self.repo.require_case(case_id)
        conn = self.workspace.db.connect()
        try:
            pos_a, _ = self._build_metric_position_and_spec(conn, case_id, position_revision_id_a)
            pos_b, _ = self._build_metric_position_and_spec(conn, case_id, position_revision_id_b)
        finally:
            self.workspace.db._release_connection(conn)
        return evaluate_position_comparability(pos_a, pos_b)

    def compare_evidence_observations(
        self,
        case_id: str,
        position_revision_id_a: str,
        position_revision_id_b: str,
        *,
        actor: str = "investigator",
        include_uncertainty: bool = True,
        uncertainty_config: UncertaintyConfig | None = None,
        save: bool = True,
    ) -> dict[str, Any]:
        """Compute cross-photo discrepancy for the same evidence item across two photos."""
        self.repo.require_case(case_id)
        conn = self.workspace.db.connect()
        try:
            pos_a, spec_a = self._build_metric_position_and_spec(conn, case_id, position_revision_id_a)
            pos_b, spec_b = self._build_metric_position_and_spec(conn, case_id, position_revision_id_b)
        finally:
            self.workspace.db._release_connection(conn)

        disc = compute_cross_photo_discrepancy(
            pos_a,
            pos_b,
            spec_a=spec_a if include_uncertainty else None,
            spec_b=spec_b if include_uncertainty else None,
            uncertainty_config=uncertainty_config,
        )

        persisted: SpatialMeasurementRecord | None = None
        if save:
            now = utc_now_iso()
            provenance = {
                "dx_m": disc.dx_m,
                "dy_m": disc.dy_m,
                "evidence_id": disc.evidence_id,
                "plane_id": disc.plane_id,
                "plane_revision_id": disc.plane_revision_id,
                "observation_a": disc.observation_a,
                "observation_b": disc.observation_b,
                "calibration_revisions": [pos_a.calibration_revision_id, pos_b.calibration_revision_id],
                "possible_explanations": list(disc.possible_explanations),
                "non_adjudication_notice": disc.non_adjudication_notice,
                "limitations": list(disc.limitations),
            }
            uncertainty_dict = disc.uncertainty.to_dict() if disc.uncertainty is not None else {}
            with self.workspace.db.transaction(immediate=True) as wconn:
                meas_id = self.workspace.db.allocate_ref(wconn, case_id, "spatial_meas", "MEAS")
                wconn.execute(
                    """
                    INSERT INTO spatial_measurements (
                        case_id, measurement_id, measurement_type, plane_revision_id,
                        source_position_revisions_json, nominal_value, unit,
                        uncertainty_json, provenance_json, created_by, created_at
                    ) VALUES (?, ?, 'cross_photo_discrepancy', ?, ?, ?, 'meters', ?, ?, ?, ?)
                    """,
                    (
                        case_id,
                        meas_id,
                        disc.plane_revision_id,
                        json.dumps([pos_a.position_revision_id, pos_b.position_revision_id]),
                        disc.discrepancy_m,
                        json.dumps(uncertainty_dict),
                        json.dumps(provenance),
                        actor,
                        now,
                    ),
                )
            persisted = [m for m in self.repo.list_measurements(case_id) if m.measurement_id == meas_id][0]

        return {
            "discrepancy": disc,
            "persisted_record": persisted,
        }

    def resolve_evidence_export_status(
        self,
        case_id: str,
        evidence_id: str,
        *,
        plane_id: str,
    ) -> AnalyticalSelectionResolution:
        """Resolve analytical observation selection for an evidence item on a plane (S6.5)."""
        self.repo.get_plane(case_id, plane_id)
        conn = self.workspace.db.connect()
        try:
            ev_row = self.repo.resolve_evidence_row(conn, case_id, evidence_id)
            resolved_ev_id = str(ev_row["evidence_id"])
            ev_ref = str(ev_row["ref"])

            pos_rows = conn.execute(
                """
                SELECT pr.position_revision_id, pr.off_plane_flag, pr.in_supported_region
                FROM spatial_position_revisions pr
                JOIN spatial_plane_revisions pl
                  ON pl.case_id = pr.case_id AND pl.plane_revision_id = pr.plane_revision_id
                WHERE pr.case_id = ? AND pr.evidence_id = ? AND pl.plane_id = ?
                ORDER BY pr.rowid ASC
                """,
                (case_id, resolved_ev_id, plane_id),
            ).fetchall()

            eligible_rev_ids: list[str] = []
            for row in pos_rows:
                rev_id = str(row["position_revision_id"])
                if bool(row["off_plane_flag"]) or not bool(row["in_supported_region"]):
                    continue
                if self.repo.evaluate_position_status_conn(conn, case_id, rev_id).is_current:
                    eligible_rev_ids.append(rev_id)

            sel_row = conn.execute(
                "SELECT * FROM spatial_export_selections WHERE case_id = ? AND evidence_id = ?",
                (case_id, resolved_ev_id),
            ).fetchone()
            sel_rev_id: str | None = None
            sel_is_current = False
            sel_plane_id: str | None = None
            if sel_row is not None:
                sel_rev_id = str(sel_row["position_revision_id"])
                sel_plane_id = str(sel_row["plane_id"])
                sel_is_current = self.repo.evaluate_position_status_conn(
                    conn, case_id, sel_rev_id
                ).is_current
        finally:
            self.workspace.db._release_connection(conn)

        return resolve_analytical_selection(
            ev_ref,
            plane_id,
            eligible_revision_ids=eligible_rev_ids,
            explicit_selection_revision_id=sel_rev_id,
            explicit_selection_is_current=sel_is_current,
            explicit_selection_plane_id=sel_plane_id,
        )

    def get_plane_multiphoto_summary(
        self,
        case_id: str,
        plane_id: str,
        *,
        include_uncertainty: bool = False,
        uncertainty_config: UncertaintyConfig | None = None,
    ) -> dict[str, Any]:
        """Summarize calibrated photos, grouped observations, discrepancies, and export statuses on a plane."""
        self.repo.get_plane(case_id, plane_id)
        conn = self.workspace.db.connect()
        try:
            cal_rows = conn.execute(
                """
                SELECT cr.calibration_revision_id, cr.calibration_id, cr.photo_id, cr.plane_revision_id
                FROM spatial_calibration_revisions cr
                JOIN spatial_plane_revisions pl
                  ON pl.case_id = cr.case_id AND pl.plane_revision_id = cr.plane_revision_id
                WHERE cr.case_id = ? AND pl.plane_id = ?
                ORDER BY cr.rowid ASC
                """,
                (case_id, plane_id),
            ).fetchall()
            calibrated_photos: list[dict[str, str]] = []
            for cr in cal_rows:
                cal_rev_id = str(cr["calibration_revision_id"])
                if self.repo.evaluate_calibration_status_conn(conn, case_id, cal_rev_id).is_current:
                    calibrated_photos.append(
                        {
                            "photo_id": str(cr["photo_id"]),
                            "calibration_id": str(cr["calibration_id"]),
                            "calibration_revision_id": cal_rev_id,
                            "plane_revision_id": str(cr["plane_revision_id"]),
                        }
                    )

            pos_rows = conn.execute(
                """
                SELECT pr.position_revision_id, pr.evidence_id, e.ref AS evidence_ref,
                       pr.off_plane_flag, pr.in_supported_region
                FROM spatial_position_revisions pr
                JOIN spatial_plane_revisions pl
                  ON pl.case_id = pr.case_id AND pl.plane_revision_id = pr.plane_revision_id
                JOIN evidence e
                  ON e.case_id = pr.case_id AND e.evidence_id = pr.evidence_id
                WHERE pr.case_id = ? AND pl.plane_id = ?
                ORDER BY pr.rowid ASC
                """,
                (case_id, plane_id),
            ).fetchall()

            obs_by_ev: dict[str, list[tuple[MetricPositionInput, CalibratedPointSpec]]] = {}
            for pr in pos_rows:
                rev_id = str(pr["position_revision_id"])
                if bool(pr["off_plane_flag"]) or not bool(pr["in_supported_region"]):
                    continue
                if not self.repo.evaluate_position_status_conn(conn, case_id, rev_id).is_current:
                    continue
                ev_ref = str(pr["evidence_ref"])
                pos_input, spec = self._build_metric_position_and_spec(conn, case_id, rev_id)
                obs_by_ev.setdefault(ev_ref, []).append((pos_input, spec))
        finally:
            self.workspace.db._release_connection(conn)

        observations_summary: dict[str, list[dict[str, Any]]] = {}
        discrepancies: list[CrossPhotoDiscrepancy] = []
        export_resolutions: dict[str, AnalyticalSelectionResolution] = {}

        for ev_ref, items in obs_by_ev.items():
            observations_summary[ev_ref] = [
                {
                    "position_id": p.position_id,
                    "position_revision_id": p.position_revision_id,
                    "photo_id": p.photo_id,
                    "calibration_id": p.calibration_id,
                    "calibration_revision_id": p.calibration_revision_id,
                    "plane_xy_m": [p.plane_point.x, p.plane_point.y],
                    "unit": p.plane_point.unit,
                }
                for p, _ in items
            ]
            export_resolutions[ev_ref] = self.resolve_evidence_export_status(
                case_id, ev_ref, plane_id=plane_id
            )
            for i in range(len(items)):
                for j in range(i + 1, len(items)):
                    pos_a, spec_a = items[i]
                    pos_b, spec_b = items[j]
                    if pos_a.photo_id == pos_b.photo_id:
                        continue
                    if not evaluate_position_comparability(pos_a, pos_b).comparable:
                        continue
                    discrepancies.append(
                        compute_cross_photo_discrepancy(
                            pos_a,
                            pos_b,
                            spec_a=spec_a if include_uncertainty else None,
                            spec_b=spec_b if include_uncertainty else None,
                            uncertainty_config=uncertainty_config,
                        )
                    )

        return {
            "case_id": case_id,
            "plane_id": plane_id,
            "calibrated_photos": calibrated_photos,
            "observations_by_evidence": observations_summary,
            "cross_photo_discrepancies": discrepancies,
            "export_resolutions": export_resolutions,
        }
