"""SQLite repository and read-time dependency staleness evaluator for Module 3."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from typing import Any

from src.persistence.assets import compute_sha256_file
from src.persistence.exceptions import AssetIntegrityError, RecordNotFoundError
from src.persistence.workspace import InvestigationWorkspace
from src.spatial.exceptions import (
    RevisionConflictError,
    SpatialIntegrityError,
    SpatialPersistenceError,
)
from src.spatial.models import (
    DependencyStatus,
    SpatialAssetRecord,
    SpatialCalibrationRecord,
    SpatialCalibrationRevision,
    SpatialCheckpointRecord,
    SpatialControlPointRecord,
    SpatialExportSelection,
    SpatialIntegrityDiagnostics,
    SpatialMeasurementRecord,
    SpatialPlaneRecord,
    SpatialPlaneRevision,
    SpatialPositionRecord,
    SpatialPositionRevision,
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SpatialRepository:
    """Single-source-of-truth SQLite repository for Module 3 spatial entities and assets."""

    def __init__(self, workspace: InvestigationWorkspace) -> None:
        self.workspace = workspace

    def require_case(self, case_id: str) -> None:
        try:
            self.workspace.get_case(case_id)
        except RecordNotFoundError as exc:
            raise SpatialPersistenceError(f"Case '{case_id}' not found in workspace.") from exc

    def resolve_photo_row(self, conn: sqlite3.Connection, case_id: str, photo_ref_or_id: str) -> sqlite3.Row:
        scoped = f"{case_id}::{photo_ref_or_id}"
        ref_val = photo_ref_or_id if photo_ref_or_id.startswith("photos.") else f"photos.{photo_ref_or_id}"
        row = conn.execute(
            "SELECT * FROM photos WHERE case_id = ? AND (photo_id = ? OR photo_id = ? OR ref = ?)",
            (case_id, photo_ref_or_id, scoped, ref_val),
        ).fetchone()
        if row is None:
            raise SpatialPersistenceError(f"Photo '{photo_ref_or_id}' not found in case '{case_id}'.")
        return row

    def resolve_evidence_row(self, conn: sqlite3.Connection, case_id: str, ev_ref_or_id: str) -> sqlite3.Row:
        scoped = f"{case_id}::{ev_ref_or_id}"
        ref_val = ev_ref_or_id if ev_ref_or_id.startswith("evidence.") else f"evidence.{ev_ref_or_id}"
        row = conn.execute(
            "SELECT * FROM evidence WHERE case_id = ? AND (evidence_id = ? OR evidence_id = ? OR ref = ?)",
            (case_id, ev_ref_or_id, scoped, ref_val),
        ).fetchone()
        if row is None:
            raise SpatialPersistenceError(f"Evidence '{ev_ref_or_id}' not found in case '{case_id}'.")
        return row

    def cleanup_new_relpaths(self, case_id: str, new_relpaths: list[str]) -> None:
        """Remove ONLY newly created asset files on failure; never delete pre-existing files."""
        for rel in reversed(new_relpaths):
            try:
                target = self.workspace.assets.resolve_asset_path(case_id, rel)
                target.unlink(missing_ok=True)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Row mappers
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_plane(r: sqlite3.Row) -> SpatialPlaneRecord:
        return SpatialPlaneRecord(
            case_id=str(r["case_id"]),
            plane_id=str(r["plane_id"]),
            name=str(r["name"]),
            surface_type=str(r["surface_type"]),
            room=r["room"],
            description=r["description"],
            current_revision_id=r["current_revision_id"],
            created_by=str(r["created_by"]),
            created_at=str(r["created_at"]),
            updated_at=str(r["updated_at"]),
        )

    @staticmethod
    def _row_to_plane_rev(r: sqlite3.Row) -> SpatialPlaneRevision:
        return SpatialPlaneRevision(
            case_id=str(r["case_id"]),
            plane_revision_id=str(r["plane_revision_id"]),
            plane_id=str(r["plane_id"]),
            revision_number=int(r["revision_number"]),
            calibration_state=str(r["calibration_state"]),
            width_m=float(r["width_m"]) if r["width_m"] is not None else None,
            length_m=float(r["length_m"]) if r["length_m"] is not None else None,
            aspect_ratio=float(r["aspect_ratio"]) if r["aspect_ratio"] is not None else None,
            unit=str(r["unit"]),
            origin_description=r["origin_description"],
            axes_description=r["axes_description"],
            assumptions=json.loads(r["assumptions_json"] or "{}"),
            status=str(r["status"]),
            created_by=str(r["created_by"]),
            created_at=str(r["created_at"]),
        )

    @staticmethod
    def _row_to_cal(r: sqlite3.Row) -> SpatialCalibrationRecord:
        return SpatialCalibrationRecord(
            case_id=str(r["case_id"]),
            calibration_id=str(r["calibration_id"]),
            photo_id=str(r["photo_id"]),
            plane_id=str(r["plane_id"]),
            current_revision_id=r["current_revision_id"],
            created_by=str(r["created_by"]),
            created_at=str(r["created_at"]),
            updated_at=str(r["updated_at"]),
        )

    @staticmethod
    def _row_to_cal_rev(r: sqlite3.Row) -> SpatialCalibrationRevision:
        return SpatialCalibrationRevision(
            case_id=str(r["case_id"]),
            calibration_revision_id=str(r["calibration_revision_id"]),
            calibration_id=str(r["calibration_id"]),
            revision_number=int(r["revision_number"]),
            photo_id=str(r["photo_id"]),
            photo_sha256=str(r["photo_sha256"]),
            plane_revision_id=str(r["plane_revision_id"]),
            method=str(r["method"]),
            calibration_state=str(r["calibration_state"]),
            h_img_to_plane=json.loads(r["h_img_to_plane_json"]),
            h_plane_to_img=json.loads(r["h_plane_to_img_json"]),
            diagnostics=json.loads(r["diagnostics_json"] or "{}"),
            quality_state=str(r["quality_state"]),
            confirmation_status=str(r["confirmation_status"]),
            confirmed_by=r["confirmed_by"],
            confirmed_at=r["confirmed_at"],
            created_by=str(r["created_by"]),
            created_at=str(r["created_at"]),
        )

    @staticmethod
    def _row_to_pos(r: sqlite3.Row) -> SpatialPositionRecord:
        return SpatialPositionRecord(
            case_id=str(r["case_id"]),
            position_id=str(r["position_id"]),
            evidence_id=str(r["evidence_id"]),
            photo_id=str(r["photo_id"]),
            calibration_id=str(r["calibration_id"]),
            current_revision_id=r["current_revision_id"],
            created_by=str(r["created_by"]),
            created_at=str(r["created_at"]),
            updated_at=str(r["updated_at"]),
        )

    @staticmethod
    def _row_to_pos_rev(r: sqlite3.Row) -> SpatialPositionRevision:
        return SpatialPositionRevision(
            case_id=str(r["case_id"]),
            position_revision_id=str(r["position_revision_id"]),
            position_id=str(r["position_id"]),
            revision_number=int(r["revision_number"]),
            evidence_id=str(r["evidence_id"]),
            photo_id=str(r["photo_id"]),
            plane_revision_id=str(r["plane_revision_id"]),
            calibration_revision_id=str(r["calibration_revision_id"]),
            det_ref=r["det_ref"],
            image_u=float(r["image_u"]),
            image_v=float(r["image_v"]),
            plane_x=float(r["plane_x"]),
            plane_y=float(r["plane_y"]),
            unit=str(r["unit"]),
            positioning_method=str(r["positioning_method"]),
            plane_membership_confirmed=bool(r["plane_membership_confirmed"]),
            off_plane_flag=bool(r["off_plane_flag"]),
            in_supported_region=bool(r["in_supported_region"]),
            confirmation_status=str(r["confirmation_status"]),
            uncertainty_assumptions=json.loads(r["uncertainty_assumptions_json"] or "{}"),
            notes=r["notes"],
            confirmed_by=r["confirmed_by"],
            confirmed_at=r["confirmed_at"],
            created_by=str(r["created_by"]),
            created_at=str(r["created_at"]),
        )

    @staticmethod
    def _row_to_meas(r: sqlite3.Row) -> SpatialMeasurementRecord:
        return SpatialMeasurementRecord(
            case_id=str(r["case_id"]),
            measurement_id=str(r["measurement_id"]),
            measurement_type=str(r["measurement_type"]),
            plane_revision_id=str(r["plane_revision_id"]),
            source_position_revisions=tuple(json.loads(r["source_position_revisions_json"])),
            nominal_value=float(r["nominal_value"]),
            unit=str(r["unit"]),
            uncertainty=json.loads(r["uncertainty_json"] or "{}"),
            provenance=json.loads(r["provenance_json"] or "{}"),
            created_by=str(r["created_by"]),
            created_at=str(r["created_at"]),
        )

    @staticmethod
    def _row_to_asset(r: sqlite3.Row) -> SpatialAssetRecord:
        return SpatialAssetRecord(
            case_id=str(r["case_id"]),
            asset_id=str(r["asset_id"]),
            asset_type=str(r["asset_type"]),
            source_photo_id=r["source_photo_id"],
            calibration_revision_id=r["calibration_revision_id"],
            position_revision_id=r["position_revision_id"],
            relpath=str(r["relpath"]),
            sha256=str(r["sha256"]),
            size_bytes=int(r["size_bytes"]),
            params=json.loads(r["params_json"] or "{}"),
            created_at=str(r["created_at"]),
        )

    # ------------------------------------------------------------------
    # Read-time dependency staleness evaluators (S3.4)
    # ------------------------------------------------------------------

    def evaluate_calibration_status_conn(
        self, conn: sqlite3.Connection, case_id: str, calibration_revision_id: str
    ) -> DependencyStatus:
        cal_rev_row = conn.execute(
            "SELECT * FROM spatial_calibration_revisions WHERE case_id = ? AND calibration_revision_id = ?",
            (case_id, calibration_revision_id),
        ).fetchone()
        if cal_rev_row is None:
            raise SpatialPersistenceError(
                f"Calibration revision '{calibration_revision_id}' not found in case '{case_id}'."
            )
        reasons: list[str] = []
        if cal_rev_row["confirmation_status"] != "confirmed":
            reasons.append(f"calibration_status_is_{cal_rev_row['confirmation_status']}")

        cal_row = conn.execute(
            "SELECT * FROM spatial_calibrations WHERE case_id = ? AND calibration_id = ?",
            (case_id, cal_rev_row["calibration_id"]),
        ).fetchone()
        if cal_row is None or cal_row["current_revision_id"] != calibration_revision_id:
            reasons.append("superseded_by_newer_calibration_revision")

        plane_rev_row = conn.execute(
            "SELECT * FROM spatial_plane_revisions WHERE case_id = ? AND plane_revision_id = ?",
            (case_id, cal_rev_row["plane_revision_id"]),
        ).fetchone()
        if plane_rev_row is None:
            reasons.append("missing_plane_revision")
        else:
            if plane_rev_row["status"] != "confirmed":
                reasons.append(f"plane_revision_status_is_{plane_rev_row['status']}")
            plane_row = conn.execute(
                "SELECT current_revision_id FROM spatial_planes WHERE case_id = ? AND plane_id = ?",
                (case_id, plane_rev_row["plane_id"]),
            ).fetchone()
            if plane_row is None or plane_row["current_revision_id"] != plane_rev_row["plane_revision_id"]:
                reasons.append("plane_revision_superseded")

        photo_row = conn.execute(
            "SELECT sha256 FROM photos WHERE case_id = ? AND photo_id = ?",
            (case_id, cal_rev_row["photo_id"]),
        ).fetchone()
        if photo_row is None:
            reasons.append("source_photo_missing")
        elif str(photo_row["sha256"]).lower() != str(cal_rev_row["photo_sha256"]).lower():
            reasons.append("source_photo_sha256_changed")

        return DependencyStatus(is_current=len(reasons) == 0, stale_reasons=tuple(reasons))

    def evaluate_position_status_conn(
        self, conn: sqlite3.Connection, case_id: str, position_revision_id: str
    ) -> DependencyStatus:
        pos_rev_row = conn.execute(
            "SELECT * FROM spatial_position_revisions WHERE case_id = ? AND position_revision_id = ?",
            (case_id, position_revision_id),
        ).fetchone()
        if pos_rev_row is None:
            raise SpatialPersistenceError(
                f"Position revision '{position_revision_id}' not found in case '{case_id}'."
            )
        reasons: list[str] = []
        if pos_rev_row["confirmation_status"] != "confirmed":
            reasons.append(f"position_status_is_{pos_rev_row['confirmation_status']}")

        pos_row = conn.execute(
            "SELECT current_revision_id FROM spatial_positions WHERE case_id = ? AND position_id = ?",
            (case_id, pos_rev_row["position_id"]),
        ).fetchone()
        if pos_row is None or pos_row["current_revision_id"] != position_revision_id:
            reasons.append("superseded_by_newer_position_revision")

        if not bool(pos_rev_row["plane_membership_confirmed"]):
            reasons.append("plane_membership_unconfirmed")
        if bool(pos_rev_row["off_plane_flag"]):
            reasons.append("marked_off_plane")

        ev_row = conn.execute(
            "SELECT 1 FROM evidence WHERE case_id = ? AND evidence_id = ?",
            (case_id, pos_rev_row["evidence_id"]),
        ).fetchone()
        if ev_row is None:
            reasons.append("evidence_missing")

        cal_status = self.evaluate_calibration_status_conn(
            conn, case_id, str(pos_rev_row["calibration_revision_id"])
        )
        if not cal_status.is_current:
            reasons.extend(f"calibration:{r}" for r in cal_status.stale_reasons)

        plane_row = conn.execute(
            """
            SELECT p.current_revision_id
            FROM spatial_plane_revisions pr
            JOIN spatial_planes p ON p.case_id = pr.case_id AND p.plane_id = pr.plane_id
            WHERE pr.case_id = ? AND pr.plane_revision_id = ?
            """,
            (case_id, pos_rev_row["plane_revision_id"]),
        ).fetchone()
        if plane_row is None or plane_row["current_revision_id"] != pos_rev_row["plane_revision_id"]:
            reasons.append("position_plane_revision_superseded")

        return DependencyStatus(is_current=len(reasons) == 0, stale_reasons=tuple(dict.fromkeys(reasons)))

    def evaluate_measurement_status_conn(
        self, conn: sqlite3.Connection, case_id: str, measurement_id: str
    ) -> DependencyStatus:
        meas_row = conn.execute(
            "SELECT * FROM spatial_measurements WHERE case_id = ? AND measurement_id = ?",
            (case_id, measurement_id),
        ).fetchone()
        if meas_row is None:
            raise SpatialPersistenceError(f"Measurement '{measurement_id}' not found in case '{case_id}'.")

        reasons: list[str] = []
        src_revs = json.loads(meas_row["source_position_revisions_json"])
        for pos_rev_id in src_revs:
            pos_status = self.evaluate_position_status_conn(conn, case_id, str(pos_rev_id))
            if not pos_status.is_current:
                reasons.extend(f"{pos_rev_id}:{r}" for r in pos_status.stale_reasons)
            pos_rev = conn.execute(
                "SELECT plane_revision_id FROM spatial_position_revisions WHERE case_id = ? AND position_revision_id = ?",
                (case_id, pos_rev_id),
            ).fetchone()
            if pos_rev is not None and pos_rev["plane_revision_id"] != meas_row["plane_revision_id"]:
                reasons.append(f"{pos_rev_id}:plane_revision_mismatch")

        return DependencyStatus(is_current=len(reasons) == 0, stale_reasons=tuple(dict.fromkeys(reasons)))

    def evaluate_calibration_status(self, case_id: str, calibration_revision_id: str) -> DependencyStatus:
        self.require_case(case_id)
        conn = self.workspace.db.connect()
        try:
            return self.evaluate_calibration_status_conn(conn, case_id, calibration_revision_id)
        finally:
            self.workspace.db._release_connection(conn)

    def evaluate_position_status(self, case_id: str, position_revision_id: str) -> DependencyStatus:
        self.require_case(case_id)
        conn = self.workspace.db.connect()
        try:
            return self.evaluate_position_status_conn(conn, case_id, position_revision_id)
        finally:
            self.workspace.db._release_connection(conn)

    def evaluate_measurement_status(self, case_id: str, measurement_id: str) -> DependencyStatus:
        self.require_case(case_id)
        conn = self.workspace.db.connect()
        try:
            return self.evaluate_measurement_status_conn(conn, case_id, measurement_id)
        finally:
            self.workspace.db._release_connection(conn)

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------

    def get_plane(self, case_id: str, plane_id: str) -> SpatialPlaneRecord:
        self.require_case(case_id)
        conn = self.workspace.db.connect()
        try:
            row = conn.execute(
                "SELECT * FROM spatial_planes WHERE case_id = ? AND plane_id = ?", (case_id, plane_id)
            ).fetchone()
            if row is None:
                raise SpatialPersistenceError(f"Plane '{plane_id}' not found in case '{case_id}'.")
            return self._row_to_plane(row)
        finally:
            self.workspace.db._release_connection(conn)

    def list_planes(self, case_id: str) -> list[SpatialPlaneRecord]:
        self.require_case(case_id)
        conn = self.workspace.db.connect()
        try:
            rows = conn.execute(
                "SELECT * FROM spatial_planes WHERE case_id = ? ORDER BY rowid ASC", (case_id,)
            ).fetchall()
            return [self._row_to_plane(r) for r in rows]
        finally:
            self.workspace.db._release_connection(conn)

    def list_plane_revisions(self, case_id: str, plane_id: str) -> list[SpatialPlaneRevision]:
        self.require_case(case_id)
        conn = self.workspace.db.connect()
        try:
            rows = conn.execute(
                "SELECT * FROM spatial_plane_revisions WHERE case_id = ? AND plane_id = ? ORDER BY revision_number ASC",
                (case_id, plane_id),
            ).fetchall()
            return [self._row_to_plane_rev(r) for r in rows]
        finally:
            self.workspace.db._release_connection(conn)

    def get_calibration(self, case_id: str, calibration_id: str) -> SpatialCalibrationRecord:
        self.require_case(case_id)
        conn = self.workspace.db.connect()
        try:
            row = conn.execute(
                "SELECT * FROM spatial_calibrations WHERE case_id = ? AND calibration_id = ?",
                (case_id, calibration_id),
            ).fetchone()
            if row is None:
                raise SpatialPersistenceError(f"Calibration '{calibration_id}' not found in case '{case_id}'.")
            return self._row_to_cal(row)
        finally:
            self.workspace.db._release_connection(conn)

    def list_calibrations(self, case_id: str) -> list[SpatialCalibrationRecord]:
        self.require_case(case_id)
        conn = self.workspace.db.connect()
        try:
            rows = conn.execute(
                "SELECT * FROM spatial_calibrations WHERE case_id = ? ORDER BY rowid ASC", (case_id,)
            ).fetchall()
            return [self._row_to_cal(r) for r in rows]
        finally:
            self.workspace.db._release_connection(conn)

    def list_calibration_revisions(self, case_id: str, calibration_id: str) -> list[SpatialCalibrationRevision]:
        self.require_case(case_id)
        conn = self.workspace.db.connect()
        try:
            rows = conn.execute(
                "SELECT * FROM spatial_calibration_revisions WHERE case_id = ? AND calibration_id = ? ORDER BY revision_number ASC",
                (case_id, calibration_id),
            ).fetchall()
            return [self._row_to_cal_rev(r) for r in rows]
        finally:
            self.workspace.db._release_connection(conn)

    def list_control_points(
        self, case_id: str, calibration_revision_id: str
    ) -> list[SpatialControlPointRecord]:
        self.require_case(case_id)
        conn = self.workspace.db.connect()
        try:
            rows = conn.execute(
                "SELECT * FROM spatial_control_points WHERE case_id = ? AND calibration_revision_id = ? ORDER BY point_index ASC",
                (case_id, calibration_revision_id),
            ).fetchall()
            return [
                SpatialControlPointRecord(
                    case_id=str(r["case_id"]),
                    control_point_id=str(r["control_point_id"]),
                    calibration_revision_id=str(r["calibration_revision_id"]),
                    point_index=int(r["point_index"]),
                    label=str(r["label"]),
                    image_u=float(r["image_u"]),
                    image_v=float(r["image_v"]),
                    plane_x=float(r["plane_x"]),
                    plane_y=float(r["plane_y"]),
                    unit=str(r["unit"]),
                )
                for r in rows
            ]
        finally:
            self.workspace.db._release_connection(conn)

    def list_checkpoints(self, case_id: str, calibration_revision_id: str) -> list[SpatialCheckpointRecord]:
        self.require_case(case_id)
        conn = self.workspace.db.connect()
        try:
            rows = conn.execute(
                "SELECT * FROM spatial_checkpoints WHERE case_id = ? AND calibration_revision_id = ? ORDER BY rowid ASC",
                (case_id, calibration_revision_id),
            ).fetchall()
            return [
                SpatialCheckpointRecord(
                    case_id=str(r["case_id"]),
                    checkpoint_id=str(r["checkpoint_id"]),
                    calibration_revision_id=str(r["calibration_revision_id"]),
                    label=str(r["label"]),
                    image_u=float(r["image_u"]),
                    image_v=float(r["image_v"]),
                    plane_x=float(r["plane_x"]),
                    plane_y=float(r["plane_y"]),
                    unit=str(r["unit"]),
                    residual_error=float(r["residual_error"]),
                    created_by=str(r["created_by"]),
                    created_at=str(r["created_at"]),
                )
                for r in rows
            ]
        finally:
            self.workspace.db._release_connection(conn)

    def get_position(self, case_id: str, position_id: str) -> SpatialPositionRecord:
        self.require_case(case_id)
        conn = self.workspace.db.connect()
        try:
            row = conn.execute(
                "SELECT * FROM spatial_positions WHERE case_id = ? AND position_id = ?",
                (case_id, position_id),
            ).fetchone()
            if row is None:
                raise SpatialPersistenceError(f"Position '{position_id}' not found in case '{case_id}'.")
            return self._row_to_pos(row)
        finally:
            self.workspace.db._release_connection(conn)

    def list_positions(self, case_id: str) -> list[SpatialPositionRecord]:
        self.require_case(case_id)
        conn = self.workspace.db.connect()
        try:
            rows = conn.execute(
                "SELECT * FROM spatial_positions WHERE case_id = ? ORDER BY rowid ASC", (case_id,)
            ).fetchall()
            return [self._row_to_pos(r) for r in rows]
        finally:
            self.workspace.db._release_connection(conn)

    def list_position_revisions(self, case_id: str, position_id: str) -> list[SpatialPositionRevision]:
        self.require_case(case_id)
        conn = self.workspace.db.connect()
        try:
            rows = conn.execute(
                "SELECT * FROM spatial_position_revisions WHERE case_id = ? AND position_id = ? ORDER BY revision_number ASC",
                (case_id, position_id),
            ).fetchall()
            return [self._row_to_pos_rev(r) for r in rows]
        finally:
            self.workspace.db._release_connection(conn)

    def list_measurements(self, case_id: str) -> list[SpatialMeasurementRecord]:
        self.require_case(case_id)
        conn = self.workspace.db.connect()
        try:
            rows = conn.execute(
                "SELECT * FROM spatial_measurements WHERE case_id = ? ORDER BY rowid ASC", (case_id,)
            ).fetchall()
            return [self._row_to_meas(r) for r in rows]
        finally:
            self.workspace.db._release_connection(conn)

    def list_spatial_assets(self, case_id: str) -> list[SpatialAssetRecord]:
        self.require_case(case_id)
        conn = self.workspace.db.connect()
        try:
            rows = conn.execute(
                "SELECT * FROM spatial_assets WHERE case_id = ? ORDER BY rowid ASC", (case_id,)
            ).fetchall()
            return [self._row_to_asset(r) for r in rows]
        finally:
            self.workspace.db._release_connection(conn)

    def list_export_selections(self, case_id: str) -> list[SpatialExportSelection]:
        self.require_case(case_id)
        conn = self.workspace.db.connect()
        try:
            rows = conn.execute(
                "SELECT * FROM spatial_export_selections WHERE case_id = ? ORDER BY rowid ASC", (case_id,)
            ).fetchall()
            return [
                SpatialExportSelection(
                    case_id=str(r["case_id"]),
                    evidence_id=str(r["evidence_id"]),
                    plane_id=str(r["plane_id"]),
                    position_id=str(r["position_id"]),
                    position_revision_id=str(r["position_revision_id"]),
                    selected_by=str(r["selected_by"]),
                    selected_at=str(r["selected_at"]),
                )
                for r in rows
            ]
        finally:
            self.workspace.db._release_connection(conn)

    def diagnose_spatial_integrity(self, case_id: str) -> SpatialIntegrityDiagnostics:
        """Inspect spatial_assets and spatial/ directory for missing, corrupted, or orphan files."""
        self.require_case(case_id)
        assets = self.list_spatial_assets(case_id)
        missing: list[str] = []
        corrupted: list[str] = []
        tracked_rels: set[str] = set()

        for asset in assets:
            tracked_rels.add(asset.relpath)
            target = self.workspace.assets.resolve_asset_path(case_id, asset.relpath)
            if not target.is_file():
                missing.append(asset.relpath)
                continue
            try:
                self.workspace.assets.verify_asset(case_id, asset.relpath, asset.sha256)
            except AssetIntegrityError:
                corrupted.append(asset.relpath)

        case_dir = self.workspace.assets.get_case_dir(case_id)
        spatial_dir = case_dir / "spatial"
        orphans: list[str] = []
        if spatial_dir.is_dir():
            for f in sorted(spatial_dir.rglob("*")):
                if f.is_file():
                    rel = f.relative_to(case_dir).as_posix()
                    if rel not in tracked_rels:
                        orphans.append(rel)

        ok = not missing and not corrupted and not orphans
        return SpatialIntegrityDiagnostics(
            case_id=case_id,
            ok=ok,
            checked_assets=len(assets),
            missing_assets=tuple(missing),
            corrupted_assets=tuple(corrupted),
            orphan_files=tuple(orphans),
        )
