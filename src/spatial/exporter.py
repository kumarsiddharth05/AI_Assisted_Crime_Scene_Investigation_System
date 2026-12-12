"""SQLite-to-Draft-07 analytical spatial export adapter for Module 3 Phase S8.

Enforces single-plane isolation, metric-only export, explicit analytical selection
for multi-photo observations, read-time dependency staleness, and source photo
SHA-256 integrity checks. Never exports homography matrices, masks, or raw MC arrays.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from src.case_context.yolo_store import SQLiteYoloStore
from src.persistence.workspace import InvestigationWorkspace
from src.spatial.service import SpatialMappingService


@dataclass(frozen=True)
class SpatialAnalyticalExport:
    """Compact, Draft-07-compatible spatial export payload for CaseContextPromptBuilder."""

    case_id: str
    selected_plane_id: str | None
    selected_plane_revision_id: str | None
    map_data: dict[str, Any]
    evidence_map_refs: dict[str, str]
    exported_position_revisions: dict[str, str]
    exported_measurement_ids: tuple[str, ...]
    excluded_items: tuple[dict[str, Any], ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["exported_measurement_ids"] = list(self.exported_measurement_ids)
        data["excluded_items"] = list(self.excluded_items)
        data["warnings"] = list(self.warnings)
        return data


def _empty_export(
    case_id: str,
    *,
    selected_plane_id: str | None = None,
    selected_plane_revision_id: str | None = None,
    excluded_items: list[dict[str, Any]] | None = None,
    warnings: list[str] | None = None,
) -> SpatialAnalyticalExport:
    return SpatialAnalyticalExport(
        case_id=case_id,
        selected_plane_id=selected_plane_id,
        selected_plane_revision_id=selected_plane_revision_id,
        map_data={"evidence_positions_summary": []},
        evidence_map_refs={},
        exported_position_revisions={},
        exported_measurement_ids=(),
        excluded_items=tuple(excluded_items or ()),
        warnings=tuple(warnings or ()),
    )


def build_spatial_analytical_export(
    workspace: InvestigationWorkspace,
    case_id: str,
    *,
    plane_id: str | None = None,
) -> SpatialAnalyticalExport:
    """Build a Draft-07-safe single-plane spatial export from SQLite (Phase S8)."""
    sp = SpatialMappingService(workspace)
    yolo_store = SQLiteYoloStore(workspace)
    sp.repo.require_case(case_id)

    excluded: list[dict[str, Any]] = []
    warnings: list[str] = []

    all_planes = sp.repo.list_planes(case_id)
    if not all_planes:
        return _empty_export(case_id)

    # 1. Determine single analytical plane (S8.4 single-plane isolation)
    selected_plane_id: str | None = plane_id
    if selected_plane_id is not None:
        sp.repo.get_plane(case_id, selected_plane_id)
    else:
        # Check active analytical export selections first
        sel_planes: set[str] = set()
        for sel in sp.repo.list_export_selections(case_id):
            if not sp.evaluate_position_status(case_id, sel.position_revision_id).is_current:
                continue
            pl_rec = sp.repo.get_plane(case_id, sel.plane_id)
            pl_revs = sp.repo.list_plane_revisions(case_id, sel.plane_id)
            cur_pl = next((r for r in pl_revs if r.plane_revision_id == pl_rec.current_revision_id), None)
            if cur_pl is not None and cur_pl.calibration_state == "metric_calibrated" and cur_pl.unit == "meters":
                sel_planes.add(sel.plane_id)

        if len(sel_planes) > 1:
            msg = (
                f"Multiple planes have active export selections ({sorted(sel_planes)}); "
                "specify spatial_plane_id explicitly to preserve single-plane isolation."
            )
            warnings.append(msg)
            excluded.append({"reason": "multiple_planes_selected", "plane_ids": sorted(sel_planes)})
            return _empty_export(case_id, excluded_items=excluded, warnings=warnings)
        if len(sel_planes) == 1:
            selected_plane_id = next(iter(sel_planes))
        else:
            # Auto-discover metric planes that actually have >=1 eligible confirmed current position
            metric_planes_with_obs: list[str] = []
            non_metric_planes: list[str] = []
            for pl in all_planes:
                pl_revs = sp.repo.list_plane_revisions(case_id, pl.plane_id)
                cur_pl = next((r for r in pl_revs if r.plane_revision_id == pl.current_revision_id), None)
                if cur_pl is None or cur_pl.status != "confirmed":
                    continue
                if cur_pl.calibration_state != "metric_calibrated" or cur_pl.unit != "meters":
                    non_metric_planes.append(pl.plane_id)
                    continue
                summary = sp.get_plane_multiphoto_summary(case_id, pl.plane_id)
                if summary["observations_by_evidence"]:
                    metric_planes_with_obs.append(pl.plane_id)

            if len(metric_planes_with_obs) > 1:
                msg = (
                    f"Multiple metric-calibrated planes have confirmed positions ({sorted(metric_planes_with_obs)}); "
                    "specify spatial_plane_id explicitly to avoid cross-plane mixing."
                )
                warnings.append(msg)
                excluded.append({"reason": "multiple_metric_planes", "plane_ids": sorted(metric_planes_with_obs)})
                return _empty_export(case_id, excluded_items=excluded, warnings=warnings)
            if len(metric_planes_with_obs) == 1:
                selected_plane_id = metric_planes_with_obs[0]
            else:
                if non_metric_planes:
                    msg = (
                        f"Excluded non-metric plane(s) {non_metric_planes} from analytical export; "
                        "only metric_calibrated planes with confirmed positions are exported."
                    )
                    warnings.append(msg)
                    excluded.append({"reason": "non_metric_calibration", "plane_ids": non_metric_planes})
                return _empty_export(case_id, excluded_items=excluded, warnings=warnings)

    # 2. Validate selected plane is confirmed & metric_calibrated (S8.3)
    plane = sp.repo.get_plane(case_id, selected_plane_id)
    plane_revs = sp.repo.list_plane_revisions(case_id, selected_plane_id)
    plane_rev = next((r for r in plane_revs if r.plane_revision_id == plane.current_revision_id), None)
    if (
        plane_rev is None
        or plane_rev.status != "confirmed"
        or plane_rev.calibration_state != "metric_calibrated"
        or plane_rev.unit != "meters"
        or plane_rev.width_m is None
        or plane_rev.length_m is None
    ):
        msg = (
            f"Plane '{selected_plane_id}' is not confirmed metric_calibrated in meters; "
            "omitting all metric spatial claims from analytical export."
        )
        warnings.append(msg)
        excluded.append({"plane_id": selected_plane_id, "reason": "non_metric_or_unconfirmed_plane"})
        return _empty_export(
            case_id,
            selected_plane_id=selected_plane_id,
            selected_plane_revision_id=plane_rev.plane_revision_id if plane_rev else None,
            excluded_items=excluded,
            warnings=warnings,
        )

    # 3. Per-evidence resolution, dependency staleness & source photo integrity
    cal_rev_cache: dict[str, Any] = {
        r.calibration_revision_id: r
        for c in sp.repo.list_calibrations(case_id)
        for r in sp.repo.list_calibration_revisions(case_id, c.calibration_id)
    }
    pos_rev_cache: dict[str, Any] = {
        r.position_revision_id: r
        for p in sp.repo.list_positions(case_id)
        for r in sp.repo.list_position_revisions(case_id, p.position_id)
    }
    photo_integrity_cache: dict[str, bool] = {}

    evidence_map_refs: dict[str, str] = {}
    exported_position_revisions: dict[str, str] = {}
    xy_optional_list: list[dict[str, Any]] = []
    summary_lines: list[str] = []

    for ev in yolo_store.list_evidence(case_id):
        short_id = ev.ref.split(".", 1)[-1]
        res = sp.resolve_evidence_export_status(case_id, ev.ref, plane_id=selected_plane_id)

        if res.status == "unmapped":
            continue
        if res.status in ("ambiguous_multiple_observations", "selection_stale"):
            warnings.append(res.disclosure)
            excluded.append({"evidence_ref": ev.ref, "reason": res.status, "eligible": list(res.eligible_position_revision_ids)})
            continue

        chosen_rev_id = (
            res.selected_position_revision_id
            if res.status == "selected"
            else res.eligible_position_revision_ids[0]
        )
        assert chosen_rev_id is not None
        pos_rev = pos_rev_cache.get(chosen_rev_id)
        if pos_rev is None:
            continue

        if (
            pos_rev.plane_revision_id != plane_rev.plane_revision_id
            or pos_rev.unit != "meters"
            or not pos_rev.plane_membership_confirmed
            or pos_rev.off_plane_flag
            or not pos_rev.in_supported_region
            or not sp.evaluate_position_status(case_id, chosen_rev_id).is_current
        ):
            excluded.append({"evidence_ref": ev.ref, "position_revision_id": chosen_rev_id, "reason": "stale_or_invalid_position"})
            continue

        short_photo_id = pos_rev.photo_id.split("::", 1)[-1]
        photo_ok = photo_integrity_cache.get(short_photo_id)
        if photo_ok is None:
            try:
                photo_ok = bool(yolo_store.verify_photo_integrity(case_id, short_photo_id))
            except Exception:
                photo_ok = False
            photo_integrity_cache[short_photo_id] = photo_ok
        if not photo_ok:
            msg = f"Excluded {ev.ref}: source photo photos.{short_photo_id} failed SHA-256 integrity check."
            warnings.append(msg)
            excluded.append({"evidence_ref": ev.ref, "photo_id": short_photo_id, "reason": "source_photo_integrity_failed"})
            continue

        cal_rev = cal_rev_cache.get(pos_rev.calibration_revision_id)
        quality_state = cal_rev.quality_state if cal_rev is not None else "unverified"

        map_ref = f"map.{short_id}"
        evidence_map_refs[ev.ref] = map_ref
        exported_position_revisions[ev.ref] = chosen_rev_id
        xy_optional_list.append(
            {
                "ref": map_ref,
                "xy": [float(pos_rev.plane_x), float(pos_rev.plane_y)],
                "unit": "meters",
                "plane_id": selected_plane_id,
                "plane_revision_id": plane_rev.plane_revision_id,
                "calibration_revision_id": pos_rev.calibration_revision_id,
                "position_revision_id": chosen_rev_id,
                "source_photo_ref": f"photos.{short_photo_id}",
            }
        )
        summary_lines.append(
            f"Evidence {short_id} ({ev.label}) is on calibrated metric plane '{plane.name}' "
            f"at ({pos_rev.plane_x:.2f} m, {pos_rev.plane_y:.2f} m) "
            f"[source photos.{short_photo_id}, {pos_rev.calibration_revision_id}, quality: {quality_state}]."
        )

    # 4. Compact current measurements on the exported plane revision & exported positions
    exported_pos_set = set(exported_position_revisions.values())
    exported_measurement_ids: list[str] = []
    for meas in sp.repo.list_measurements(case_id):
        if meas.plane_revision_id != plane_rev.plane_revision_id or meas.unit != "meters":
            continue
        if not set(meas.source_position_revisions).issubset(exported_pos_set):
            continue
        if not sp.evaluate_measurement_status(case_id, meas.measurement_id).is_current:
            continue
        exported_measurement_ids.append(meas.measurement_id)
        unc = meas.uncertainty or {}
        rel_state = unc.get("reliability_state")
        p25 = unc.get("lower_p2_5")
        p975 = unc.get("upper_p97_5")
        interval_txt = ""
        if rel_state not in (None, "unavailable") and isinstance(p25, (int, float)) and isinstance(p975, (int, float)):
            interval_txt = f" (95% MC interval: [{p25:.2f} m, {p975:.2f} m], reliability: {rel_state})"
        summary_lines.append(
            f"Measurement {meas.measurement_id} ({meas.measurement_type}) across "
            f"{', '.join(meas.source_position_revisions)}: {meas.nominal_value:.2f} m{interval_txt}."
        )

    if not xy_optional_list:
        return _empty_export(
            case_id,
            selected_plane_id=selected_plane_id,
            selected_plane_revision_id=plane_rev.plane_revision_id,
            excluded_items=excluded,
            warnings=warnings,
        )

    map_data: dict[str, Any] = {
        "dimensions_m": {"w": float(plane_rev.width_m), "h": float(plane_rev.length_m)},
        "evidence_positions_summary": summary_lines,
        "xy_optional": xy_optional_list,
        "spatial_provenance": {
            "plane_id": selected_plane_id,
            "plane_revision_id": plane_rev.plane_revision_id,
            "unit": "meters",
            "calibration_state": "metric_calibrated",
            "planar_limitation": "2D calibrated planar projection only; off-plane heights and unmodelled lens distortion are excluded.",
        },
    }
    if plane.room and plane.room.strip():
        map_data["room"] = plane.room.strip()

    return SpatialAnalyticalExport(
        case_id=case_id,
        selected_plane_id=selected_plane_id,
        selected_plane_revision_id=plane_rev.plane_revision_id,
        map_data=map_data,
        evidence_map_refs=evidence_map_refs,
        exported_position_revisions=exported_position_revisions,
        exported_measurement_ids=tuple(exported_measurement_ids),
        excluded_items=tuple(excluded),
        warnings=tuple(warnings),
    )
