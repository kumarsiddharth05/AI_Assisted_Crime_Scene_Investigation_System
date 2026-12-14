"""Strictly read-only upstream data collector for Module 6 forensic PDF reports."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.case_context.analysis_service import CaseAnalysisService
from src.case_context.service import CaseContextService
from src.case_context.yolo_store import SQLiteYoloStore
from src.persistence import InvestigationWorkspace
from src.reporting.config import ReportConfig
from src.reporting.exceptions import ReportCollectionError
from src.reporting.presentation import (
    format_calibration_method,
    format_calibration_quality,
    format_calibration_state,
    format_context_category,
    format_mc_distribution,
    format_mc_reliability,
    format_residual_metric,
    normalize_evidence_id,
    normalize_photo_id,
)
from src.reporting.models import (
    InvestigationReportData,
    ReportAnalysisFindingItem,
    ReportAnalysisRunItem,
    ReportAssetFailureItem,
    ReportCaseInfo,
    ReportCheckpointItem,
    ReportContextRecordItem,
    ReportDetectionSummary,
    ReportDisclosures,
    ReportEvidenceItem,
    ReportExcludedCounts,
    ReportMetadata,
    ReportNoteItem,
    ReportPhotoItem,
    ReportSpatialCalibrationItem,
    ReportSpatialMeasurementItem,
    ReportSpatialPlaneItem,
    ReportSpatialPositionItem,
    ReportTimelineEventItem,
    ReportTimelineSection,
    ReportUnresolvedItem,
    ReportUnreviewedDetectionItem,
)
from src.spatial.service import SpatialMappingService
from src.timeline.service import TimelineService


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _canonical_sha256(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class ReportDataCollector:
    """Composes all 5 upstream module retrieval APIs strictly read-only."""

    def __init__(self, workspace: InvestigationWorkspace) -> None:
        self.workspace = workspace
        self.ctx_svc = CaseContextService(workspace)
        self.yolo_store = SQLiteYoloStore(workspace)
        self.timeline_svc = TimelineService(workspace)
        self.spatial_svc = SpatialMappingService(workspace)
        self.analysis_svc = CaseAnalysisService(workspace)

    def collect(
        self,
        case_id: str,
        *,
        config: ReportConfig | None = None,
        generated_by: str = "investigator",
        generated_at: str | None = None,
    ) -> InvestigationReportData:
        cfg = config or ReportConfig()
        try:
            case_rec = self.ctx_svc.open_case(case_id)
        except Exception as exc:
            raise ReportCollectionError(f"Failed to load case '{case_id}': {exc}") from exc

        case_info = ReportCaseInfo(
            case_id=case_rec.case_id,
            title=case_rec.title,
            status=case_rec.status,
            description=case_rec.description,
            created_by=case_rec.investigator or "Not recorded",
            created_at=case_rec.created_at,
            updated_at=case_rec.updated_at,
            location=case_rec.location,
            case_type=case_rec.case_type,
        )

        asset_failures: list[ReportAssetFailureItem] = []
        unresolved_items: list[ReportUnresolvedItem] = []
        source_refs: list[str] = []

        # 1. Notes (non-archived, with revision counts)
        note_items: list[ReportNoteItem] = []
        for n in self.ctx_svc.list_notes(case_id, include_archived=False):
            source_refs.append(n.ref)
            revs = self.ctx_svc.list_note_revisions(case_id, n.ref)
            note_items.append(
                ReportNoteItem(
                    ref=n.ref,
                    note_id=n.note_id,
                    title=None,
                    note_type=n.note_type,
                    author=n.author,
                    revision_number=n.current_revision,
                    revision_count=len(revs),
                    content=n.current_content,
                    created_at=n.created_at,
                    updated_at=n.updated_at,
                )
            )

        # 2. Confirmed Context (active only; strictly excludes pending/rejected/stale candidates & inactive records)
        active_ctx = self.ctx_svc.list_context_records(case_id, status="active")
        all_ctx = self.ctx_svc.list_context_records(case_id, status=None)
        ctx_items = []
        for c in active_ctx:
            source_refs.append(c.ref)
            ctx_items.append(
                ReportContextRecordItem(
                    ref=c.ref,
                    record_id=c.record_id,
                    category=c.category,
                    content=c.content,
                    attribution=c.attribution,
                    source_type=c.origin,
                    source_ref=c.source_note_ref or "-",
                    revision_number=c.source_revision or 1,
                    uncertainty_note=None,
                    linked_refs=tuple(r.target_ref for r in c.references),
                    created_by=c.created_by,
                    created_at=c.created_at,
                    source_excerpt=c.source_excerpt,
                )
            )
            if c.category in ("uncertainty", "clarification_requirement"):
                unresolved_items.append(
                    ReportUnresolvedItem(
                        source=f"Case Context — {format_context_category(c.category)}",
                        ref=c.ref,
                        description=c.content,
                    )
                )

        # Pure read-only count of extraction candidate statuses (never mutates stale flags)
        pending_cand = 0
        rejected_cand = 0
        stale_cand = 0
        conn_ro = self.workspace.db.connect()
        try:
            has_c3_table = conn_ro.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'c3_extraction_candidates'"
            ).fetchone()
            if has_c3_table is not None:
                stale_target_ids = {
                    str(r["target_id"])
                    for r in conn_ro.execute(
                        "SELECT target_id FROM case_context_stale_links WHERE case_id = ? AND target_table = 'extraction_candidates'",
                        (case_id,),
                    ).fetchall()
                }
                cand_rows = conn_ro.execute(
                    "SELECT candidate_id, review_status FROM c3_extraction_candidates WHERE case_id = ?",
                    (case_id,),
                ).fetchall()
                for r in cand_rows:
                    cid = str(r["candidate_id"])
                    st = str(r["review_status"])
                    if cid in stale_target_ids or st == "stale":
                        stale_cand += 1
                    elif st == "pending":
                        pending_cand += 1
                    elif st == "rejected":
                        rejected_cand += 1
        finally:
            self.workspace.db._release_connection(conn_ro)

        # 3. Photographs, Detection Summaries & Confirmed Evidence
        photos = self.yolo_store.list_photos(case_id)
        runs = self.yolo_store.list_detection_runs(case_id)
        all_candidates = self.yolo_store.list_candidates(case_id)
        cand_by_ref = {c.ref: c for c in all_candidates}
        evidence_list = self.yolo_store.list_evidence(case_id)

        latest_run_by_photo: dict[str, Any] = {}
        for run in runs:
            latest_run_by_photo[run.photo_id] = run

        photo_items: list[ReportPhotoItem] = []
        det_summaries: list[ReportDetectionSummary] = []
        unreviewed_list: list[ReportUnreviewedDetectionItem] = []
        total_unreviewed_dets = 0
        total_dismissed_dets = 0

        for ph in photos:
            source_refs.append(ph.ref)
            integrity_ok = bool(self.yolo_store.verify_photo_integrity(case_id, ph.photo_id))
            if not integrity_ok:
                asset_failures.append(
                    ReportAssetFailureItem(
                        asset_type="photo",
                        asset_id=ph.photo_id,
                        relpath=ph.original_path,
                        error="Source photograph missing or SHA-256 mismatch.",
                    )
                )
            lrun = latest_run_by_photo.get(ph.photo_id)
            exif_ori = ph.exif_orientation or 1
            disp_w, disp_h = (ph.height, ph.width) if exif_ori in (5, 6, 7, 8) else (ph.width, ph.height)
            photo_items.append(
                ReportPhotoItem(
                    ref=ph.ref,
                    photo_id=ph.photo_id,
                    filename=ph.source_filename or Path(ph.original_path).name,
                    room=ph.room,
                    width=ph.width,
                    height=ph.height,
                    exif_orientation=exif_ori,
                    sha256=ph.sha256,
                    integrity_ok=integrity_ok,
                    original_relpath=ph.original_path,
                    preview_relpath=lrun.preview_path if lrun else None,
                    captured_at=ph.ingested_at,
                    display_width=disp_w,
                    display_height=disp_h,
                )
            )
            ph_cands = [c for c in all_candidates if c.photo_id == ph.photo_id]
            conf_cnt = sum(1 for c in ph_cands if c.disposition == "confirmed")
            unrev_cnt = sum(1 for c in ph_cands if c.disposition == "unreviewed")
            dism_cnt = sum(1 for c in ph_cands if c.disposition == "dismissed")
            total_unreviewed_dets += unrev_cnt
            total_dismissed_dets += dism_cnt
            if cfg.include_unreviewed_detections_appendix:
                for c in ph_cands:
                    if c.disposition in ("unreviewed", "dismissed"):
                        unreviewed_list.append(
                            ReportUnreviewedDetectionItem(
                                det_ref=c.ref,
                                photo_id=c.photo_id,
                                label=c.display_label or c.class_name,
                                confidence=float(c.confidence),
                                disposition=c.disposition,
                                dismissal_reason=c.dismissal_reason,
                            )
                        )
            det_summaries.append(
                ReportDetectionSummary(
                    photo_id=ph.photo_id,
                    total_candidates=len(ph_cands),
                    confirmed_count=conf_cnt,
                    unreviewed_count=unrev_cnt,
                    dismissed_count=dism_cnt,
                    latest_run_id=lrun.run_id if lrun else None,
                    latest_backend=lrun.model_name if lrun else None,
                    latest_preview_relpath=lrun.preview_path if lrun else None,
                )
            )

        # Pre-load spatial planes & confirmed current positions so evidence items link deterministically
        planes = self.spatial_svc.repo.list_planes(case_id)
        plane_items: list[ReportSpatialPlaneItem] = []
        plane_name_by_rev: dict[str, str] = {}
        plane_cal_state_by_rev: dict[str, str] = {}
        for pl in planes:
            source_refs.append(pl.plane_id)
            revs = self.spatial_svc.repo.list_plane_revisions(case_id, pl.plane_id)
            cur = next((r for r in revs if r.plane_revision_id == pl.current_revision_id), revs[-1] if revs else None)
            if cur is not None:
                plane_name_by_rev[cur.plane_revision_id] = pl.name
                plane_cal_state_by_rev[cur.plane_revision_id] = cur.calibration_state
                plane_items.append(
                    ReportSpatialPlaneItem(
                        plane_id=pl.plane_id,
                        current_revision_id=pl.current_revision_id,
                        name=pl.name,
                        surface_type=pl.surface_type,
                        room=pl.room,
                        calibration_state=cur.calibration_state,
                        width_m=cur.width_m,
                        length_m=cur.length_m,
                        aspect_ratio=cur.aspect_ratio,
                        unit=cur.unit,
                        status=cur.status,
                        origin_description=cur.origin_description,
                        axes_description=cur.axes_description,
                    )
                )

        export_sels = {s.position_revision_id for s in self.spatial_svc.repo.list_export_selections(case_id)}
        all_spatial_positions = self.spatial_svc.repo.list_positions(case_id)
        pos_items: list[ReportSpatialPositionItem] = []
        excluded_pos_count = 0
        mapped_positions_by_ev: dict[str, list[ReportSpatialPositionItem]] = {}
        for pos in all_spatial_positions:
            if not pos.current_revision_id:
                excluded_pos_count += 1
                continue
            revs = self.spatial_svc.repo.list_position_revisions(case_id, pos.position_id)
            cur = next((r for r in revs if r.position_revision_id == pos.current_revision_id), None)
            if cur is None:
                excluded_pos_count += 1
                continue
            st = self.spatial_svc.evaluate_position_status(case_id, cur.position_revision_id)
            try:
                norm_ev_id = normalize_evidence_id(cur.evidence_id, case_id)
                norm_photo_id = normalize_photo_id(cur.photo_id, case_id)
            except ValueError as exc:
                raise ReportCollectionError(str(exc)) from exc
            if cur.confirmation_status == "confirmed" and st.is_current and not cur.off_plane_flag:
                source_refs.append(cur.position_revision_id)
                pos_item = ReportSpatialPositionItem(
                    position_id=pos.position_id,
                    position_revision_id=cur.position_revision_id,
                    evidence_id=norm_ev_id,
                    photo_id=norm_photo_id,
                    plane_revision_id=cur.plane_revision_id,
                    calibration_revision_id=cur.calibration_revision_id,
                    plane_x=cur.plane_x,
                    plane_y=cur.plane_y,
                    unit=cur.unit,
                    positioning_method=cur.positioning_method,
                    selected_for_export=(cur.position_revision_id in export_sels),
                    confirmed_by=cur.confirmed_by,
                    confirmed_at=cur.confirmed_at,
                    raw_evidence_id=cur.evidence_id,
                    raw_photo_id=cur.photo_id,
                )
                pos_items.append(pos_item)
                mapped_positions_by_ev.setdefault(norm_ev_id, []).append(pos_item)
            else:
                excluded_pos_count += 1
                if cur.off_plane_flag:
                    unresolved_items.append(
                        ReportUnresolvedItem(
                            source="Spatial Off-Plane Exclusion",
                            ref=cur.position_revision_id,
                            description=f"{norm_ev_id} marked off-plane ({cur.notes or 'no reason recorded'}).",
                        )
                    )

        evidence_items: list[ReportEvidenceItem] = []
        for ev in evidence_list:
            source_refs.append(ev.ref)
            det_ref = ev.det_refs[0] if ev.det_refs else None
            det_cand = cand_by_ref.get(det_ref) if det_ref else None
            if det_cand is not None:
                mask_ok = self.yolo_store.verify_candidate_mask_integrity(case_id, det_cand.ref)
                if mask_ok is False:
                    asset_failures.append(
                        ReportAssetFailureItem(
                            asset_type="mask",
                            asset_id=det_cand.det_id,
                            relpath=det_cand.ref,
                            error="Stored SAM 3 .npz mask failed SHA-256 verification.",
                        )
                    )
            norm_ev_id = normalize_evidence_id(ev.evidence_id, case_id)
            ev_positions = mapped_positions_by_ev.get(norm_ev_id, [])
            chosen_pos = next((p for p in ev_positions if p.selected_for_export), ev_positions[0] if ev_positions else None)
            is_mapped = chosen_pos is not None
            evidence_items.append(
                ReportEvidenceItem(
                    ref=ev.ref,
                    evidence_id=ev.evidence_id,
                    label=ev.label,
                    description=ev.description,
                    origin=ev.creation_source,
                    confirmation_status="confirmed",
                    source_detection_ref=det_ref,
                    photo_refs=tuple(ev.photo_refs),
                    confirmed_by=ev.created_by,
                    confirmed_at=ev.created_at,
                    bbox_xyxy=tuple(float(v) for v in det_cand.bbox_xyxy) if det_cand is not None else None,
                    detection_confidence=float(det_cand.confidence) if det_cand is not None else None,
                    model_label=(det_cand.display_label or det_cand.class_name) if det_cand is not None else None,
                    map_ref=f"map.{norm_ev_id}" if is_mapped else None,
                    spatial_position_ref=chosen_pos.position_revision_id if chosen_pos else None,
                    spatial_coordinates=(chosen_pos.plane_x, chosen_pos.plane_y) if chosen_pos else None,
                    spatial_unit=chosen_pos.unit if chosen_pos else None,
                    spatial_plane_name=plane_name_by_rev.get(chosen_pos.plane_revision_id) if chosen_pos else None,
                    spatial_calibration_state=plane_cal_state_by_rev.get(chosen_pos.plane_revision_id) if chosen_pos else None,
                    spatial_selected_for_export=chosen_pos.selected_for_export if chosen_pos else False,
                )
            )
            if not is_mapped:
                unresolved_items.append(
                    ReportUnresolvedItem(
                        source="Unmapped Confirmed Evidence",
                        ref=ev.ref,
                        description=f"{norm_ev_id} ({ev.label}) has no confirmed on-plane spatial position.",
                    )
                )

        # 4. Deterministic Timeline
        tl_view = self.timeline_svc.get_timeline(case_id)

        def _to_tl_item(ev: Any, *, unresolved: bool = False) -> ReportTimelineEventItem:
            norm_time = ev.normalized_start
            if ev.normalized_start and ev.normalized_end and ev.normalized_end != ev.normalized_start:
                norm_time = f"{ev.normalized_start} -> {ev.normalized_end}"
            prec = str(ev.temporal_precision)
            return ReportTimelineEventItem(
                ref=ev.ref,
                event_id=ev.event_id,
                description=ev.description,
                original_expression=ev.original_expression,
                normalized_time=norm_time,
                time_precision=prec,
                sort_key=ev.sort_key,
                is_approximate=(prec == "approximate"),
                is_interval=(prec == "interval" or (ev.normalized_end is not None and ev.normalized_end != ev.normalized_start)),
                is_unresolved=(unresolved or prec in ("relative", "unknown") or ev.sort_key is None),
                source_ref=ev.source_ref,
                attribution=ev.attribution,
                evidence_refs=tuple(ev.evidence_refs),
                status=ev.status,
            )

        ordered_tl = tuple(_to_tl_item(e, unresolved=False) for e in tl_view.ordered_events)
        unresolved_tl = tuple(_to_tl_item(e, unresolved=True) for e in tl_view.unresolved_events)
        for e in ordered_tl:
            source_refs.append(e.ref)
        for e in unresolved_tl:
            source_refs.append(e.ref)
            unresolved_items.append(
                ReportUnresolvedItem(
                    source="Timeline (Unresolved Time)",
                    ref=e.ref,
                    description=f"{e.description} (Original time expression: {e.original_expression})",
                )
            )

        timeline_sec = ReportTimelineSection(
            ordered_events=ordered_tl,
            unresolved_events=unresolved_tl,
            overlapping_pairs=tuple(tl_view.overlapping_pairs),
            stale_count=len(tl_view.stale_events),
            superseded_count=len(tl_view.superseded_events),
        )

        # 5. Spatial Mapping (all planes kept separate; current confirmed only for main sections)
        assets = self.spatial_svc.repo.list_spatial_assets(case_id)
        asset_by_cal_rev = {
            a.calibration_revision_id: a
            for a in assets
            if a.asset_type == "rectified" and a.calibration_revision_id
        }
        cal_items: list[ReportSpatialCalibrationItem] = []
        for cal in self.spatial_svc.repo.list_calibrations(case_id):
            if not cal.current_revision_id:
                continue
            revs = self.spatial_svc.repo.list_calibration_revisions(case_id, cal.calibration_id)
            cur = next((r for r in revs if r.calibration_revision_id == cal.current_revision_id), None)
            if cur is None:
                continue
            source_refs.append(cur.calibration_revision_id)
            st = self.spatial_svc.evaluate_calibration_status(case_id, cur.calibration_revision_id)
            cps = self.spatial_svc.repo.list_checkpoints(case_id, cur.calibration_revision_id)
            cp_items = tuple(
                ReportCheckpointItem(
                    checkpoint_id=cp.checkpoint_id,
                    label=cp.label,
                    residual_error=float(cp.residual_error),
                    unit=cp.unit,
                )
                for cp in cps
            )
            cp_summary = cur.diagnostics.get("checkpoint_evaluation") or {}
            fit_summary = cur.diagnostics.get("fitting_residuals") or {}
            cp_rmse = cp_summary.get("rmse")
            if cp_rmse is None:
                cp_rmse = cp_summary.get("checkpoint_rmse")
            if cp_rmse is None and cp_items:
                cp_rmse = math.sqrt(sum(c.residual_error ** 2 for c in cp_items) / len(cp_items))
            cp_max_err = cp_summary.get("max_error")
            if cp_max_err is None and cp_items:
                cp_max_err = max(c.residual_error for c in cp_items)
            cp_mean_err = cp_summary.get("mean_error")
            if cp_mean_err is None and cp_items:
                cp_mean_err = sum(c.residual_error for c in cp_items) / len(cp_items)
            try:
                norm_cal_photo = normalize_photo_id(cal.photo_id, case_id)
            except ValueError as exc:
                raise ReportCollectionError(str(exc)) from exc
            rect_asset = asset_by_cal_rev.get(cur.calibration_revision_id)
            rect_ok: bool | None = None
            if rect_asset is not None:
                try:
                    self.workspace.assets.verify_asset(case_id, rect_asset.relpath, rect_asset.sha256)
                    rect_ok = True
                except Exception as exc:
                    rect_ok = False
                    asset_failures.append(
                        ReportAssetFailureItem(
                            asset_type="spatial_rectified",
                            asset_id=rect_asset.asset_id,
                            relpath=rect_asset.relpath,
                            error=f"Rectified spatial map missing or SHA-256 mismatch: {exc}",
                        )
                    )
            cal_items.append(
                ReportSpatialCalibrationItem(
                    calibration_id=cal.calibration_id,
                    calibration_revision_id=cur.calibration_revision_id,
                    plane_id=cal.plane_id,
                    plane_revision_id=cur.plane_revision_id,
                    photo_id=norm_cal_photo,
                    method=cur.method,
                    calibration_state=cur.calibration_state,
                    quality_state=cur.quality_state,
                    checkpoint_count=len(cps),
                    checkpoint_rmse=float(cp_rmse) if cp_rmse is not None else None,
                    normalized_condition_number=cur.diagnostics.get("normalized_condition_number"),
                    denominator_ratio=cur.diagnostics.get("denominator_ratio"),
                    rectified_asset_relpath=rect_asset.relpath if rect_asset else None,
                    rectified_asset_sha256=rect_asset.sha256 if rect_asset else None,
                    is_current=st.is_current,
                    stale_reasons=st.stale_reasons,
                    checkpoints=cp_items,
                    checkpoint_mean_err=float(cp_mean_err) if cp_mean_err is not None else None,
                    checkpoint_max_err=float(cp_max_err) if cp_max_err is not None else None,
                    rectified_asset_ok=rect_ok,
                    checkpoint_evaluation_established=bool(cp_summary.get("independent_accuracy_established", False)),
                    fitting_rmse=float(fit_summary["rmse"]) if fit_summary.get("rmse") is not None else None,
                )
            )

        meas_items: list[ReportSpatialMeasurementItem] = []
        excluded_meas_count = 0
        for m in self.spatial_svc.repo.list_measurements(case_id):
            st = self.spatial_svc.evaluate_measurement_status(case_id, m.measurement_id)
            if not st.is_current:
                excluded_meas_count += 1
                continue
            source_refs.append(m.measurement_id)
            unc = m.uncertainty or {}
            prov = m.provenance or {}
            meas_items.append(
                ReportSpatialMeasurementItem(
                    measurement_id=m.measurement_id,
                    measurement_type=m.measurement_type,
                    plane_revision_id=m.plane_revision_id,
                    source_position_revisions=tuple(m.source_position_revisions),
                    nominal_value=m.nominal_value,
                    unit=m.unit,
                    axis_direction_label=prov.get("axis_direction_label"),
                    mc_lower_p2_5=unc.get("lower_p2_5"),
                    mc_upper_p97_5=unc.get("upper_p97_5"),
                    mc_reliability_state=unc.get("reliability_state"),
                    mc_error_model=dict(unc.get("error_model") or {}),
                    limitations=tuple(prov.get("limitations") or unc.get("limitations") or ()),
                    mc_valid_samples=unc.get("valid_samples"),
                    mc_total_samples=unc.get("total_samples"),
                )
            )

        # 6. Persisted Analysis Runs
        all_runs = self.analysis_svc.list_analysis_runs(case_id)
        selected_set = set(cfg.selected_analysis_ids)
        included_runs: list[ReportAnalysisRunItem] = []
        excluded_hist_count = 0
        for r in all_runs:
            if selected_set:
                include_run = r.analysis_id in selected_set
            elif cfg.include_historical_analyses:
                include_run = True
            else:
                include_run = bool(r.is_current_state)
            if not include_run:
                excluded_hist_count += 1
                continue
            source_refs.append(r.analysis_id)
            included_runs.append(
                ReportAnalysisRunItem(
                    analysis_id=r.analysis_id,
                    provider=r.provider,
                    model=r.model,
                    requested_category=r.requested_category,
                    status=r.status,
                    result_state=r.result_state,
                    is_current_state=r.is_current_state,
                    is_historical=not bool(r.is_current_state),
                    context_sha256=r.context_sha256,
                    created_at=r.created_at,
                    tier_a_flags=tuple(r.tier_a_flags),
                    findings=tuple(
                        ReportAnalysisFindingItem(
                            finding_id=f.finding_id,
                            category=f.category,
                            title=str(f.raw_finding.get("title") or f.category),
                            description=f.description,
                            confidence=str(f.raw_finding.get("confidence") or f.severity),
                            severity=f.severity,
                            refs=tuple(f.evidence_refs),
                        )
                        for f in r.findings
                    ),
                )
            )

        # 7. Dynamic Disclosures & Missing-Section Notices (Refinement #4)
        cal_disclosures: list[str] = []
        for cal_item in cal_items:
            rmse_txt = format_residual_metric(cal_item.checkpoint_rmse)
            cal_disclosures.append(
                f"{cal_item.calibration_revision_id} ({format_calibration_method(cal_item.method)}, "
                f"{format_calibration_state(cal_item.calibration_state)}): "
                f"{format_calibration_quality(cal_item.quality_state)}; "
                f"{cal_item.checkpoint_count} independent checkpoint(s); checkpoint RMSE {rmse_txt}"
                + (" [Superseded / Stale]" if not cal_item.is_current else "")
            )
        if not cal_items:
            cal_disclosures.append("No confirmed spatial calibrations recorded for this case.")

        unc_disclosures: list[str] = []
        for m_item in meas_items:
            em = m_item.mc_error_model
            dist_lbl = format_mc_distribution(em.get("distribution"))
            click_err = em.get("click_error_px", "n/a")
            dim_exact = em.get("dimensions_assumed_exact")
            dim_txt = (
                "plane reference dimensions assumed exact"
                if dim_exact is True
                else ("plane reference dimensions include uncertainty" if dim_exact is False else "plane dimension assumption unspecified")
            )
            unc_disclosures.append(
                f"{m_item.measurement_id}: Simulated Monte Carlo uncertainty ({format_mc_reliability(m_item.mc_reliability_state)}; "
                f"{m_item.mc_valid_samples}/{m_item.mc_total_samples} valid samples; "
                f"{dist_lbl} ±{click_err} px click error; {dim_txt}). "
                "Simulated intervals reflect modelled click/corner perturbation, not physically tape-measured accuracy."
            )
            for lim in m_item.limitations:
                if lim not in unc_disclosures:
                    unc_disclosures.append(lim)
        if not meas_items:
            unc_disclosures.append("No active spatial measurements recorded for this case.")

        missing_notices: list[str] = []
        if not photo_items:
            missing_notices.append("Photographs & visual detections: none recorded.")
        if not evidence_items:
            missing_notices.append("Confirmed evidence inventory: none recorded.")
        if not timeline_sec.ordered_events and not timeline_sec.unresolved_events:
            missing_notices.append("Timeline events: none recorded.")
        if not plane_items:
            missing_notices.append("Spatial mapping: no planes calibrated or mapped.")
        if not included_runs:
            missing_notices.append("Analytical findings: no persisted analysis runs included.")

        disclosures = ReportDisclosures(
            ai_assistance_notice=(
                "AI-Assisted Investigation Report: AI-assisted context extraction, visual detection "
                "candidates, and Tier B analytical hypotheses are strictly advisory aids. Investigator-"
                "confirmed records remain authoritative, and no module determines guilt, intent, or legal responsibility."
            ),
            authority_separation_notice=(
                "Authority Separation: Pending/rejected/stale extraction candidates and unreviewed/dismissed "
                "visual detections are excluded from confirmed evidence and narrative synthesis."
            ),
            spatial_calibration_disclosures=tuple(cal_disclosures),
            spatial_uncertainty_disclosures=tuple(unc_disclosures),
            physical_validation_status=(
                "Module 3 Planar Spatial Mapping is verified on synthetic pinhole & browser benchmarks; "
                "Phase S10 physical tape-measured mock-scene validation remains pending."
            ),
            missing_or_incomplete_sections=tuple(missing_notices),
        )

        excluded_counts = ReportExcludedCounts(
            pending_extraction_candidates=pending_cand,
            rejected_extraction_candidates=rejected_cand,
            stale_extraction_candidates=stale_cand,
            superseded_or_withdrawn_context_records=max(0, len(all_ctx) - len(active_ctx)),
            unreviewed_detections=total_unreviewed_dets,
            dismissed_detections=total_dismissed_dets,
            stale_or_unconfirmed_spatial_positions=excluded_pos_count,
            stale_spatial_measurements=excluded_meas_count,
            historical_analysis_runs_excluded=excluded_hist_count,
        )

        metadata = ReportMetadata(
            template_version=cfg.template_version,
            generated_at=generated_at or _utc_now_iso(),
            generated_by=generated_by,
            page_size=cfg.page_size,
            notice_banner="AI-Assisted Investigation Report",
            include_historical_analyses=cfg.include_historical_analyses,
            include_unreviewed_detections_appendix=cfg.include_unreviewed_detections_appendix,
            detail_card_threshold=cfg.detail_card_threshold,
            max_figure_width_px=cfg.max_figure_width_px,
        )

        fingerprint_payload = {
            "case_info": case_info.to_dict(),
            "notes": [n.to_dict() for n in note_items],
            "confirmed_context": [c.to_dict() for c in ctx_items],
            "excluded_counts": excluded_counts.to_dict(),
            "photographs": [p.to_dict() for p in photo_items],
            "detection_summaries": [d.to_dict() for d in det_summaries],
            "confirmed_evidence": [e.to_dict() for e in evidence_items],
            "timeline": timeline_sec.to_dict(),
            "spatial_planes": [pl.to_dict() for pl in plane_items],
            "spatial_calibrations": [cal.to_dict() for cal in cal_items],
            "spatial_positions": [pos.to_dict() for pos in pos_items],
            "spatial_measurements": [m.to_dict() for m in meas_items],
            "analysis_runs": [a.to_dict() for a in included_runs],
            "disclosures": disclosures.to_dict(),
            "asset_failures": [f.to_dict() for f in asset_failures],
            "unresolved_items": [u.to_dict() for u in unresolved_items],
            "template_version": cfg.template_version,
            "page_size": cfg.page_size,
        }
        fingerprint = _canonical_sha256(fingerprint_payload)

        return InvestigationReportData(
            case_info=case_info,
            metadata=metadata,
            notes=tuple(note_items),
            confirmed_context=tuple(ctx_items),
            excluded_counts=excluded_counts,
            photographs=tuple(photo_items),
            detection_summaries=tuple(det_summaries),
            confirmed_evidence=tuple(evidence_items),
            timeline=timeline_sec,
            spatial_planes=tuple(plane_items),
            spatial_calibrations=tuple(cal_items),
            spatial_positions=tuple(pos_items),
            spatial_measurements=tuple(meas_items),
            analysis_runs=tuple(included_runs),
            disclosures=disclosures,
            source_fingerprint_sha256=fingerprint,
            unreviewed_detections=tuple(unreviewed_list),
            asset_failures=tuple(asset_failures),
            unresolved_items=tuple(unresolved_items),
            source_ref_manifest=tuple(dict.fromkeys(source_refs)),
        )
