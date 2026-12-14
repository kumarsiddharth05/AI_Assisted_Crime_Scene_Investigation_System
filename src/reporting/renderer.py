"""Full 10-section ReportLab Platypus PDF renderer for Module 6."""

from __future__ import annotations

import hashlib
import io
import time
from collections import defaultdict
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas as rl_canvas
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Flowable, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table

from src.case_context.yolo_store import SQLiteYoloStore
from src.persistence import InvestigationWorkspace
from src.reporting.config import ReportConfig
from src.reporting.exceptions import ReportRenderError
from src.reporting.models import InvestigationReportData, RenderedPdfResult
from src.reporting.presentation import (
    format_analysis_provider,
    format_analysis_result_state,
    format_calibration_method,
    format_calibration_quality,
    format_case_status,
    format_context_category,
    format_context_origin,
    format_evidence_origin,
    format_exif_orientation,
    format_mc_distribution,
    format_mc_reliability,
    format_metric_value,
    format_note_type,
    format_positioning_method,
    format_residual_metric,
    format_time_precision,
    short_ref,
)
from src.reporting.styles import ReportStyles, build_report_styles, resolve_page_size, standard_table_style
from src.reporting.visuals import (
    PreparedImage,
    extract_evidence_crop,
    prepare_report_image_bytes,
    render_annotated_spatial_map,
    render_confirmed_evidence_overlay,
)


def _esc(text: Any) -> str:
    if text is None:
        return "Not recorded"
    return escape(str(text))


class _SectionBookmark(Flowable):
    """Zero-height flowable adding a clickable PDF outline bookmark."""

    def __init__(self, key: str, title: str) -> None:
        super().__init__()
        self.key = key
        self.title = title

    def wrap(self, availWidth: float, availHeight: float) -> tuple[float, float]:
        return (0.0, 0.0)

    def draw(self) -> None:
        self.canv.bookmarkPage(self.key)
        self.canv.addOutlineEntry(self.title, self.key, level=0, closed=False)


class _NumberedCanvas(rl_canvas.Canvas):
    """Two-pass canvas recording exact total page count for running header and 'Page X of Y' footer."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._footer_case_id = str(kwargs.pop("footer_case_id", ""))
        self._report_ref = str(kwargs.pop("report_ref", "Preview"))
        self._font_name = str(kwargs.pop("footer_font", "Helvetica"))
        super().__init__(*args, **kwargs)
        self._saved_page_states: list[dict[str, Any]] = []

    def showPage(self) -> None:
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        total = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_chrome(total)
            super().showPage()
        super().save()

    def _draw_chrome(self, total_pages: int) -> None:
        width, height = self._pagesize
        self.saveState()
        self.setFont(self._font_name, 8)
        self.setFillColor(colors.HexColor("#475569"))
        self.drawString(18 * mm, height - 11 * mm, f"Case {self._footer_case_id} | {self._report_ref}")
        self.drawString(18 * mm, 11 * mm, "AI-Assisted Investigation Report")
        self.drawRightString(width - 18 * mm, 11 * mm, f"Page {self._pageNumber} of {total_pages}")
        self.restoreState()


def _rl_image_from_prepared(prep: PreparedImage, *, max_w_pt: float, max_h_pt: float) -> RLImage:
    w_px = max(1, prep.display_width)
    h_px = max(1, prep.display_height)
    scale = min(max_w_pt / float(w_px), max_h_pt / float(h_px))
    w_pt = float(w_px) * scale
    h_pt = float(h_px) * scale
    return RLImage(io.BytesIO(prep.image_bytes), width=w_pt, height=h_pt)


def _make_table(rows: list[list[Any]], col_widths: list[float], st: ReportStyles) -> Table:
    tbl = Table(rows, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(standard_table_style(st.bold_font, zebra=True))
    return tbl


def render_report_pdf(
    data: InvestigationReportData,
    *,
    workspace: InvestigationWorkspace | None = None,
    config: ReportConfig | None = None,
) -> RenderedPdfResult:
    """Render an InvestigationReportData snapshot into a complete 10-section multi-page PDF."""
    t0 = time.perf_counter()
    cfg = config or ReportConfig(
        page_size=data.metadata.page_size,  # type: ignore[arg-type]
        include_historical_analyses=data.metadata.include_historical_analyses,
        include_unreviewed_detections_appendix=data.metadata.include_unreviewed_detections_appendix,
        detail_card_threshold=data.metadata.detail_card_threshold,
        max_figure_width_px=data.metadata.max_figure_width_px,
    )
    st = build_report_styles(cfg.page_size)
    pagesize = resolve_page_size(cfg.page_size)
    cw = st.content_width_pt

    yolo_store = SQLiteYoloStore(workspace) if workspace is not None else None
    case_id = data.case_info.case_id
    embedded_images = 0

    def _resolve_photo_path(relpath: str) -> Path | None:
        if workspace is None:
            return None
        try:
            p = workspace.assets.resolve_asset_path(case_id, relpath)
            return p if p.is_file() else None
        except Exception:
            return None

    story: list[Any] = []

    def _add_sec(key: str, title: str) -> None:
        story.append(_SectionBookmark(key, title))
        story.append(Paragraph(title, st.h1))

    # ------------------------------------------------------------------
    # Section 1: Cover Page
    # ------------------------------------------------------------------
    story.append(_SectionBookmark("sec_cover", "Cover Page"))
    story.append(Paragraph(_esc(data.metadata.notice_banner), st.banner))
    story.append(Spacer(1, 8 * mm))
    story.append(Paragraph(f"Case {_esc(case_id)}: {_esc(data.case_info.title)}", st.cover_title))
    story.append(Paragraph("Forensic Case Documentation, Spatial Mapping & Analytical Summary", st.cover_subtitle))
    story.append(Spacer(1, 6 * mm))

    rpt_label = (
        f"{data.metadata.report_id} (Revision {data.metadata.revision_number})"
        if data.metadata.report_id and data.metadata.revision_number is not None
        else "Unpersisted Preview"
    )
    cover_rows = [
        [Paragraph("<b>Field</b>", st.cell_bold), Paragraph("<b>Value</b>", st.cell_bold)],
        [Paragraph("Report Identifier", st.cell), Paragraph(_esc(rpt_label), st.cell)],
        [Paragraph("Case Identifier", st.cell), Paragraph(_esc(case_id), st.cell)],
        [Paragraph("Case Status", st.cell), Paragraph(_esc(format_case_status(data.case_info.status)), st.cell)],
        [Paragraph("Lead Investigator", st.cell), Paragraph(_esc(data.case_info.created_by), st.cell)],
        [Paragraph("Incident Location", st.cell), Paragraph(_esc(data.case_info.location), st.cell)],
        [Paragraph("Generated At (UTC)", st.cell), Paragraph(_esc(data.metadata.generated_at), st.cell)],
        [Paragraph("Generated By", st.cell), Paragraph(_esc(data.metadata.generated_by), st.cell)],
        [Paragraph("Template Version", st.cell), Paragraph(f"v{_esc(data.metadata.template_version)}", st.cell)],
        [Paragraph("Source Fingerprint (SHA-256)", st.cell), Paragraph(_esc(data.source_fingerprint_sha256), st.cell)],
    ]
    story.append(_make_table(cover_rows, [cw * 0.34, cw * 0.66], st))
    story.append(Spacer(1, 8 * mm))
    story.append(Paragraph(_esc(data.disclosures.ai_assistance_notice), st.small))
    story.append(Paragraph(_esc(data.disclosures.authority_separation_notice), st.small))
    story.append(PageBreak())

    # ------------------------------------------------------------------
    # Section 2: Investigation Overview
    # ------------------------------------------------------------------
    if cfg.include_executive_summary:
        _add_sec("sec_1_overview", "1. Investigation Overview")
        story.append(Paragraph(_esc(data.case_info.description or "No background description recorded."), st.body))
        overview_rows = [
            [Paragraph("<b>Record Category</b>", st.cell_bold), Paragraph("<b>Included in Report</b>", st.cell_bold), Paragraph("<b>Excluded / Unresolved Summary</b>", st.cell_bold)],
            [Paragraph("Investigator Notes (Active)", st.cell), Paragraph(str(len(data.notes)), st.cell), Paragraph("Archived notes excluded", st.cell)],
            [Paragraph("Confirmed Case Context", st.cell), Paragraph(str(len(data.confirmed_context)), st.cell), Paragraph(f"{data.excluded_counts.pending_extraction_candidates} pending, {data.excluded_counts.rejected_extraction_candidates} rejected, {data.excluded_counts.stale_extraction_candidates} stale drafts excluded", st.cell)],
            [Paragraph("Registered Photographs", st.cell), Paragraph(str(len(data.photographs)), st.cell), Paragraph(f"{sum(1 for p in data.photographs if not p.integrity_ok)} integrity failure(s)", st.cell)],
            [Paragraph("Confirmed Evidence Items", st.cell), Paragraph(str(len(data.confirmed_evidence)), st.cell), Paragraph(f"{data.excluded_counts.unreviewed_detections} awaiting review, {data.excluded_counts.dismissed_detections} dismissed", st.cell)],
            [Paragraph("Timeline Events", st.cell), Paragraph(str(len(data.timeline.ordered_events)), st.cell), Paragraph(f"{len(data.timeline.unresolved_events)} unresolved time, {data.timeline.stale_count} stale", st.cell)],
            [Paragraph("Spatial Planes / Measurements", st.cell), Paragraph(f"{len(data.spatial_planes)} plane(s) / {len(data.spatial_measurements)} meas.", st.cell), Paragraph(f"{data.excluded_counts.stale_or_unconfirmed_spatial_positions} excluded position(s), {data.excluded_counts.stale_spatial_measurements} stale meas.", st.cell)],
            [Paragraph("Analytical Runs (Module 1)", st.cell), Paragraph(str(len(data.analysis_runs)), st.cell), Paragraph(f"{data.excluded_counts.historical_analysis_runs_excluded} historical run(s) excluded", st.cell)],
        ]
        story.append(_make_table(overview_rows, [cw * 0.36, cw * 0.24, cw * 0.40], st))

    # ------------------------------------------------------------------
    # Section 3: Scene Documentation (Photos & Confirmed Overlays)
    # ------------------------------------------------------------------
    story.append(_SectionBookmark("sec_2_scene", "2. Scene Documentation & Photographic Integrity"))
    story.append(Paragraph("2. Scene Documentation & Photographic Integrity", st.h1))
    if not data.photographs:
        story.append(Paragraph("No scene photographs registered for this case.", st.body))
    else:
        ph_rows = [[
            Paragraph("<b>Ref</b>", st.cell_bold),
            Paragraph("<b>Filename</b>", st.cell_bold),
            Paragraph("<b>Room</b>", st.cell_bold),
            Paragraph("<b>Original Stored</b>", st.cell_bold),
            Paragraph("<b>Report Display</b>", st.cell_bold),
            Paragraph("<b>Integrity</b>", st.cell_bold),
        ]]
        for ph in data.photographs:
            disp_w = ph.display_width or ph.width
            disp_h = ph.display_height or ph.height
            ori_lbl = format_exif_orientation(ph.exif_orientation)
            disp_note = "Orientation-corrected" if ph.exif_orientation != 1 else "Standard"
            ph_rows.append([
                Paragraph(_esc(short_ref(ph.ref, case_id)), st.cell),
                Paragraph(_esc(ph.filename), st.cell),
                Paragraph(_esc(ph.room or "Unassigned"), st.cell),
                Paragraph(_esc(f"{ph.width}x{ph.height} px ({ori_lbl})"), st.cell),
                Paragraph(_esc(f"{disp_w}x{disp_h} px ({disp_note})"), st.cell),
                Paragraph("Verified" if ph.integrity_ok else "FAILED", st.cell),
            ])
        story.append(_make_table(ph_rows, [cw * 0.09, cw * 0.24, cw * 0.11, cw * 0.24, cw * 0.20, cw * 0.12], st))
        story.append(Spacer(1, 3 * mm))

        if cfg.include_visual_figures and workspace is not None:
            for ph in data.photographs:
                if not ph.integrity_ok:
                    story.append(Paragraph(f"Figure omitted for {_esc(short_ref(ph.ref, case_id))}: source photograph failed SHA-256 verification.", st.warn_banner))
                    continue
                p_path = _resolve_photo_path(ph.original_relpath)
                if p_path is None:
                    story.append(Paragraph(f"Figure omitted for {_esc(short_ref(ph.ref, case_id))}: original file not found on disk.", st.warn_banner))
                    continue
                try:
                    orig_prep = prepare_report_image_bytes(p_path, max_width_px=cfg.max_figure_width_px)
                    orig_img = _rl_image_from_prepared(orig_prep, max_w_pt=cw * 0.88, max_h_pt=90 * mm)
                    embedded_images += 1
                    p_short = short_ref(ph.ref, case_id)
                    cap_ori = (
                        f"Report reproduction ({orig_prep.canonical_width}x{orig_prep.canonical_height} px, orientation-corrected "
                        f"from original {ph.width}x{ph.height} px {format_exif_orientation(ph.exif_orientation)}) — original file unchanged."
                        if ph.exif_orientation != 1
                        else f"Report reproduction ({orig_prep.canonical_width}x{orig_prep.canonical_height} px, {format_exif_orientation(ph.exif_orientation)}) — original file unchanged."
                    )
                    story.append(
                        KeepTogether([
                            Paragraph(f"<b>{_esc(p_short)} — Original Scene View ({_esc(ph.filename)})</b>", st.h3),
                            orig_img,
                            Paragraph(_esc(cap_ori), st.caption),
                        ])
                    )

                    # Confirmed-evidence overlay figure (strictly confirmed items only; zero unreviewed/dismissed)
                    conf_for_photo = [
                        ev for ev in data.confirmed_evidence
                        if (ph.ref in ev.photo_refs or ph.photo_id in ev.photo_refs) and ev.bbox_xyxy is not None
                    ]
                    if conf_for_photo:
                        items_payload: list[dict[str, Any]] = []
                        masks_by_det: dict[str, Any] = {}
                        for ev in conf_for_photo:
                            ev_short = short_ref(ev.ref, case_id)
                            items_payload.append({
                                "ref": ev.ref,
                                "label": f"{ev_short}: {ev.label}",
                                "det_ref": ev.source_detection_ref,
                                "bbox_xyxy": ev.bbox_xyxy,
                            })
                            if ev.source_detection_ref and yolo_store is not None:
                                m = yolo_store.load_candidate_mask(case_id, ev.source_detection_ref)
                                if m is not None:
                                    masks_by_det[ev.source_detection_ref] = m
                        ov_prep = render_confirmed_evidence_overlay(
                            p_path,
                            items_payload,
                            masks_by_det,
                            max_width_px=cfg.max_figure_width_px,
                        )
                        ov_img = _rl_image_from_prepared(ov_prep, max_w_pt=cw * 0.88, max_h_pt=90 * mm)
                        embedded_images += 1
                        story.append(
                            KeepTogether([
                                Paragraph(f"<b>{_esc(p_short)} — Investigator-Confirmed Evidence Overlay</b>", st.h3),
                                ov_img,
                                Paragraph(
                                    "Report reproduction — displays investigator-confirmed evidence overlays only "
                                    "(machine suggestions awaiting review and dismissed candidates excluded).",
                                    st.caption,
                                ),
                            ])
                        )
                except Exception as exc:
                    story.append(Paragraph(f"Figure rendering skipped for {_esc(ph.ref)}: {_esc(exc)}", st.warn_banner))

    # ------------------------------------------------------------------
    # Section 4: Confirmed Evidence Inventory
    # ------------------------------------------------------------------
    if cfg.include_evidence_section:
        ev_sec_intro = [
            _SectionBookmark("sec_3_evidence", "3. Confirmed Evidence Inventory"),
            Paragraph("3. Confirmed Evidence Inventory", st.h1),
            Paragraph(
                f"Investigator-confirmed evidence: {len(data.confirmed_evidence)} item(s) | "
                f"Excluded machine candidates: {data.excluded_counts.unreviewed_detections} awaiting review, "
                f"{data.excluded_counts.dismissed_detections} dismissed.",
                st.small,
            ),
        ]
        if not data.confirmed_evidence:
            story.extend(ev_sec_intro)
            story.append(Paragraph("No investigator-confirmed evidence items recorded.", st.body))
        else:
            ev_rows = [[
                Paragraph("<b>Ref</b>", st.cell_bold),
                Paragraph("<b>Label & Description</b>", st.cell_bold),
                Paragraph("<b>Origin</b>", st.cell_bold),
                Paragraph("<b>Detection</b>", st.cell_bold),
                Paragraph("<b>Photo / Spatial Position</b>", st.cell_bold),
            ]]
            for ev in data.confirmed_evidence:
                ev_short = short_ref(ev.ref, case_id)
                origin_lbl = format_evidence_origin(ev.origin)
                det_txt = "Manual entry"
                if ev.source_detection_ref:
                    det_short = ev.source_detection_ref.split(".")[-1]
                    conf_str = f" ({ev.detection_confidence:.2f})" if ev.detection_confidence is not None else ""
                    det_txt = f"{det_short}{conf_str}"
                photo_short_list = ", ".join(short_ref(pr, case_id) for pr in ev.photo_refs) or "-"
                if ev.spatial_coordinates is not None and ev.spatial_unit:
                    sx, sy = ev.spatial_coordinates
                    pos_txt = (
                        f"({sx:.3f}, {sy:.3f}) m [{ev.spatial_position_ref}]"
                        if ev.spatial_calibration_state == "metric_calibrated"
                        else f"({sx:.3f}, {sy:.3f}) rel [{ev.spatial_position_ref}]"
                    )
                else:
                    pos_txt = "Not spatially mapped"
                loc_txt = f"{photo_short_list}<br/>{pos_txt}"
                lbl_desc = f"<b>{_esc(ev.label)}</b>" + (f"<br/>{_esc(ev.description)}" if ev.description else "")
                ev_rows.append([
                    Paragraph(_esc(ev_short), st.cell),
                    Paragraph(lbl_desc, st.cell),
                    Paragraph(_esc(origin_lbl), st.cell),
                    Paragraph(_esc(det_txt), st.cell),
                    Paragraph(loc_txt, st.cell),
                ])
            ev_tbl = _make_table(ev_rows, [cw * 0.08, cw * 0.30, cw * 0.22, cw * 0.14, cw * 0.26], st)
            if len(data.confirmed_evidence) <= cfg.detail_card_threshold:
                story.append(KeepTogether(ev_sec_intro + [ev_tbl]))
            else:
                story.extend(ev_sec_intro)
                story.append(ev_tbl)

            # Detail cards with crops ONLY when inventory <= detail_card_threshold
            if len(data.confirmed_evidence) <= cfg.detail_card_threshold and cfg.include_visual_figures and workspace is not None:
                photo_by_ref = {p.ref: p for p in data.photographs}
                for ev in data.confirmed_evidence:
                    if ev.bbox_xyxy is None or not ev.photo_refs:
                        continue
                    ph = photo_by_ref.get(ev.photo_refs[0])
                    if ph is None or not ph.integrity_ok:
                        continue
                    p_path = _resolve_photo_path(ph.original_relpath)
                    if p_path is None:
                        continue
                    try:
                        crop_prep = extract_evidence_crop(p_path, ev.bbox_xyxy, max_side_px=280)
                        crop_img = _rl_image_from_prepared(crop_prep, max_w_pt=42 * mm, max_h_pt=36 * mm)
                        embedded_images += 1
                        ev_short = short_ref(ev.ref, case_id)
                        det_short = ev.source_detection_ref.split(".")[-1] if ev.source_detection_ref else "Manual entry"
                        if ev.spatial_coordinates is not None:
                            sx, sy = ev.spatial_coordinates
                            coord_txt = (
                                f"({sx:.3f}, {sy:.3f}) m"
                                if ev.spatial_calibration_state == "metric_calibrated"
                                else f"({sx:.3f}, {sy:.3f}) rel"
                            )
                            plane_lbl = f" on {ev.spatial_plane_name}" if ev.spatial_plane_name else ""
                            pos_desc = f"{coord_txt}{plane_lbl} [{ev.spatial_position_ref}]"
                        else:
                            pos_desc = "Not spatially mapped"
                        card_row = [[
                            crop_img,
                            Paragraph(
                                f"<b>{_esc(ev_short)} — {_esc(ev.label)}</b><br/>"
                                f"Origin: {_esc(format_evidence_origin(ev.origin))} | Confirmed by: {_esc(ev.confirmed_by)}<br/>"
                                f"Source Detection: {_esc(det_short)} ({_esc(short_ref(ph.ref, case_id))})<br/>"
                                f"Confirmed Spatial Position: {_esc(pos_desc)}",
                                st.cell,
                            ),
                        ]]
                        story.append(Spacer(1, 2 * mm))
                        story.append(KeepTogether([_make_table(card_row, [48 * mm, cw - 48 * mm], st)]))
                    except Exception:
                        pass

        if cfg.include_unreviewed_detections_appendix and data.unreviewed_detections:
            story.append(Paragraph("3A. Appendix: Machine Suggestions Awaiting Review or Dismissed (Non-Evidence)", st.h2))
            story.append(Paragraph("Notice: Items listed below are unconfirmed machine suggestions or dismissed candidates. They are NOT established evidence and were excluded from analytical synthesis.", st.warn_banner))
            u_rows = [[
                Paragraph("<b>Ref</b>", st.cell_bold),
                Paragraph("<b>Photo</b>", st.cell_bold),
                Paragraph("<b>Suggested Label</b>", st.cell_bold),
                Paragraph("<b>Score</b>", st.cell_bold),
                Paragraph("<b>Review Status</b>", st.cell_bold),
            ]]
            for u in data.unreviewed_detections:
                disp_lbl = "Awaiting investigator review" if u.disposition == "unreviewed" else f"Dismissed ({u.dismissal_reason or 'no reason'})"
                u_rows.append([
                    Paragraph(_esc(u.det_ref.split(".")[-1]), st.cell),
                    Paragraph(_esc(short_ref(u.photo_id, case_id)), st.cell),
                    Paragraph(_esc(u.label), st.cell),
                    Paragraph(f"{u.confidence:.2f}", st.cell),
                    Paragraph(_esc(disp_lbl), st.cell),
                ])
            story.append(_make_table(u_rows, [cw * 0.14, cw * 0.12, cw * 0.26, cw * 0.10, cw * 0.38], st))

    # ------------------------------------------------------------------
    # Section 5: Case Context & Investigator Notes
    # ------------------------------------------------------------------
    if cfg.include_confirmed_context_section:
        _add_sec("sec_4_context", "4. Confirmed Case Context")
        if not data.confirmed_context:
            story.append(Paragraph("No active confirmed context records recorded.", st.body))
        else:
            by_cat: dict[str, list[Any]] = defaultdict(list)
            for c in data.confirmed_context:
                by_cat[c.category].append(c)
            for cat in sorted(by_cat):
                story.append(Paragraph(_esc(format_context_category(cat)), st.h2))
                for c in by_cat[cat]:
                    short_links = [short_ref(r, case_id) for r in c.linked_refs]
                    refs_txt = f" [Linked: {', '.join(short_links)}]" if short_links else ""
                    story.append(
                        Paragraph(
                            f"<b>{_esc(short_ref(c.ref, case_id))}</b> ({_esc(c.attribution or 'Unattributed')} | "
                            f"{_esc(format_context_origin(c.source_type))} from {_esc(short_ref(c.source_ref, case_id))} rev {c.revision_number}): "
                            f"{_esc(c.content)}{_esc(refs_txt)}",
                            st.small,
                        )
                    )

    if cfg.include_notes_section and cfg.include_original_notes_appendix:
        story.append(Paragraph("4A. Original Investigator Notes (Verbatim, Revision-Tracked)", st.h2))
        if not data.notes:
            story.append(Paragraph("No active investigator notes recorded.", st.body))
        else:
            for n in data.notes:
                story.append(
                    KeepTogether([
                        Paragraph(
                            f"<b>{_esc(short_ref(n.ref, case_id))}</b> ({_esc(format_note_type(n.note_type))}, revision {n.revision_number} of {n.revision_count}, recorded by {_esc(n.author)}):",
                            st.body,
                        ),
                        Paragraph(_esc(n.content), st.small),
                    ])
                )

    # ------------------------------------------------------------------
    # Section 6: Spatial Reconstruction (Multi-Plane & Dynamic Uncertainty)
    # ------------------------------------------------------------------
    if cfg.include_spatial_section:
        _add_sec("sec_5_spatial", "5. Planar Spatial Reconstruction & Measurements")
        if not data.spatial_planes:
            story.append(Paragraph("No spatial planes or measurements recorded.", st.body))
        else:
            for pl in data.spatial_planes:
                dim_txt = (
                    f"{pl.width_m:.2f} x {pl.length_m:.2f} m (Metric Calibrated)"
                    if pl.calibration_state == "metric_calibrated" and pl.width_m and pl.length_m
                    else f"Rectified Unscaled (aspect ratio {pl.aspect_ratio or 'n/a'}, physical scale omitted)"
                )
                plane_heading = Paragraph(
                    f"Plane {_esc(pl.plane_id)}: {_esc(pl.name)} ({_esc(pl.surface_type.title())}, room: {_esc(pl.room or 'unassigned')}) — {dim_txt}",
                    st.h2,
                )
                pl_cals = [c for c in data.spatial_calibrations if c.plane_id == pl.plane_id]
                pl_cal_rev_ids = {c.calibration_revision_id for c in pl_cals}
                pl_pos = [p for p in data.spatial_positions if p.calibration_revision_id in pl_cal_rev_ids]
                pl_meas = [m for m in data.spatial_measurements if m.plane_revision_id == pl.current_revision_id]

                if not pl_cals:
                    story.append(plane_heading)

                for idx_cal, cal in enumerate(pl_cals):
                    cal_quality_lbl = format_calibration_quality(cal.quality_state)
                    cal_method_lbl = format_calibration_method(cal.method)
                    cp_rmse_txt = format_residual_metric(cal.checkpoint_rmse)
                    cp_txt = (
                        f"{cal.checkpoint_count} independent checkpoint(s), RMSE {cp_rmse_txt}"
                        if cal.checkpoint_count > 0
                        else "0 independent checkpoints"
                    )
                    status_lbl = "Current" if cal.is_current else "Superseded / Stale"
                    cal_para = Paragraph(
                        f"Calibration <b>{_esc(cal.calibration_revision_id)}</b> ({_esc(short_ref(cal.photo_id, case_id))}, {_esc(cal_method_lbl)}): "
                        f"<b>{_esc(cal_quality_lbl)}</b>; {cp_txt}; {status_lbl}.",
                        st.small,
                    )
                    cal_group: list[Any] = [plane_heading, cal_para] if idx_cal == 0 else [cal_para]
                    if cal.rectified_asset_ok is False:
                        cal_group.append(
                            Paragraph(
                                f"Warning: Rectified spatial asset {_esc(cal.rectified_asset_relpath)} failed SHA-256 verification or is missing; figure omitted.",
                                st.warn_banner,
                            )
                        )
                        story.append(KeepTogether(cal_group))
                    elif cfg.include_visual_figures and cal.rectified_asset_relpath and workspace is not None:
                        r_path = _resolve_photo_path(cal.rectified_asset_relpath)
                        if r_path is not None:
                            try:
                                pw = pl.width_m if (pl.calibration_state == "metric_calibrated" and pl.width_m) else (pl.aspect_ratio or 1.0)
                                plen = pl.length_m if (pl.calibration_state == "metric_calibrated" and pl.length_m) else 1.0
                                map_prep = render_annotated_spatial_map(
                                    r_path,
                                    plane_width=float(pw),
                                    plane_length=float(plen),
                                    unit=pl.unit,
                                    calibration_state=pl.calibration_state,
                                    positions=[p.to_dict() for p in pl_pos if p.calibration_revision_id == cal.calibration_revision_id],
                                    measurements=[m.to_dict() for m in pl_meas],
                                    max_width_px=cfg.max_figure_width_px,
                                )
                                map_img = _rl_image_from_prepared(map_prep, max_w_pt=cw * 0.88, max_h_pt=78 * mm)
                                embedded_images += 1
                                cap = (
                                    f"Rectified planar map ({_esc(cal.calibration_revision_id)}) with proportional metric scale bar."
                                    if pl.calibration_state == "metric_calibrated"
                                    else f"Rectified planar map ({_esc(cal.calibration_revision_id)}, unscaled — physical scale bar omitted)."
                                )
                                cal_group.extend([map_img, Paragraph(cap, st.caption)])
                                story.append(KeepTogether(cal_group))
                            except Exception as exc:
                                cal_group.append(Paragraph(f"Spatial map figure skipped: {_esc(exc)}", st.warn_banner))
                                story.append(KeepTogether(cal_group))
                        else:
                            story.append(KeepTogether(cal_group))
                    else:
                        story.append(KeepTogether(cal_group))

                if pl_pos:
                    pos_rows = [[
                        Paragraph("<b>Position</b>", st.cell_bold),
                        Paragraph("<b>Evidence</b>", st.cell_bold),
                        Paragraph("<b>Photo</b>", st.cell_bold),
                        Paragraph("<b>Coordinates</b>", st.cell_bold),
                        Paragraph("<b>Method / Selection</b>", st.cell_bold),
                    ]]
                    for p in pl_pos:
                        coords = (
                            f"({p.plane_x:.3f}, {p.plane_y:.3f}) m"
                            if pl.calibration_state == "metric_calibrated"
                            else f"({p.plane_x:.3f}, {p.plane_y:.3f}) rel"
                        )
                        method_lbl = format_positioning_method(p.positioning_method)
                        pos_rows.append([
                            Paragraph(_esc(p.position_revision_id), st.cell),
                            Paragraph(_esc(short_ref(p.evidence_id, case_id)), st.cell),
                            Paragraph(_esc(short_ref(p.photo_id, case_id)), st.cell),
                            Paragraph(_esc(coords), st.cell),
                            Paragraph(f"{_esc(method_lbl)}{' [Export Selected]' if p.selected_for_export else ''}", st.cell),
                        ])
                    story.append(_make_table(pos_rows, [cw * 0.14, cw * 0.12, cw * 0.10, cw * 0.24, cw * 0.40], st))
                    story.append(Spacer(1, 2 * mm))

                if pl_meas and pl.calibration_state == "metric_calibrated":
                    m_rows = [[
                        Paragraph("<b>ID</b>", st.cell_bold),
                        Paragraph("<b>Endpoints</b>", st.cell_bold),
                        Paragraph("<b>Nominal Distance</b>", st.cell_bold),
                        Paragraph("<b>95% Simulated Interval (MC)</b>", st.cell_bold),
                        Paragraph("<b>Simulation Assumptions</b>", st.cell_bold),
                    ]]
                    for m in pl_meas:
                        rel_lbl = format_mc_reliability(m.mc_reliability_state)
                        samp_txt = (
                            f", {m.mc_valid_samples}/{m.mc_total_samples} samples"
                            if m.mc_total_samples is not None
                            else ""
                        )
                        ci = (
                            f"[{m.mc_lower_p2_5:.3f}, {m.mc_upper_p97_5:.3f}] m ({rel_lbl}{samp_txt})"
                            if m.mc_lower_p2_5 is not None and m.mc_upper_p97_5 is not None
                            else f"Unavailable ({rel_lbl})"
                        )
                        em = m.mc_error_model
                        dist_lbl = format_mc_distribution(em.get("distribution"))
                        dim_txt = "dimensions exact" if em.get("dimensions_assumed_exact") is True else "dimensions uncertain"
                        assump = f"{dist_lbl} ±{em.get('click_error_px', 'n/a')} px; {dim_txt}"
                        m_rows.append([
                            Paragraph(_esc(m.measurement_id), st.cell),
                            Paragraph(_esc(" -> ".join(m.source_position_revisions)), st.cell),
                            Paragraph(f"{format_metric_value(m.nominal_value, m.unit)} ({_esc(m.axis_direction_label or '-')})", st.cell),
                            Paragraph(_esc(ci), st.cell),
                            Paragraph(_esc(assump), st.cell),
                        ])
                    story.append(_make_table(m_rows, [cw * 0.10, cw * 0.18, cw * 0.22, cw * 0.28, cw * 0.22], st))

    # ------------------------------------------------------------------
    # Section 7: Deterministic Timeline
    # ------------------------------------------------------------------
    if cfg.include_timeline_section:
        _add_sec("sec_6_timeline", "6. Deterministic Investigation Timeline")
        if not data.timeline.ordered_events and not data.timeline.unresolved_events:
            story.append(Paragraph("No timeline events recorded.", st.body))
        else:
            if data.timeline.ordered_events:
                tl_rows = [[
                    Paragraph("<b>Ref</b>", st.cell_bold),
                    Paragraph("<b>Time / Expression</b>", st.cell_bold),
                    Paragraph("<b>Precision</b>", st.cell_bold),
                    Paragraph("<b>Description</b>", st.cell_bold),
                    Paragraph("<b>Attribution</b>", st.cell_bold),
                ]]
                for ev in data.timeline.ordered_events:
                    tl_rows.append([
                        Paragraph(_esc(short_ref(ev.ref, case_id)), st.cell),
                        Paragraph(_esc(ev.normalized_time or ev.original_expression or "-"), st.cell),
                        Paragraph(_esc(format_time_precision(ev.time_precision)), st.cell),
                        Paragraph(_esc(ev.description), st.cell),
                        Paragraph(_esc(ev.attribution or "-"), st.cell),
                    ])
                story.append(_make_table(tl_rows, [cw * 0.10, cw * 0.22, cw * 0.17, cw * 0.35, cw * 0.16], st))

            if data.timeline.unresolved_events:
                story.append(Paragraph("6A. Unresolved Event Times (Excluded from Chronological Ordering)", st.h2))
                un_rows = [[
                    Paragraph("<b>Ref</b>", st.cell_bold),
                    Paragraph("<b>Original Expression</b>", st.cell_bold),
                    Paragraph("<b>Description</b>", st.cell_bold),
                ]]
                for ev in data.timeline.unresolved_events:
                    un_rows.append([
                        Paragraph(_esc(short_ref(ev.ref, case_id)), st.cell),
                        Paragraph(_esc(ev.original_expression or "-"), st.cell),
                        Paragraph(_esc(ev.description), st.cell),
                    ])
                story.append(_make_table(un_rows, [cw * 0.12, cw * 0.28, cw * 0.60], st))

            if data.timeline.overlapping_pairs:
                pairs_txt = ", ".join(f"{short_ref(a, case_id)} <-> {short_ref(b, case_id)}" for a, b in data.timeline.overlapping_pairs)
                story.append(Paragraph(f"<b>Overlapping / Conflicting Intervals:</b> {_esc(pairs_txt)}", st.small))

    # ------------------------------------------------------------------
    # Section 8: Analytical Findings (Module 1)
    # ------------------------------------------------------------------
    if cfg.include_analytical_section:
        _add_sec("sec_7_analysis", "7. Analytical Findings (Module 1)")
        if not data.analysis_runs:
            story.append(Paragraph("No persisted analytical runs included.", st.body))
        else:
            for run in data.analysis_runs:
                if run.is_historical:
                    story.append(
                        Paragraph(
                            f"HISTORICAL SNAPSHOT — {_esc(run.analysis_id)} is superseded and no longer reflects current case state.",
                            st.historical_banner,
                        )
                    )
                prov_lbl, is_synth = format_analysis_provider(run.provider or "unknown", run.model or "unknown")
                if is_synth:
                    story.append(
                        Paragraph(
                            "SYNTHETIC TEST OUTPUT — Generated by offline mock analytical client for demonstration/verification only.",
                            st.warn_banner,
                        )
                    )
                res_lbl = format_analysis_result_state(run.result_state)
                cur_lbl = "Current Case State" if run.is_current_state else "Historical Snapshot"
                story.append(
                    Paragraph(
                        f"<b>{_esc(run.analysis_id)}</b> | Source: {_esc(prov_lbl)} | Outcome: {_esc(res_lbl)} | State: {_esc(cur_lbl)}",
                        st.small,
                    )
                )
                for flag in run.tier_a_flags:
                    rule_id = flag.get("rule") or flag.get("rule_id") or "rule"
                    msg = flag.get("summary") or flag.get("message") or ""
                    story.append(Paragraph(f"- [Deterministic Consistency Finding — {_esc(rule_id)}] {_esc(msg)}", st.small))
                for f in run.findings:
                    badge = "Synthetic Test Advisory Finding" if is_synth else "Advisory Semantic Finding"
                    short_f_refs = ", ".join(short_ref(r, case_id) for r in f.refs)
                    story.append(
                        Paragraph(
                            f"- [{badge} {_esc(f.finding_id)}] <b>{_esc(f.title)}</b> (Confidence: {_esc(f.confidence.title())}, Severity: {_esc(f.severity.title())}): "
                            f"{_esc(f.description)} [Refs: {_esc(short_f_refs)}]",
                            st.small,
                        )
                    )

    # ------------------------------------------------------------------
    # Section 9: Unresolved Information & Limitations
    # ------------------------------------------------------------------
    _add_sec("sec_8_limitations", "8. Unresolved Information & Methodological Limitations")
    story.append(Paragraph("8A. Case-Specific Unresolved Information", st.h2))
    if data.unresolved_items:
        for u_item in data.unresolved_items:
            story.append(
                Paragraph(
                    f"- [{_esc(u_item.source)}] <b>{_esc(short_ref(u_item.ref, case_id))}</b>: {_esc(u_item.description)}",
                    st.small,
                )
            )
    else:
        story.append(Paragraph("No case-specific unresolved items flagged.", st.small))
    if data.asset_failures:
        for af in data.asset_failures:
            story.append(Paragraph(f"- ASSET INTEGRITY FAILURE ({_esc(af.asset_type)} {_esc(af.asset_id)}): {_esc(af.error)}", st.warn_banner))

    story.append(Paragraph("8B. General Methodological & Validation Limitations", st.h2))
    story.append(Paragraph(f"<b>Physical Validation Status:</b> {_esc(data.disclosures.physical_validation_status)}", st.small))
    for item in data.disclosures.spatial_calibration_disclosures:
        story.append(Paragraph(f"- Calibration: {_esc(item)}", st.small))
    for item in data.disclosures.spatial_uncertainty_disclosures:
        story.append(Paragraph(f"- Uncertainty: {_esc(item)}", st.small))
    for item in data.disclosures.missing_or_incomplete_sections:
        story.append(Paragraph(f"- Absent/Incomplete Section: {_esc(item)}", st.small))

    # ------------------------------------------------------------------
    # Section 10: Report Metadata & Source Provenance
    # ------------------------------------------------------------------
    _add_sec("sec_9_provenance", "9. Report Metadata & Source Provenance")
    if data.metadata.report_id and data.metadata.revision_number is not None:
        story.append(
            Paragraph(
                f"<b>Report Identifier:</b> {_esc(data.metadata.report_revision_id or data.metadata.report_id)} "
                f"(Revision {data.metadata.revision_number})",
                st.small,
            )
        )
    story.append(Paragraph(f"<b>Canonical Source Fingerprint (SHA-256):</b> {_esc(data.source_fingerprint_sha256)}", st.small))
    story.append(Paragraph(f"<b>Referenced Entities ({len(data.source_ref_manifest)}):</b> {_esc(', '.join(data.source_ref_manifest) or 'None')}", st.small))

    buf = io.BytesIO()
    page_counter: dict[str, Any] = {}

    def _canvas_factory(*args: Any, **kwargs: Any) -> _NumberedCanvas:
        c = _NumberedCanvas(
            *args,
            footer_case_id=case_id,
            report_ref=rpt_label,
            footer_font=st.base_font,
            **kwargs,
        )
        page_counter["canvas"] = c
        return c

    try:
        doc = SimpleDocTemplate(
            buf,
            pagesize=pagesize,
            leftMargin=st.margin_mm * mm,
            rightMargin=st.margin_mm * mm,
            topMargin=20 * mm,
            bottomMargin=20 * mm,
            title=f"Case {case_id} - {data.case_info.title}",
            author=data.metadata.generated_by,
        )
        doc.build(story, canvasmaker=_canvas_factory)
    except Exception as exc:
        raise ReportRenderError(f"Failed to render PDF report for case '{case_id}': {exc}") from exc

    pdf_bytes = buf.getvalue()
    c_obj = page_counter.get("canvas")
    page_count = len(c_obj._saved_page_states) if c_obj is not None else 0
    sha256 = hashlib.sha256(pdf_bytes).hexdigest()
    render_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return RenderedPdfResult(
        pdf_bytes=pdf_bytes,
        sha256=sha256,
        page_count=page_count,
        size_bytes=len(pdf_bytes),
        render_ms=render_ms,
        source_fingerprint_sha256=data.source_fingerprint_sha256,
        embedded_image_count=embedded_images,
    )
