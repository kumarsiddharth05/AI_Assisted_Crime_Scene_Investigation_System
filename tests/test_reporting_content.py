"""Offline tests for Module 6 Phases R2-R5 (Full 10-Section Content, Visuals & Edge Cases)."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image

from src.case_context.service import CaseContextService
from src.case_context.yolo_bridge import VisualPersistenceBridge
from src.persistence import InvestigationWorkspace
from src.reporting import (
    ReportConfig,
    ReportDataCollector,
    render_report_pdf,
)
from src.reporting.synthetic_case import (
    populate_comprehensive_synthetic_case,
    populate_minimal_incomplete_case,
)
from src.spatial.coordinates import CanonicalImagePoint, Correspondence, build_rectangular_plane_corners
from src.spatial.service import SpatialMappingService
from src.spatial.web_server import build_synthetic_demo_scene
from src.yolo import StubDetectorBackend


def _inspect_pdf(pdf_bytes: bytes) -> tuple[int, str, int, int]:
    """Return (page_count, normalized_text, embedded_image_count, blank_page_count)."""
    try:
        import pymupdf  # type: ignore[import-not-found]

        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        try:
            texts: list[str] = []
            img_xrefs: set[int] = set()
            blank_pages = 0
            for page in doc:
                txt = page.get_text("text") or ""
                texts.append(txt)
                imgs = page.get_images(full=True)
                for im in imgs:
                    img_xrefs.add(int(im[0]))
                pix = page.get_pixmap(dpi=72)
                arr = np.frombuffer(pix.samples, dtype=np.uint8)
                # Verify rendered page has non-white pixels (not blank)
                if len(arr) == 0 or int(np.sum(arr < 250)) < 50:
                    blank_pages += 1
            return len(doc), " ".join("\n".join(texts).split()), len(img_xrefs), blank_pages
        finally:
            doc.close()
    except ImportError:
        from pypdf import PdfReader  # type: ignore[import-not-found]

        reader = PdfReader(io.BytesIO(pdf_bytes))
        texts = [p.extract_text() or "" for p in reader.pages]
        img_count = sum(len(getattr(p, "images", [])) for p in reader.pages)
        blank_pages = sum(1 for t in texts if not t.strip())
        return len(reader.pages), " ".join("\n".join(texts).split()), img_count, blank_pages


def test_r2_r5_complete_5module_case_10_sections_visuals_and_no_blank_pages(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws_r25"
    with InvestigationWorkspace(ws_root) as ws:
        seeded = populate_comprehensive_synthetic_case(ws, "CASE-RPT-001")
        cfg = ReportConfig(include_unreviewed_detections_appendix=False)
        data = ReportDataCollector(ws).collect("CASE-RPT-001", config=cfg, generated_by="Det. A. Rao", generated_at="2026-12-13T00:00:00Z")
        res = render_report_pdf(data, workspace=ws, config=cfg)

    pages, norm_text, img_count, blank_pages = _inspect_pdf(res.pdf_bytes)
    assert pages >= 4
    assert blank_pages == 0
    assert res.embedded_image_count >= 3
    assert img_count >= 3
    print(f"\n[R2-R5 Complete PDF] pages={pages}, embedded_imgs={res.embedded_image_count}, pdf_imgs={img_count}, blank_pages={blank_pages}, bytes={res.size_bytes}, render_ms={res.render_ms}")

    for heading_or_fact in (
        "AI-Assisted Investigation Report",
        "1. Investigation Overview",
        "2. Scene Documentation & Photographic Integrity",
        "3. Confirmed Evidence Inventory",
        "4. Confirmed Case Context",
        "4A. Original Investigator Notes (Verbatim, Revision-Tracked)",
        "5. Planar Spatial Reconstruction & Measurements",
        "6. Deterministic Investigation Timeline",
        "6A. Unresolved Event Times",
        "7. Analytical Findings (Module 1)",
        "8. Unresolved Information & Methodological Limitations",
        "9. Report Metadata & Source Provenance",
        "Report reproduction",
        "CAL1.R1",
        "Checkpoint-Verified",
        "MEAS1",
        "±2.0 px",
        "Phase S10 physical tape-measured mock-scene validation remains pending",
        data.source_fingerprint_sha256,
    ):
        assert heading_or_fact in norm_text, f"Missing expected content: {heading_or_fact!r}"

    # Authority firewall
    assert seeded["rejected_secret"] not in norm_text
    assert seeded["pending_secret"] not in norm_text
    assert seeded["unreviewed_det_ref"] not in norm_text
    assert seeded["dismissed_det_ref"] not in norm_text


def test_r2_r5_minimal_incomplete_case_explicit_absences(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws_min_r25"
    with InvestigationWorkspace(ws_root) as ws:
        populate_minimal_incomplete_case(ws, "CASE-MIN-001")
        data = ReportDataCollector(ws).collect("CASE-MIN-001", generated_at="2026-12-13T00:00:00Z")
        res = render_report_pdf(data, workspace=ws)

    pages, norm_text, _, blank_pages = _inspect_pdf(res.pdf_bytes)
    assert pages >= 2
    assert blank_pages == 0
    for expected in (
        "No scene photographs registered for this case.",
        "No investigator-confirmed evidence items recorded.",
        "No active confirmed context records recorded.",
        "No spatial planes or measurements recorded.",
        "No timeline events recorded.",
        "No persisted analytical runs included.",
    ):
        assert expected in norm_text


def test_r2_r5_multiplane_unscaled_stale_historical_and_tampered_asset(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws_edge_r25"
    with InvestigationWorkspace(ws_root) as ws:
        seeded = populate_comprehensive_synthetic_case(ws, "CASE-RPT-001")
        sp = SpatialMappingService(ws)
        photo_id = seeded["photos"][0]

        # 1. Add unscaled wall plane PL2 alongside metric floor plane PL1
        scene = build_synthetic_demo_scene(exif_orientation=1)
        pl2, _ = sp.create_plane(
            "CASE-RPT-001",
            name="North Wall",
            surface_type="wall",
            room="study",
            calibration_state="rectified_unscaled",
            aspect_ratio=4.0 / 3.0,
            confirm=True,
        )
        rel_corners = build_rectangular_plane_corners(4.0 / 3.0, 1.0, unit="relative")
        rel_corrs = [Correspondence(CanonicalImagePoint(u, v), rel_corners[i]) for i, (u, v) in enumerate(scene.corners_uv)]
        _, cal2 = sp.create_calibration_draft("CASE-RPT-001", photo_id=photo_id, plane_id=pl2.plane_id, correspondences=rel_corrs)
        sp.confirm_calibration_revision("CASE-RPT-001", cal2.calibration_revision_id)

        # 2. Supersede PL1 calibration so MEAS1 becomes stale & excluded from current measurements
        plane1 = sp.repo.get_plane("CASE-RPT-001", "PL1")
        m_corners = build_rectangular_plane_corners(scene.plane_width_m, scene.plane_length_m, unit="meters")
        m_corrs = [Correspondence(CanonicalImagePoint(u, v), m_corners[i]) for i, (u, v) in enumerate(scene.corners_uv)]
        cal1_existing = [c for c in sp.repo.list_calibrations("CASE-RPT-001") if c.plane_id == plane1.plane_id][0]
        _, cal1_r2 = sp.create_calibration_draft(
            "CASE-RPT-001", photo_id=photo_id, plane_id=plane1.plane_id, correspondences=m_corrs, calibration_id=cal1_existing.calibration_id
        )
        _, asset_r2 = sp.confirm_calibration_revision("CASE-RPT-001", cal1_r2.calibration_revision_id)

        # 3. Edit note N2 so ANL001 becomes historical (is_current_state=False)
        CaseContextService(ws).edit_note(
            "CASE-RPT-001",
            "notes.N2",
            "Between 21:20 and 21:40 on 2026-11-10, Witness B observed footsteps near the study doorway (updated).",
            change_reason="Minor wording edit",
        )

        # 4. Tamper with rectified PNG on disk -> PDF must still render with integrity warning
        ws.assets.resolve_asset_path("CASE-RPT-001", asset_r2.relpath).write_bytes(b"corrupted-png")

        # Default config: historical analysis excluded, stale MEAS1 excluded, PL2 unscaled present
        cfg_default = ReportConfig(include_historical_analyses=False)
        data_def = ReportDataCollector(ws).collect("CASE-RPT-001", config=cfg_default, generated_at="2026-12-13T00:00:00Z")
        res_def = render_report_pdf(data_def, workspace=ws, config=cfg_default)
        _, txt_def, _, blanks_def = _inspect_pdf(res_def.pdf_bytes)
        assert blanks_def == 0
        assert "Plane PL1: Study Floor" in txt_def
        assert "Plane PL2: North Wall" in txt_def
        assert "physical scale bar omitted" in txt_def
        assert "MEAS1" not in [m.measurement_id for m in data_def.spatial_measurements]
        assert data_def.excluded_counts.stale_spatial_measurements == 1
        assert "ASSET INTEGRITY FAILURE" in txt_def
        assert "No persisted analytical runs included." in txt_def

        # Historical config: ANL001 appears explicitly tagged HISTORICAL SNAPSHOT
        cfg_hist = ReportConfig(include_historical_analyses=True)
        data_hist = ReportDataCollector(ws).collect("CASE-RPT-001", config=cfg_hist, generated_at="2026-12-13T00:00:00Z")
        res_hist = render_report_pdf(data_hist, workspace=ws, config=cfg_hist)
        _, txt_hist, _, blanks_hist = _inspect_pdf(res_hist.pdf_bytes)
        assert blanks_hist == 0
        assert "HISTORICAL SNAPSHOT" in txt_hist
        assert "ANL001" in txt_hist


def test_r2_r5_portrait_landscape_exif_and_large_inventory_pagination(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws_large_r25"
    with InvestigationWorkspace(ws_root) as ws:
        ctx = CaseContextService(ws)
        ctx.create_case("CASE-LRG-001", "Large Inventory & Multi-Aspect Case", investigator="Det. C. Roy")
        # Long narrative note forcing multi-page wrapping
        ctx.add_note(
            "CASE-LRG-001",
            " ".join(f"Long forensic narrative paragraph {i} with <escaped & chars>." for i in range(60)),
            note_type="observation",
        )
        bridge = VisualPersistenceBridge(ws, ctx)
        yolo = bridge.create_detection_service(StubDetectorBackend())

        portrait_path = tmp_path / "portrait.png"
        landscape_path = tmp_path / "landscape.png"
        Image.new("RGB", (240, 480), (40, 90, 140)).save(portrait_path, format="PNG")
        Image.new("RGB", (640, 320), (140, 90, 40)).save(landscape_path, format="PNG")
        p_port = yolo.register_photo("CASE-LRG-001", portrait_path, room="hall")
        yolo.register_photo("CASE-LRG-001", landscape_path, room="hall")

        # 12 manual evidence items (> default detail_card_threshold=8) -> compact multi-page table
        for idx in range(1, 13):
            yolo.create_manual_evidence(
                "CASE-LRG-001",
                label=f"Evidence Item {idx:02d}",
                description=f"Catalogued item number {idx} in hallway.",
                photo_refs=[p_port.ref],
            )

        data = ReportDataCollector(ws).collect("CASE-LRG-001", generated_at="2026-12-13T00:00:00Z")
        res = render_report_pdf(data, workspace=ws)

    pages, norm_text, img_count, blank_pages = _inspect_pdf(res.pdf_bytes)
    assert pages >= 3
    assert blank_pages == 0
    assert img_count >= 2
    assert "Evidence Item 01" in norm_text and "Evidence Item 12" in norm_text
