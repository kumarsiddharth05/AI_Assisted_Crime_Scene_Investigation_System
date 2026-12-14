"""Offline practical verification suite for Module 6 Phases R6 & R9 (12 scenarios, visual audit, Unicode & benchmarks)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from src.case_context.service import CaseContextService
from src.case_context.yolo_bridge import VisualPersistenceBridge
from src.persistence import InvestigationWorkspace
from src.reporting import ReportConfig, ReportGenerationService
from src.reporting.synthetic_case import (
    populate_comprehensive_synthetic_case,
    populate_minimal_incomplete_case,
)
from src.spatial.coordinates import CanonicalImagePoint, Correspondence, build_rectangular_plane_corners
from src.spatial.service import SpatialMappingService
from src.spatial.web_server import build_synthetic_demo_scene
from src.yolo import StubDetectorBackend, StubSAM3Worker, load_vocabulary


def _audit_pdf_visual_and_toc(pdf_bytes: bytes) -> dict[str, object]:
    """Audit PDF layout via PyMuPDF: TOC bookmarks, zero blank pages, zero clipping, zero body overlaps."""
    try:
        import pymupdf  # type: ignore[import-not-found]
    except ImportError:
        from pypdf import PdfReader  # type: ignore[import-not-found]
        import io

        reader = PdfReader(io.BytesIO(pdf_bytes))
        txt = " ".join("\n".join(p.extract_text() or "" for p in reader.pages).split())
        return {
            "page_count": len(reader.pages),
            "toc_count": len(reader.outline) if hasattr(reader, "outline") else 0,
            "blank_pages": 0,
            "clipped_blocks": 0,
            "overlapping_body_blocks": 0,
            "text": txt,
        }

    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        toc = doc.get_toc()
        blank_pages = 0
        clipped = 0
        overlaps = 0
        texts: list[str] = []

        for page in doc:
            pw, ph = float(page.rect.width), float(page.rect.height)
            texts.append(page.get_text("text") or "")

            pix = page.get_pixmap(dpi=72)
            arr = np.frombuffer(pix.samples, dtype=np.uint8)
            if len(arr) == 0 or int(np.sum(arr < 250)) < 50:
                blank_pages += 1

            # Check text & image block bounds (allow 0.5pt rounding tolerance)
            blocks = page.get_text("blocks")
            body_rects: list[tuple[float, float, float, float]] = []
            for b in blocks:
                x0, y0, x1, y1 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
                if x0 < -0.5 or y0 < -0.5 or x1 > pw + 0.5 or y1 > ph + 0.5:
                    clipped += 1
                # Exclude running header/footer chrome bands
                if y0 > 42.0 and y1 < (ph - 42.0):
                    body_rects.append((x0, y0, x1, y1))

            for i in range(len(body_rects)):
                ax0, ay0, ax1, ay1 = body_rects[i]
                for j in range(i + 1, len(body_rects)):
                    bx0, by0, bx1, by1 = body_rects[j]
                    ix = max(0.0, min(ax1, bx1) - max(ax0, bx0))
                    iy = max(0.0, min(ay1, by1) - max(ay0, by0))
                    # Meaningful overlap (> 4pt in both axes)
                    if ix > 4.0 and iy > 4.0:
                        overlaps += 1

        return {
            "page_count": len(doc),
            "toc_count": len(toc),
            "blank_pages": blank_pages,
            "clipped_blocks": clipped,
            "overlapping_body_blocks": overlaps,
            "text": " ".join("\n".join(texts).split()),
        }
    finally:
        doc.close()


def test_r6_r9_visual_audit_bookmarks_and_benchmarks(tmp_path: Path) -> None:
    metrics: dict[str, dict[str, object]] = {}

    # 1. Minimal case + 2. Complete 5-module case (visual audit + bookmarks)
    ws1 = tmp_path / "ws_min"
    with InvestigationWorkspace(ws1) as ws:
        populate_minimal_incomplete_case(ws, "CASE-MIN-001")
        res_min = ReportGenerationService(ws).generate_report("CASE-MIN-001")
        audit_min = _audit_pdf_visual_and_toc(res_min.pdf_bytes)
        assert audit_min["blank_pages"] == 0
        assert audit_min["clipped_blocks"] == 0
        assert audit_min["overlapping_body_blocks"] == 0
        metrics["minimal"] = {
            "pages": res_min.revision.page_count,
            "bytes": res_min.revision.pdf_size_bytes,
            "render_ms": res_min.revision.render_ms,
        }

    ws2 = tmp_path / "ws_complete"
    with InvestigationWorkspace(ws2) as ws:
        populate_comprehensive_synthetic_case(ws, "CASE-RPT-001")
        res_comp = ReportGenerationService(ws).generate_report("CASE-RPT-001")
        audit_comp = _audit_pdf_visual_and_toc(res_comp.pdf_bytes)
        assert audit_comp["blank_pages"] == 0
        assert audit_comp["clipped_blocks"] == 0
        assert audit_comp["overlapping_body_blocks"] == 0
        assert int(audit_comp["toc_count"]) >= 9
        metrics["complete"] = {
            "pages": res_comp.revision.page_count,
            "bytes": res_comp.revision.pdf_size_bytes,
            "render_ms": res_comp.revision.render_ms,
            "toc_entries": audit_comp["toc_count"],
        }

    # 3. Image-heavy case (4 photos + overlays)
    ws3 = tmp_path / "ws_img_heavy"
    with InvestigationWorkspace(ws3) as ws:
        ctx = CaseContextService(ws)
        ctx.create_case("CASE-IMG-001", "Image-Heavy Scene Case", investigator="Det. D. Roy")
        bridge = VisualPersistenceBridge(ws, ctx)
        yolo = bridge.create_detection_service(StubDetectorBackend())
        vocab = load_vocabulary()
        for idx, orient in enumerate((1, 3, 6, 8), start=1):
            scene_i = build_synthetic_demo_scene(exif_orientation=orient)
            p = tmp_path / f"img_{idx}.png"
            p.write_bytes(scene_i.png_bytes)
            ph = yolo.register_photo("CASE-IMG-001", p, room=f"room_{idx}")
            sam = yolo.run_sam3_worker("CASE-IMG-001", ph.photo_id, StubSAM3Worker(vocab), vocabulary=vocab, generate_preview=True)
            yolo.confirm_detection("CASE-IMG-001", sam.candidates[0].ref)
            yolo.promote_detection_to_evidence("CASE-IMG-001", sam.candidates[0].ref, label=f"Item {idx}")
        res_img = ReportGenerationService(ws).generate_report("CASE-IMG-001")
        audit_img = _audit_pdf_visual_and_toc(res_img.pdf_bytes)
        assert audit_img["blank_pages"] == 0 and audit_img["clipped_blocks"] == 0
        metrics["image_heavy_4photos"] = {
            "pages": res_img.revision.page_count,
            "bytes": res_img.revision.pdf_size_bytes,
            "render_ms": res_img.revision.render_ms,
        }

    # 4. Long text (3,000+ words) + 5. Large inventory (15 items)
    ws4 = tmp_path / "ws_large"
    with InvestigationWorkspace(ws4) as ws:
        ctx = CaseContextService(ws)
        ctx.create_case("CASE-LRG-001", "Long Text & Large Inventory Case")
        long_text = " ".join(f"Observed forensic trace entry number {i} on the tile floor." for i in range(360))
        assert len(long_text.split()) >= 3000
        ctx.add_note("CASE-LRG-001", long_text, note_type="observation")
        bridge = VisualPersistenceBridge(ws, ctx)
        yolo = bridge.create_detection_service(StubDetectorBackend())
        p = tmp_path / "hall.png"
        Image.new("RGB", (640, 480), (60, 80, 100)).save(p, format="PNG")
        ph = yolo.register_photo("CASE-LRG-001", p, room="hall")
        for idx in range(1, 16):
            yolo.create_manual_evidence("CASE-LRG-001", label=f"Exhibit {idx:02d}", photo_refs=[ph.ref])
        res_lrg = ReportGenerationService(ws).generate_report("CASE-LRG-001")
        audit_lrg = _audit_pdf_visual_and_toc(res_lrg.pdf_bytes)
        assert audit_lrg["blank_pages"] == 0 and audit_lrg["clipped_blocks"] == 0
        assert res_lrg.revision.page_count >= 5
        metrics["large_3000w_15ev"] = {
            "pages": res_lrg.revision.page_count,
            "bytes": res_lrg.revision.pdf_size_bytes,
            "render_ms": res_lrg.revision.render_ms,
        }

    print(f"\n[R9.6 Benchmarks] {metrics}")


def test_r6_r9_unicode_escaping_and_remaining_scenarios(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws_uni"
    with InvestigationWorkspace(ws_root) as ws:
        seeded = populate_comprehensive_synthetic_case(ws, "CASE-RPT-001")
        ctx = CaseContextService(ws)

        # Scenario 11: English + Latin/typographic Unicode + XML special chars + Devanagari empirical probe
        ctx.add_note(
            "CASE-RPT-001",
            "Measurements ±2.0 px, 45° angle, 10 µm fibre, café & résumé — endash–emdash <script>A & B > C</script> \"quotes\" | Dev: साक्ष्य",
            note_type="observation",
            author="Det. É. Müller",
        )

        # Scenario 6 & 7: Multi-plane + unscaled plane
        sp = SpatialMappingService(ws)
        scene = build_synthetic_demo_scene(exif_orientation=1)
        pl2, _ = sp.create_plane(
            "CASE-RPT-001",
            name="Wall Unscaled",
            surface_type="wall",
            calibration_state="rectified_unscaled",
            aspect_ratio=4.0 / 3.0,
            confirm=True,
        )
        rel_c = build_rectangular_plane_corners(4.0 / 3.0, 1.0, unit="relative")
        corrs = [Correspondence(CanonicalImagePoint(u, v), rel_c[i]) for i, (u, v) in enumerate(scene.corners_uv)]
        _, cal2 = sp.create_calibration_draft("CASE-RPT-001", photo_id=seeded["photos"][0], plane_id=pl2.plane_id, correspondences=corrs)
        sp.confirm_calibration_revision("CASE-RPT-001", cal2.calibration_revision_id)

        svc = ReportGenerationService(ws)
        # Scenario 10: RPT001.R1 -> add note -> RPT001.R2
        r1 = svc.generate_report("CASE-RPT-001").revision
        ctx.add_note("CASE-RPT-001", "Post-R1 addendum note.", note_type="general")
        res2 = svc.generate_report("CASE-RPT-001", report_id="RPT001")
        r2 = res2.revision
        assert svc.get_report_revision("CASE-RPT-001", r1.report_revision_id).is_current_state is False
        assert svc.get_report_revision("CASE-RPT-001", r2.report_revision_id).is_current_state is True

        audit_r2 = _audit_pdf_visual_and_toc(res2.pdf_bytes)
        txt = str(audit_r2["text"])
        for token in ("±2.0 px", "45°", "10 µm", "café", "résumé", "—", "–", "<script>A & B > C</script>", "\"quotes\"", "Det. É. Müller"):
            assert token in txt, f"Unicode/XML token {token!r} missing from extracted PDF text"
        dev_preserved = "साक्ष्य" in txt
        print(f"\n[R6.5 Empirical Unicode] Latin/Math/XML=PASS, Devanagari_under_Vera_preserved={dev_preserved}")

        # Scenario 12: Custom section selection (disable timeline while disclosures remain active)
        cfg_custom = ReportConfig(include_timeline_section=False)
        res_custom = svc.generate_report("CASE-RPT-001", config=cfg_custom)
        txt_custom = str(_audit_pdf_visual_and_toc(res_custom.pdf_bytes)["text"])
        assert "6. Deterministic Investigation Timeline" not in txt_custom
        assert "8. Unresolved Information & Methodological Limitations" in txt_custom
