"""Targeted correctness tests for Module 6 Report Refinement Iteration 1."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import fitz
import pytest

from src.persistence import InvestigationWorkspace
from src.reporting import (
    ReportConfig,
    ReportDataCollector,
    ReportGenerationService,
)
from src.reporting.synthetic_case import (
    populate_comprehensive_synthetic_case,
    populate_minimal_incomplete_case,
)
from src.reporting.exceptions import ReportCollectionError
from src.reporting.presentation import (
    normalize_evidence_id,
    normalize_photo_id,
    short_ref,
    strip_case_prefix,
)
from src.spatial.web_server import build_synthetic_demo_scene


def test_identifier_normalization_preserves_case_isolation() -> None:
    assert strip_case_prefix("CASE-RPT-001::E1", "CASE-RPT-001") == "E1"
    assert normalize_evidence_id("CASE-RPT-001::evidence.E2", "CASE-RPT-001") == "E2"
    assert normalize_photo_id("CASE-RPT-001::photos.P1", "CASE-RPT-001") == "P1"
    assert short_ref("evidence.E1", "CASE-RPT-001") == "E1"
    assert short_ref("photos.P2", "CASE-RPT-001") == "P2"

    with pytest.raises(ValueError, match="Cross-case identifier mismatch"):
        strip_case_prefix("OTHER-CASE::E1", "CASE-RPT-001")


def test_iteration1_factual_linkage_calibration_exif_and_presentation(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws_iter1"
    with InvestigationWorkspace(ws_root) as ws:
        populate_comprehensive_synthetic_case(ws, "CASE-RPT-001")
        data = ReportDataCollector(ws).collect(
            "CASE-RPT-001",
            generated_by="Det. A. Rao",
            generated_at="2026-12-13T00:00:00Z",
        )

        # 1. Evidence-to-spatial-position linkage
        ev_by_id = {e.evidence_id: e for e in data.confirmed_evidence}
        assert ev_by_id["E1"].map_ref == "map.E1"
        assert ev_by_id["E1"].spatial_position_ref == "POS1.R1"
        assert ev_by_id["E1"].spatial_coordinates == pytest.approx((1.2, 1.0), abs=1e-6)
        assert ev_by_id["E2"].map_ref == "map.E2"
        assert ev_by_id["E2"].spatial_position_ref == "POS2.R1"
        assert ev_by_id["E2"].spatial_coordinates == pytest.approx((3.0, 2.2), abs=1e-6)
        assert ev_by_id["E3"].map_ref is None
        assert ev_by_id["E3"].spatial_position_ref is None

        unresolved_refs = [u.ref for u in data.unresolved_items]
        assert "evidence.E1" not in unresolved_refs
        assert "evidence.E2" not in unresolved_refs
        assert "evidence.E3" in unresolved_refs

        # 2. Calibration residual retrieved (never None when checkpoint_verified)
        assert len(data.spatial_calibrations) == 1
        cal = data.spatial_calibrations[0]
        assert cal.quality_state == "checkpoint_verified"
        assert cal.checkpoint_count == 1
        assert cal.checkpoint_rmse is not None
        assert cal.checkpoint_rmse < 1e-6
        assert cal.photo_id == "P1"

        # 3. Photograph provenance (P2 is real EXIF 6)
        ph_by_id = {p.photo_id: p for p in data.photographs}
        assert ph_by_id["P1"].exif_orientation == 1
        assert ph_by_id["P2"].exif_orientation == 6
        assert (ph_by_id["P2"].width, ph_by_id["P2"].height) == (480, 640)
        assert (ph_by_id["P2"].display_width, ph_by_id["P2"].display_height) == (640, 480)

        # 4. Synthetic coherence: SAM 3 detections match scene1.detections d1 & d2
        scene1 = build_synthetic_demo_scene(exif_orientation=1)
        assert ev_by_id["E1"].bbox_xyxy == pytest.approx(scene1.detections["d1"].bbox_xyxy, abs=1.0)
        assert ev_by_id["E2"].bbox_xyxy == pytest.approx(scene1.detections["d2"].bbox_xyxy, abs=1.0)

        # Generate persisted revision
        svc = ReportGenerationService(ws)
        res = svc.generate_report("CASE-RPT-001", actor="Det. A. Rao", config=ReportConfig())

    doc = fitz.open(stream=res.pdf_bytes, filetype="pdf")
    full_text = " ".join(" ".join(page.get_text("text") for page in doc).split())
    doc.close()

    # Check human-readable presentation and absence of raw developer field names
    for forbidden in (
        "quality_state=",
        "mc_reliability_state",
        "result_state=",
        "unreviewed_det=",
        "excluded_pos=",
        "rmse=Not recorded",
        "CASE-RPT-001::E1",
    ):
        assert forbidden not in full_text, f"Forbidden internal string {forbidden!r} found in PDF"

    for required in (
        "Open Investigation",
        "Rotated 90° CW (EXIF 6)",
        "Orientation-corrected",
        "(1.200, 1.000) m [POS1.R1]",
        "(3.000, 2.200) m [POS2.R1]",
        "Not spatially mapped",
        "Checkpoint-Verified",
        "100/100 samples",
        "±2.0 px",
        "SYNTHETIC TEST OUTPUT",
        "8A. Case-Specific Unresolved Information",
        "8B. General Methodological & Validation Limitations",
    ):
        assert required in full_text, f"Missing expected content {required!r}"


def test_cross_case_spatial_id_rejected_by_collector(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws_root = tmp_path / "ws_iso"
    with InvestigationWorkspace(ws_root) as ws:
        populate_comprehensive_synthetic_case(ws, "CASE-RPT-001")
        collector = ReportDataCollector(ws)
        orig_list_revs = collector.spatial_svc.repo.list_position_revisions

        def _tampered_revs(case_id: str, position_id: str) -> list[Any]:
            revs = orig_list_revs(case_id, position_id)
            if revs:
                from dataclasses import replace

                revs[0] = replace(revs[0], evidence_id="OTHER-CASE::E1")
            return revs

        monkeypatch.setattr(collector.spatial_svc.repo, "list_position_revisions", _tampered_revs)
        with pytest.raises(ReportCollectionError, match="Cross-case identifier mismatch"):
            collector.collect("CASE-RPT-001")
