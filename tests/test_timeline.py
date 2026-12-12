"""Offline tests for Phase C5 Deterministic Timeline module (src/timeline/)."""

from __future__ import annotations

import struct
import subprocess
import sys
import zlib
from pathlib import Path

import pytest

from src.case_context import (
    CaseContextService,
    ContextExtractionService,
    StubExtractionBackend,
    VisualPersistenceBridge,
)
from src.persistence import InvestigationWorkspace
from src.timeline import (
    TimelineService,
    format_timeline_text,
    normalize_temporal_expression,
)
from src.yolo import StubDetectorBackend, StubSAM3Worker, load_vocabulary

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_c5_deterministic_temporal_normalizer() -> None:
    ex1 = normalize_temporal_expression("12 December 2026, 10:30 AM")
    assert ex1.precision == "exact"
    assert ex1.normalized_start == "2026-12-12T10:30"
    assert ex1.date_known is True
    assert ex1.timezone_known is False

    ex_tz = normalize_temporal_expression("2026-12-12T10:30:00+05:30")
    assert ex_tz.precision == "exact"
    assert ex_tz.timezone_known is True
    assert ex_tz.timezone_label == "+05:30"
    assert ex_tz.sort_key == "0|2026-12-12|05:00:00"

    ex_z = normalize_temporal_expression("2026-12-12T10:30Z")
    assert ex_z.timezone_known is True
    assert ex_z.timezone_label == "UTC"

    approx1 = normalize_temporal_expression("Around 10:30 AM")
    assert approx1.precision == "approximate"
    assert approx1.normalized_start == "10:30"
    assert approx1.normalized_end is None
    assert approx1.date_known is False

    approx2 = normalize_temporal_expression("approximately 21:45")
    assert approx2.precision == "approximate"
    assert approx2.normalized_start == "21:45"

    d_full = normalize_temporal_expression("On 12 December 2026")
    assert d_full.precision == "date_only"
    assert d_full.normalized_start == "2026-12-12"
    assert d_full.date_known is True

    d_noyear = normalize_temporal_expression("On 12 December")
    assert d_noyear.precision == "date_only"
    assert d_noyear.normalized_start == "--12-12"
    assert d_noyear.date_known is False

    iv1 = normalize_temporal_expression("Between 10 AM and 11 AM")
    assert iv1.precision == "interval"
    assert iv1.normalized_start == "10:00"
    assert iv1.normalized_end == "11:00"

    iv2 = normalize_temporal_expression("10:30-11:00 AM")
    assert iv2.precision == "interval"
    assert iv2.normalized_start == "10:30"
    assert iv2.normalized_end == "11:00"

    rel1 = normalize_temporal_expression("the previous evening")
    assert rel1.precision == "relative"
    assert rel1.normalized_start is None
    assert rel1.sort_key is None

    rel2 = normalize_temporal_expression("before the discovery")
    assert rel2.precision == "relative"
    assert rel2.sort_key is None

    unk = normalize_temporal_expression("time unknown")
    assert unk.precision == "unknown"
    assert unk.normalized_start is None
    assert unk.sort_key is None


def test_c5_ordering_overlaps_unresolved_and_conflicting_accounts(tmp_path: Path) -> None:
    with InvestigationWorkspace(tmp_path / "ws") as ws:
        ctx = CaseContextService(ws)
        ctx.create_case("CASE-TL", "Timeline Ordering Case")
        ctx.add_note("CASE-TL", "Witness A saw suspect at 21:30. Witness B saw suspect at 22:15.")

        # Interval 21:00-22:00 overlaps 21:30; conflicting 22:15 preserved separately
        ctx.create_context_record(
            "CASE-TL",
            "temporal_information",
            "Witness A saw suspect at 21:30",
            attribution="Witness A",
            source_note_ref="notes.N1",
            temporal_expression="21:30",
            temporal_precision="exact",
        )
        ctx.create_context_record(
            "CASE-TL",
            "temporal_information",
            "Witness B saw suspect at 22:15",
            attribution="Witness B",
            source_note_ref="notes.N1",
            temporal_expression="22:15",
            temporal_precision="exact",
        )
        ctx.create_context_record(
            "CASE-TL",
            "temporal_information",
            "Movement window between 21:00 and 22:00",
            attribution="Officer",
            source_note_ref="notes.N1",
            temporal_expression="between 21:00 and 22:00",
            temporal_precision="interval",
        )
        ctx.create_context_record(
            "CASE-TL",
            "temporal_information",
            "Glass heard the previous evening",
            attribution="Neighbor",
            source_note_ref="notes.N1",
            temporal_expression="the previous evening",
            temporal_precision="relative",
        )

        tl = TimelineService(ws)
        view = tl.regenerate_timeline("CASE-TL")
        assert len(view.ordered_events) == 3
        assert [e.normalized_start for e in view.ordered_events] == ["21:00", "21:30", "22:15"]
        assert len(view.unresolved_events) == 1
        assert view.unresolved_events[0].temporal_precision == "relative"
        assert len(view.overlapping_pairs) == 1
        assert {view.ordered_events[0].ref, view.ordered_events[1].ref} == set(view.overlapping_pairs[0])

        # Conflicting accounts both active with distinct attributions
        attributions = {e.attribution for e in view.ordered_events}
        assert "Witness A" in attributions and "Witness B" in attributions

        text = format_timeline_text(view)
        assert "Chronological Events:" in text
        assert "Unresolved event times:" in text
        assert "Overlapping Temporal Windows:" in text


def _make_solid_png(width: int, height: int, rgb: tuple[int, int, int] = (40, 80, 120)) -> bytes:
    sig = b"\x89PNG\r\n\x1a\n"
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    ihdr = struct.pack(">I", 13) + b"IHDR" + ihdr_data + struct.pack(">I", zlib.crc32(b"IHDR" + ihdr_data))
    row = b"\x00" + bytes(rgb) * width
    compressed = zlib.compress(row * height)
    idat = struct.pack(">I", len(compressed)) + b"IDAT" + compressed + struct.pack(">I", zlib.crc32(b"IDAT" + compressed))
    iend = struct.pack(">I", 0) + b"IEND" + struct.pack(">I", zlib.crc32(b"IEND"))
    return sig + ihdr + idat + iend


def test_c5_source_firewall_and_evidence_filtering(tmp_path: Path) -> None:
    img_path = tmp_path / "p.png"
    img_path.write_bytes(_make_solid_png(80, 60))
    with InvestigationWorkspace(tmp_path / "ws") as ws:
        ctx = CaseContextService(ws)
        ctx.create_case("CASE-FW", "Firewall Case")
        ctx.add_note("CASE-FW", "Knife seen at 20:00 near door.")

        # Seed photo + SAM3 detections + confirmed evidence.E1 + unreviewed detection
        bridge = VisualPersistenceBridge(ws, ctx)
        yolo_svc = bridge.create_detection_service(StubDetectorBackend())
        photo = yolo_svc.register_photo("CASE-FW", img_path)
        vocab = load_vocabulary()
        run_res = yolo_svc.run_sam3_worker("CASE-FW", photo.photo_id, StubSAM3Worker(vocab), vocabulary=vocab)
        c_conf, c_unrev = run_res.candidates[0], run_res.candidates[1]
        yolo_svc.confirm_detection("CASE-FW", c_conf.ref)
        ev1, _ = yolo_svc.promote_detection_to_evidence("CASE-FW", c_conf.ref, label="Knife")

        # Pending & rejected extraction candidates must NOT produce timeline events
        stub = StubExtractionBackend(
            response_payload={
                "source_ref": "notes.N1",
                "source_revision": 1,
                "candidates": [
                    {
                        "category": "temporal_information",
                        "content": "Pending candidate at 20:00",
                        "source_excerpt": "at 20:00",
                        "temporal_information": {
                            "original_expression": "at 20:00",
                            "normalized_time": "20:00",
                            "precision": "exact",
                        },
                        "evidence_refs": [],
                    }
                ],
            }
        )
        ext = ContextExtractionService(ws, ctx, stub)
        ext.extract_note("CASE-FW", "notes.N1")

        # Seed analysis_runs & analysis_findings -> must NOT produce timeline events
        with ws.db.transaction() as conn:
            conn.execute(
                "INSERT INTO analysis_runs (analysis_id, case_id, context_hash, status, gate_status, created_at) VALUES ('AN1', 'CASE-FW', 'h', 'success', 'gate_evaluated', '2026-12-12T00:00:00Z')"
            )
            conn.execute(
                "INSERT INTO analysis_findings (finding_id, case_id, analysis_id, engine, category_or_rule, severity, summary, reasoning, created_at) VALUES ('F1', 'CASE-FW', 'AN1', 'tier_b', 'timeline_contradiction', 'low', 'sum', 'reason', '2026-12-12T00:00:00Z')"
            )

        tl = TimelineService(ws)
        assert len(tl.regenerate_timeline("CASE-FW").ordered_events) == 0

        # Active ContextRecord linked to both evidence.E1 and unreviewed detection -> only evidence.E1 kept
        rec = ctx.create_context_record(
            "CASE-FW",
            "temporal_information",
            "Knife observed at 20:00",
            source_note_ref="notes.N1",
            temporal_expression="at 20:00",
            temporal_precision="exact",
            references=[("evidence", ev1.ref), ("detection", c_unrev.ref)],
        )
        view = tl.regenerate_timeline("CASE-FW")
        assert len(view.ordered_events) == 1
        ev = view.ordered_events[0]
        assert ev.source_context_ref == rec.ref
        assert ev.evidence_refs == (ev1.ref,)


def test_c5_regeneration_stability_stale_supersede_restart_and_isolation(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    with InvestigationWorkspace(ws_root) as ws:
        ctx = CaseContextService(ws)
        ctx.create_case("CASE-REG", "Regeneration Case")
        ctx.create_case("CASE-OTHER", "Other Case")
        ctx.add_note("CASE-REG", "Door opened at 21:00.")
        ctx.add_note("CASE-OTHER", "Other event at 21:00.")

        rec1 = ctx.create_context_record(
            "CASE-REG",
            "temporal_information",
            "Door opened at 21:00",
            source_note_ref="notes.N1",
            temporal_expression="21:00",
            temporal_precision="exact",
        )
        ctx.create_context_record(
            "CASE-OTHER",
            "temporal_information",
            "Other event at 21:00",
            source_note_ref="notes.N1",
            temporal_expression="21:00",
            temporal_precision="exact",
        )

        tl = TimelineService(ws)
        v1 = tl.regenerate_timeline("CASE-REG")
        v2 = tl.regenerate_timeline("CASE-REG")
        assert len(v1.ordered_events) == 1
        assert v1.ordered_events[0].ref == "timeline.T1"
        assert v2.ordered_events[0].ref == "timeline.T1"
        assert len(tl.list_events("CASE-REG", include_inactive=True)) == 1

        # Edit originating note -> C2 marks timeline.T1 stale
        ctx.edit_note("CASE-REG", "notes.N1", "Door opened at 21:10.")
        stale_view = tl.get_timeline("CASE-REG")
        assert len(stale_view.stale_events) == 1
        assert stale_view.stale_events[0].ref == "timeline.T1"

        # Update context record & regenerate -> refreshes SAME timeline.T1 to active
        ctx.update_context_record(
            "CASE-REG",
            rec1.ref,
            content="Door opened at 21:10",
            temporal_expression="21:10",
        )
        refreshed = tl.regenerate_timeline("CASE-REG")
        assert len(refreshed.stale_events) == 0
        assert refreshed.ordered_events[0].ref == "timeline.T1"
        assert refreshed.ordered_events[0].normalized_start == "21:10"

        # Withdraw context.C1 -> marks timeline.T1 superseded; new record allocates timeline.T2
        ctx.withdraw_context_record("CASE-REG", rec1.ref)
        sup_view = tl.regenerate_timeline("CASE-REG")
        assert len(sup_view.superseded_events) == 1
        assert sup_view.superseded_events[0].ref == "timeline.T1"

        ctx.create_context_record(
            "CASE-REG",
            "temporal_information",
            "Follow-up event at 22:00",
            source_note_ref="notes.N1",
            temporal_expression="22:00",
            temporal_precision="exact",
        )
        new_view = tl.regenerate_timeline("CASE-REG")
        assert [e.ref for e in new_view.ordered_events] == ["timeline.T2"]
        assert len(tl.get_timeline("CASE-OTHER").ordered_events) == 0

    # Restart durability & zero src.llm/httpx imports
    with InvestigationWorkspace(ws_root) as ws2:
        tl2 = TimelineService(ws2)
        reloaded = tl2.get_timeline("CASE-REG")
        assert [e.ref for e in reloaded.ordered_events] == ["timeline.T2"]
        assert [e.ref for e in reloaded.superseded_events] == ["timeline.T1"]

    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import sys, src.timeline; assert 'src.llm' not in sys.modules and 'httpx' not in sys.modules; print('TIMELINE_ISOLATED_OK')",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "TIMELINE_ISOLATED_OK" in proc.stdout
