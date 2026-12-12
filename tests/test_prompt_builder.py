"""Offline tests for Phase C6 Prompt Builder & Analytical Integration."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import httpx
import pytest

from src.analysis.refs import resolve_ref
from src.case_context import (
    CaseAnalysisService,
    CaseContextPromptBuilder,
    CaseContextService,
    ContextExtractionService,
    StubExtractionBackend,
    TokenBudgetExceededError,
    VisualPersistenceBridge,
)
from src.llm import LLMClient, LLMConfig
from src.persistence import InvestigationWorkspace
from src.timeline import TimelineService
from src.yolo import StubDetectorBackend, StubSAM3Worker, load_vocabulary

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_solid_png(width: int, height: int, rgb: tuple[int, int, int] = (40, 80, 120)) -> bytes:
    sig = b"\x89PNG\r\n\x1a\n"
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    ihdr = struct.pack(">I", 13) + b"IHDR" + ihdr_data + struct.pack(">I", zlib.crc32(b"IHDR" + ihdr_data))
    row = b"\x00" + bytes(rgb) * width
    compressed = zlib.compress(row * height)
    idat = struct.pack(">I", len(compressed)) + b"IDAT" + compressed + struct.pack(">I", zlib.crc32(b"IDAT" + compressed))
    iend = struct.pack(">I", 0) + b"IEND" + struct.pack(">I", zlib.crc32(b"IEND"))
    return sig + ihdr + idat + iend


def test_c6_build_case_context_firewall_and_token_budget(tmp_path: Path) -> None:
    img_path = tmp_path / "scene.png"
    img_path.write_bytes(_make_solid_png(120, 90))

    with InvestigationWorkspace(tmp_path / "ws") as ws:
        ctx_svc = CaseContextService(ws)
        ctx_svc.create_case("CASE-A", "Study Break-In", case_type="burglary", rooms_covered=["study"])
        ctx_svc.create_case("CASE-B", "Other Case")
        ctx_svc.add_note("CASE-B", "Cross-case secret note at 19:00.")

        n1 = ctx_svc.add_note("CASE-A", "Witness A saw suspect at 21:30 near the door.")
        n_arch = ctx_svc.add_note("CASE-A", "Archived note that must be excluded.")
        ctx_svc.archive_note("CASE-A", n_arch.ref)

        bridge = VisualPersistenceBridge(ws, ctx_svc)
        yolo_svc = bridge.create_detection_service(StubDetectorBackend())
        photo = yolo_svc.register_photo("CASE-A", img_path, room="kitchen")
        vocab = load_vocabulary()
        run_res = yolo_svc.run_sam3_worker("CASE-A", photo.photo_id, StubSAM3Worker(vocab), vocabulary=vocab)
        yolo_svc.confirm_detection("CASE-A", run_res.candidates[0].ref)
        ev1, _ = yolo_svc.promote_detection_to_evidence("CASE-A", run_res.candidates[0].ref, label="Knife")

        # Active & withdrawn context records + pending extraction candidate
        ctx_svc.create_context_record(
            "CASE-A",
            "temporal_information",
            "Witness A saw suspect at 21:30",
            attribution="Witness A",
            source_note_ref=n1.ref,
            temporal_expression="21:30",
            temporal_precision="exact",
            references=[("evidence", ev1.ref)],
        )
        withdrawn = ctx_svc.create_context_record(
            "CASE-A",
            "temporal_information",
            "Withdrawn time 23:59",
            source_note_ref=n1.ref,
            temporal_expression="23:59",
            temporal_precision="exact",
        )
        ctx_svc.withdraw_context_record("CASE-A", withdrawn.ref)

        ext = ContextExtractionService(
            ws,
            ctx_svc,
            StubExtractionBackend(
                response_payload={
                    "source_ref": "notes.N1",
                    "source_revision": 1,
                    "candidates": [
                        {
                            "category": "observation",
                            "content": "PENDING CANDIDATE MUST NOT APPEAR",
                            "source_excerpt": "near the door",
                            "temporal_information": None,
                            "evidence_refs": [],
                        }
                    ],
                }
            ),
        )
        ext.extract_note("CASE-A", "notes.N1")

        tl_svc = TimelineService(ws)
        tl_svc.regenerate_timeline("CASE-A")

        builder = CaseContextPromptBuilder(ws, default_token_budget=4000)
        built = builder.build_case_context("CASE-A")
        cc = built.case_context
        serialized = json.dumps(cc)

        assert cc["map"] == {"evidence_positions_summary": []}
        assert sorted(cc["case"]["rooms_covered"]) == ["kitchen", "study"]
        assert [n["ref"] for n in cc["notes"]] == ["notes.N1"]
        assert [t["ref"] for t in cc["timeline"]] == ["timeline.T1"]
        assert "PENDING CANDIDATE MUST NOT APPEAR" not in serialized
        assert "Withdrawn time 23:59" not in serialized
        assert "Archived note that must be excluded" not in serialized
        assert "Cross-case secret note" not in serialized
        assert "mask_ref" not in serialized and "mask_sha256" not in serialized
        assert resolve_ref(cc, "photos.P1") is not None
        assert resolve_ref(cc, "evidence.E1") is not None
        assert resolve_ref(cc, "timeline.T1") is not None

        # Token budget enforcement without silent truncation
        with pytest.raises(TokenBudgetExceededError) as exc_info:
            builder.build_case_context("CASE-A", token_budget=20, enforce_budget=True)
        assert exc_info.value.estimated_tokens > 20
        assert "notes" in exc_info.value.section_breakdown

        soft = builder.build_case_context("CASE-A", token_budget=20, enforce_budget=False)
        assert soft.budget_exceeded is True
        assert soft.case_context == cc
        assert len(soft.warnings) >= 1


def test_c6_analysis_service_tier_a_mocked_tier_b_immutability_and_restart(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    img_path = tmp_path / "scene.png"
    img_path.write_bytes(_make_solid_png(80, 60))

    with InvestigationWorkspace(ws_root) as ws:
        ctx_svc = CaseContextService(ws)
        ctx_svc.create_case("CASE-ANL", "Timeline Conflict Case", rooms_covered=["hallway"])
        n1 = ctx_svc.add_note(
            "CASE-ANL",
            "Witness A stated police arrived at 21:40. Officer B recorded arrival at 22:10.",
        )

        # Add unreviewed detection and manual evidence to trigger A1 + A8 in Tier A
        bridge = VisualPersistenceBridge(ws, ctx_svc)
        yolo_svc = bridge.create_detection_service(StubDetectorBackend())
        photo = yolo_svc.register_photo("CASE-ANL", img_path, room="hallway")
        vocab = load_vocabulary()
        yolo_svc.run_sam3_worker("CASE-ANL", photo.photo_id, StubSAM3Worker(vocab), vocabulary=vocab)
        yolo_svc.create_manual_evidence("CASE-ANL", label="Crowbar", description="Hallway floor")

        ctx_svc.create_context_record(
            "CASE-ANL",
            "temporal_information",
            "Witness A stated police arrived at 21:40",
            attribution="Witness A",
            source_note_ref=n1.ref,
            temporal_expression="21:40",
            temporal_precision="exact",
        )
        ctx_svc.create_context_record(
            "CASE-ANL",
            "temporal_information",
            "Officer B recorded arrival at 22:10",
            attribution="Officer B",
            source_note_ref=n1.ref,
            temporal_expression="22:10",
            temporal_precision="exact",
        )
        TimelineService(ws).regenerate_timeline("CASE-ANL")

        analysis_svc = CaseAnalysisService(ws)

        # 1. Tier A only
        tier_a_run = analysis_svc.run_analysis("CASE-ANL", tier_a_only=True, actor="det_1")
        assert tier_a_run.analysis_id == "ANL001"
        assert tier_a_run.result_state == "tier_a_only"
        assert tier_a_run.is_current_state is True
        rules = {f["rule"] for f in tier_a_run.tier_a_flags}
        assert "A1" in rules
        assert "A8" in rules

        # 2. Mocked Tier B LLM call via frozen LLMClient + httpx.MockTransport
        def _mock_groq(req: httpx.Request) -> httpx.Response:
            payload = {
                "suggestions": [
                    {
                        "type": "timeline_contradiction",
                        "severity": "high",
                        "summary": "Arrival time conflict between timeline.T1 (21:40) and timeline.T2 (22:10).",
                        "evidence_refs": ["timeline.T1", "timeline.T2"],
                        "reasoning": "Witness A (21:40) and Officer B (22:10) give differing arrival times in notes.N1.",
                        "suggested_action": "Reconcile arrival logs with dispatch timestamps.",
                    }
                ]
            }
            return httpx.Response(
                200,
                json={
                    "model": "openai/gpt-oss-120b",
                    "choices": [{"message": {"content": json.dumps(payload)}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
                },
            )

        cfg = LLMConfig(provider="groq", model="openai/gpt-oss-120b", api_key="gsk_mock_only")
        client = LLMClient(config=cfg, http_client=httpx.Client(transport=httpx.MockTransport(_mock_groq)))
        try:
            ctx_count_before = len(ctx_svc.list_context_records("CASE-ANL"))
            tier_b_run = analysis_svc.run_analysis(
                "CASE-ANL",
                tier_b_types=["timeline_contradiction"],
                client=client,
                actor="det_1",
            )
            ctx_count_after = len(ctx_svc.list_context_records("CASE-ANL"))
        finally:
            client.close()

        assert tier_b_run.analysis_id == "ANL002"
        assert tier_b_run.result_state == "findings_returned"
        assert tier_b_run.provider == "groq"
        assert len(tier_b_run.findings) == 1
        assert tier_b_run.findings[0].suggestion_id == "S001"
        assert tier_b_run.is_current_state is True
        # C6.6 authority separation: analysis NEVER mutates context_records
        assert ctx_count_after == ctx_count_before

        # 3. C6.5 Snapshot immutability & historical vs current tracking
        snap_before = json.dumps(tier_b_run.context_snapshot, sort_keys=True)
        ctx_svc.edit_note("CASE-ANL", "notes.N1", "Witness A stated police arrived at 21:45.")
        reloaded_run = analysis_svc.get_analysis_run("CASE-ANL", "ANL002")
        assert reloaded_run.is_current_state is False
        assert json.dumps(reloaded_run.context_snapshot, sort_keys=True) == snap_before
        assert len(reloaded_run.findings) == 1

    # 4. Restart durability + lazy-import check
    with InvestigationWorkspace(ws_root) as ws2:
        anl2 = CaseAnalysisService(ws2)
        runs = anl2.list_analysis_runs("CASE-ANL")
        assert [r.analysis_id for r in runs] == ["ANL001", "ANL002"]
        assert runs[1].is_current_state is False

    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import sys, src.case_context; assert 'src.llm' not in sys.modules and 'httpx' not in sys.modules; print('C6_LAZY_OK')",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "C6_LAZY_OK" in proc.stdout
