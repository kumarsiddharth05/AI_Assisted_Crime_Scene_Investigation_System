"""Offline C8.5 end-to-end synthetic investigation lifecycle integration test."""

from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path

import httpx

from src.analysis.refs import resolve_ref
from src.case_context import (
    CaseAnalysisService,
    CaseContextPromptBuilder,
    CaseContextService,
    ContextExtractionService,
    StubExtractionBackend,
    VisualPersistenceBridge,
)
from src.llm import LLMClient, LLMConfig
from src.persistence import InvestigationWorkspace
from src.timeline import TimelineService
from src.yolo import StubDetectorBackend, StubSAM3Worker, load_vocabulary


def _make_solid_png(width: int, height: int, rgb: tuple[int, int, int] = (40, 80, 120)) -> bytes:
    sig = b"\x89PNG\r\n\x1a\n"
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    ihdr = struct.pack(">I", 13) + b"IHDR" + ihdr_data + struct.pack(">I", zlib.crc32(b"IHDR" + ihdr_data))
    row = b"\x00" + bytes(rgb) * width
    compressed = zlib.compress(row * height)
    idat = struct.pack(">I", len(compressed)) + b"IDAT" + compressed + struct.pack(">I", zlib.crc32(b"IDAT" + compressed))
    iend = struct.pack(">I", 0) + b"IEND" + struct.pack(">I", zlib.crc32(b"IEND"))
    return sig + ihdr + idat + iend


def test_c8_5_complete_end_to_end_synthetic_investigation(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    backup_dir = tmp_path / "backup"
    restored_root = tmp_path / "restored"
    img_path = tmp_path / "scene.png"
    img_path.write_bytes(_make_solid_png(120, 90))

    with InvestigationWorkspace(ws_root) as ws:
        ctx_svc = CaseContextService(ws)

        # 1. Create investigation + Case B isolation twin
        ctx_svc.create_case(
            "CASE-E2E-001",
            "Study & Hallway Burglary",
            case_type="burglary",
            location="Belagavi",
            rooms_covered=["hallway"],
        )
        ctx_svc.create_case("CASE-E2E-002", "Isolated Twin Case")
        ctx_svc.add_note("CASE-E2E-002", "Twin case confidential note.")

        # 2. Visual evidence pipeline on SQLite
        bridge = VisualPersistenceBridge(ws, ctx_svc)
        yolo_svc = bridge.create_detection_service(StubDetectorBackend())
        photo = yolo_svc.register_photo("CASE-E2E-001", img_path, room="hallway")
        orig_sha = photo.sha256

        vocab = load_vocabulary()
        sam_res = yolo_svc.run_sam3_worker(
            "CASE-E2E-001", photo.photo_id, StubSAM3Worker(vocab), vocabulary=vocab, generate_preview=True, show_masks=True
        )
        c1, c2, c3 = sam_res.candidates[0], sam_res.candidates[1], sam_res.candidates[2]
        yolo_svc.confirm_detection("CASE-E2E-001", c1.ref, reviewer_id="det_e2e")
        ev1, _ = yolo_svc.promote_detection_to_evidence(
            "CASE-E2E-001", c1.ref, label="Leather wallet", created_by="det_e2e"
        )
        yolo_svc.dismiss_detection("CASE-E2E-001", c2.ref, reason="Shadow artifact", reviewer_id="det_e2e")
        assert bridge.yolo_store.verify_photo_integrity("CASE-E2E-001", photo.photo_id) is True
        assert bridge.yolo_store.verify_candidate_mask_integrity("CASE-E2E-001", c1.ref) is True

        # 3. Save investigator notes & revise note N1
        ctx_svc.add_note("CASE-E2E-001", "Initial draft note.")
        n1_v2 = ctx_svc.edit_note(
            "CASE-E2E-001",
            "notes.N1",
            (
                "Wallet (evidence.E1) recovered at 21:30. "
                "Reddish stain near sofa; composition remains unknown. "
                "Neighbor heard commotion during the previous evening."
            ),
            change_reason="Added stain & neighbor details",
        )
        assert n1_v2.current_revision == 2
        revs = ctx_svc.list_note_revisions("CASE-E2E-001", "notes.N1")
        assert len(revs) == 2 and revs[0].content_sha256 != revs[1].content_sha256

        n2 = ctx_svc.add_note("CASE-E2E-001", "Guard logged departure at 22:15.")

        # 4. Extract structured candidates from notes.N1 rev 2 and notes.N2 rev 1
        class _DynamicStub(StubExtractionBackend):
            def extract(self, payload, *, note_content: str):
                target = payload["target_note"]
                if target["source_ref"] == "notes.N1":
                    self._response_payload = {
                        "source_ref": "notes.N1",
                        "source_revision": 2,
                        "candidates": [
                            {
                                "category": "temporal_information",
                                "content": "Wallet recovered at 21:30.",
                                "attribution": "Investigator",
                                "source_excerpt": "Wallet (evidence.E1) recovered at 21:30.",
                                "temporal_information": {
                                    "original_expression": "at 21:30",
                                    "normalized_time": "21:30",
                                    "precision": "exact",
                                },
                                "evidence_refs": ["evidence.E1"],
                            },
                            {
                                "category": "uncertainty",
                                "content": "Reddish stain near sofa; composition unknown.",
                                "attribution": "Investigator",
                                "source_excerpt": "Reddish stain near sofa; composition remains unknown.",
                                "temporal_information": None,
                                "evidence_refs": [],
                            },
                            {
                                "category": "witness_statement",
                                "content": "Neighbor heard commotion during the previous evening.",
                                "attribution": "Neighbor",
                                "source_excerpt": "Neighbor heard commotion during the previous evening.",
                                "temporal_information": {
                                    "original_expression": "during the previous evening",
                                    "normalized_time": None,
                                    "precision": "relative",
                                },
                                "evidence_refs": [],
                            },
                            {
                                "category": "hypothesis",
                                "content": "Noisy speculative hypothesis.",
                                "attribution": "Investigator",
                                "source_excerpt": "near sofa",
                                "temporal_information": None,
                                "evidence_refs": [],
                            },
                        ],
                    }
                else:
                    self._response_payload = {
                        "source_ref": "notes.N2",
                        "source_revision": 1,
                        "candidates": [
                            {
                                "category": "temporal_information",
                                "content": "Guard logged departure at 22:15.",
                                "attribution": "Guard",
                                "source_excerpt": "Guard logged departure at 22:15.",
                                "temporal_information": {
                                    "original_expression": "at 22:15",
                                    "normalized_time": "22:15",
                                    "precision": "exact",
                                },
                                "evidence_refs": [],
                            }
                        ],
                    }
                return super().extract(payload, note_content=note_content)

        ext_svc = ContextExtractionService(ws, ctx_svc, _DynamicStub())
        r_n1 = ext_svc.extract_note("CASE-E2E-001", "notes.N1")
        r_n2 = ext_svc.extract_note("CASE-E2E-001", "notes.N2")

        # 5. Investigator verification: accept obs + witness + N2, correct stain, reject noisy hypothesis
        c_obs, c_stain, c_wit, c_hyp = r_n1.candidates
        acc_obs = ext_svc.accept_candidate("CASE-E2E-001", c_obs.candidate_id, actor="det_e2e")
        ext_svc.correct_candidate(
            "CASE-E2E-001",
            c_stain.candidate_id,
            actor="det_e2e",
            content="Unverified reddish stain near sofa; lab test pending.",
            reason="Clarified lab status",
        )
        acc_wit = ext_svc.accept_candidate("CASE-E2E-001", c_wit.candidate_id, actor="det_e2e")
        ext_svc.reject_candidate("CASE-E2E-001", c_hyp.candidate_id, actor="det_e2e", reason="Speculative")
        ext_svc.accept_candidate("CASE-E2E-001", r_n2.candidates[0].candidate_id, actor="det_e2e")

        # 6. Visual association: confirmed evidence vs unreviewed detection notice
        assoc_ev = bridge.associate_context_with_visual("CASE-E2E-001", acc_wit.ref, "evidence", ev1.ref)
        assert assoc_ev.is_unreviewed_candidate is False
        assoc_det = bridge.associate_context_with_visual("CASE-E2E-001", acc_obs.ref, "detection", c3.ref)
        assert assoc_det.is_unreviewed_candidate is True

        # 7. Generate deterministic timeline
        tl_svc = TimelineService(ws)
        tl_view = tl_svc.regenerate_timeline("CASE-E2E-001")
        assert len(tl_view.ordered_events) == 2
        assert [e.normalized_start for e in tl_view.ordered_events] == ["21:30", "22:15"]
        assert len(tl_view.unresolved_events) == 1
        assert tl_svc.regenerate_timeline("CASE-E2E-001").ordered_events == tl_view.ordered_events

        # 8. Construct & validate analytical JSON
        builder = CaseContextPromptBuilder(ws, default_token_budget=4000)
        built = builder.build_case_context("CASE-E2E-001")
        cc = built.case_context
        serialized = json.dumps(cc)
        assert cc["map"] == {"evidence_positions_summary": []}
        assert "Noisy speculative hypothesis" not in serialized
        assert "Twin case confidential note" not in serialized
        assert "mask_ref" not in serialized and "mask_sha256" not in serialized
        assert built.estimated_tokens <= 4000
        assert resolve_ref(cc, "timeline.T1") is not None
        assert resolve_ref(cc, "evidence.E1") is not None

        # 9. Execute frozen analysis pipeline & persist findings
        def _mock_groq(req: httpx.Request) -> httpx.Response:
            payload = {
                "suggestions": [
                    {
                        "type": "timeline_contradiction",
                        "severity": "high",
                        "summary": "Review wallet recovery (timeline.T1, 21:30) vs guard departure (timeline.T3, 22:15).",
                        "evidence_refs": ["timeline.T1", "timeline.T3"],
                        "reasoning": "notes.N1 reports 21:30 recovery while notes.N2 reports 22:15 departure.",
                        "suggested_action": "Verify both timestamps against dispatch log.",
                    }
                ]
            }
            return httpx.Response(
                200,
                json={
                    "model": "openai/gpt-oss-120b",
                    "choices": [{"message": {"content": json.dumps(payload)}}],
                    "usage": {"prompt_tokens": 90, "completion_tokens": 45, "total_tokens": 135},
                },
            )

        cfg = LLMConfig(provider="groq", model="openai/gpt-oss-120b", api_key="gsk_e2e_mock")
        client = LLMClient(config=cfg, http_client=httpx.Client(transport=httpx.MockTransport(_mock_groq)))
        try:
            anl_svc = CaseAnalysisService(ws, prompt_builder=builder)
            ctx_before = len(ctx_svc.list_context_records("CASE-E2E-001"))
            anl_run = anl_svc.run_analysis(
                "CASE-E2E-001", tier_b_types=["timeline_contradiction"], client=client, actor="det_e2e"
            )
            assert len(ctx_svc.list_context_records("CASE-E2E-001")) == ctx_before
        finally:
            client.close()

        assert anl_run.result_state == "findings_returned"
        assert {f["rule"] for f in anl_run.tier_a_flags} >= {"A1", "A8"}
        assert len(anl_run.findings) == 1

        # 10. Hot backup & restore
        ws.create_backup(backup_dir)

    # 11. Simulate full application restart on BOTH original and restored workspaces
    for target_root in (ws_root, restored_root):
        if target_root == restored_root:
            ws_check = InvestigationWorkspace.restore_backup(backup_dir, restored_root)
        else:
            ws_check = InvestigationWorkspace(ws_root)

        with ws_check:
            assert ws_check.verify_workspace_integrity(raise_on_error=True)["ok"] is True
            ctx_re = CaseContextService(ws_check)
            bridge_re = VisualPersistenceBridge(ws_check, ctx_re)
            tl_re = TimelineService(ws_check)
            anl_re = CaseAnalysisService(ws_check)

            assert ctx_re.open_case("CASE-E2E-001").title == "Study & Hallway Burglary"
            assert len(ctx_re.list_note_revisions("CASE-E2E-001", "notes.N1")) == 2
            assert len(ctx_re.list_context_records("CASE-E2E-001")) == 4
            assert bridge_re.yolo_store.get_photo("CASE-E2E-001", "P1").sha256 == orig_sha
            assert bridge_re.yolo_store.verify_candidate_mask_integrity("CASE-E2E-001", "photos.P1.d1") is True
            assert len(tl_re.get_timeline("CASE-E2E-001").ordered_events) == 2
            runs = anl_re.list_analysis_runs("CASE-E2E-001")
            assert len(runs) == 1 and runs[0].is_current_state is True
            # Case B isolation check
            assert len(tl_re.get_timeline("CASE-E2E-002").ordered_events) == 0
