"""Offline end-to-end tests for Phase C7 Integrated Investigator Workflow CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from src.case_context import (
    CaseContextService,
    InvestigationCLI,
    StubExtractionBackend,
)
from src.llm import LLMClient, LLMConfig
from src.persistence import InvestigationWorkspace

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_scripted_io(responses: list[str]):
    it = iter(responses)
    outputs: list[str] = []

    def _input(prompt: str) -> str:
        try:
            return next(it)
        except StopIteration as exc:
            raise EOFError(f"Ran out of scripted inputs at prompt: {prompt}") from exc

    def _output(line: str) -> None:
        outputs.append(line)

    return _input, _output, outputs


def test_c7_cli_help_and_dynamic_menu_resilience(tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "src.case_context", "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--workspace-dir" in proc.stdout
    assert "--extraction-stub" in proc.stdout
    assert "--tier-a-only" in proc.stdout
    assert "--groq" in proc.stdout

    # Edge-case & resilience test (no case open -> case-scoped actions hidden)
    with InvestigationWorkspace(tmp_path / "ws") as ws:
        inp, out, lines = _make_scripted_io([
            "99",           # invalid choice
            "6",            # unavailable when no case open
            "2", "NO_CASE", # nonexistent case
            "0",            # exit
        ])
        cli = InvestigationCLI(ws, input_fn=inp, output_fn=out)
        assert [c for c, _ in cli.available_actions()] == ["1", "2", "3", "0"]
        assert cli.run() == 0
        joined = "\n".join(lines)
        assert "Invalid or unavailable menu choice" in joined
        assert "not found" in joined

        # Extraction with no backend configured -> explicit offline guidance
        CaseContextService(ws).create_case("C-NOBACK", "Manual Only Case")
        inp2, out2, lines2 = _make_scripted_io([
            "6",  # extract without backend
            "0",
        ])
        cli2 = InvestigationCLI(ws, active_case_id="C-NOBACK", input_fn=inp2, output_fn=out2)
        assert len(cli2.available_actions()) == 13
        assert cli2.run() == 0
        assert "No extraction backend is configured" in "\n".join(lines2)


def test_c7_full_eight_step_workflow_and_restart_durability(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    note_text = (
        "Wallet recovered around 10:15 AM near the hallway table. "
        "Neighbour reported hearing an argument during the previous evening."
    )

    stub = StubExtractionBackend(
        response_payload={
            "source_ref": "notes.N1",
            "source_revision": 1,
            "candidates": [
                {
                    "category": "temporal_information",
                    "content": "Wallet recovered around 10:15 AM.",
                    "attribution": "Investigator",
                    "source_excerpt": "Wallet recovered around 10:15 AM",
                    "temporal_information": {
                        "original_expression": "around 10:15 AM",
                        "normalized_time": "10:15",
                        "precision": "approximate",
                    },
                    "evidence_refs": ["evidence.E1"],
                },
                {
                    "category": "witness_statement",
                    "content": "Neighbour reported argument during the previous evening.",
                    "attribution": "Neighbour",
                    "source_excerpt": "Neighbour reported hearing an argument during the previous evening.",
                    "temporal_information": {
                        "original_expression": "during the previous evening",
                        "normalized_time": None,
                        "precision": "relative",
                    },
                    "evidence_refs": [],
                },
                {
                    "category": "hypothesis",
                    "content": "Speculative candidate to reject.",
                    "attribution": "Investigator",
                    "source_excerpt": "near the hallway table",
                    "temporal_information": None,
                    "evidence_refs": [],
                },
            ],
        }
    )

    def _mock_groq(req: httpx.Request) -> httpx.Response:
        payload = {
            "suggestions": [
                {
                    "type": "contextual_contradiction",
                    "severity": "medium",
                    "summary": "Review wallet recovery context (notes.N1) against evidence.E1.",
                    "evidence_refs": ["notes.N1", "evidence.E1"],
                    "reasoning": "Cross-check notes.N1 narrative against confirmed evidence.E1.",
                    "suggested_action": "Confirm hallway table chain-of-custody log.",
                }
            ]
        }
        return httpx.Response(
            200,
            json={
                "model": "openai/gpt-oss-120b",
                "choices": [{"message": {"content": json.dumps(payload)}}],
                "usage": {"prompt_tokens": 80, "completion_tokens": 40, "total_tokens": 120},
            },
        )

    cfg = LLMConfig(provider="groq", model="openai/gpt-oss-120b", api_key="gsk_cli_mock")
    anl_client = LLMClient(config=cfg, http_client=httpx.Client(transport=httpx.MockTransport(_mock_groq)))

    try:
        with InvestigationWorkspace(ws_root) as ws:
            scripted = [
                # 1. Create investigation
                "1", "CASE-CLI-01", "Hallway Wallet Case", "Wallet found in hallway", "Belagavi", "hallway",
                # 4. Record note
                "4", "a", "observation", note_text,
                # 8. Create manual confirmed evidence.E1
                "8", "m", "leather wallet", "Recovered near hallway table",
                # 6. Extract structured context from notes.N1
                "6", "notes.N1",
                # 7. Review 3 pending candidates: accept 1st, correct 2nd, reject 3rd
                "7",
                "accept",
                "correct", "", "Neighbour reported loud argument during the previous evening.", "Clarified wording",
                "reject", "Too speculative",
                # 8. Associate context.C2 with evidence.E1
                "8", "l", "context.C2", "evidence", "evidence.E1",
                # 9. Generate & view deterministic timeline
                "9",
                # 10. Run Tier A analysis + mocked Tier B contextual_contradiction
                "10", "tier_a",
                "10", "contextual_contradiction",
                # 11. Review investigation results
                "11",
                # 12. Verify workspace integrity
                "12",
                # 0. Exit
                "0",
            ]
            inp, out, lines = _make_scripted_io(scripted)
            cli = InvestigationCLI(
                ws,
                actor="det_cli",
                extraction_backend=stub,
                analysis_client=anl_client,
                input_fn=inp,
                output_fn=out,
            )
            assert cli.run() == 0
            joined = "\n".join(lines)
            assert "Created and opened case 'CASE-CLI-01'" in joined
            assert "Recorded notes.N1" in joined
            assert "Created confirmed manual evidence evidence.E1" in joined
            assert "Accepted as context.C1" in joined
            assert "Corrected and committed as context.C2" in joined
            assert "Rejected candidate" in joined
            assert "Chronological Events:" in joined
            assert "Unresolved event times:" in joined
            assert "Analysis ANL001 completed: result_state=tier_a_only" in joined
            assert "Analysis ANL002 completed: result_state=findings_returned" in joined
            assert "Workspace integrity ok=True" in joined
    finally:
        anl_client.close()

    # Simulate application restart with brand-new InvestigationWorkspace & CLI
    with InvestigationWorkspace(ws_root) as ws2:
        restart_script = [
            "2", "CASE-CLI-01",
            "11",
            "9",
            "0",
        ]
        inp2, out2, lines2 = _make_scripted_io(restart_script)
        cli2 = InvestigationCLI(ws2, input_fn=inp2, output_fn=out2)
        assert cli2.run() == 0
        restarted_out = "\n".join(lines2)
        assert "Opened case 'CASE-CLI-01'" in restarted_out
        assert "Notes: 1 | Active Context: 2 | Evidence: 1 | Timeline Active: 2" in restarted_out
        assert "[ANL002] contextual_contradiction -> findings_returned (CURRENT" in restarted_out
        assert "Speculative candidate to reject" not in restarted_out
        assert "timeline.T1" in restarted_out
        assert "timeline.T2" in restarted_out
