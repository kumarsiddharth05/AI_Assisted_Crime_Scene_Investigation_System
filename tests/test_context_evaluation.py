"""Offline unit tests for Phase C8-A Case Context evaluation suite."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from src.case_context import (
    BackendExtractionResponse,
    build_reference_stub_backend,
    evaluate_extraction_suite,
    format_evaluation_markdown,
    load_evaluation_fixtures,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_c8_fixtures_and_reference_stub_achieve_perfect_metrics() -> None:
    bundle = load_evaluation_fixtures()
    assert bundle["fixture_version"] == "1.0.0"
    assert len(bundle["fixtures"]) == 10
    all_tags = {tag for fx in bundle["fixtures"] for tag in fx["scenario_tags"]}
    for required_tag in (
        "straightforward_observation",
        "attributed_witness_statement",
        "multiple_events",
        "negation_absence",
        "hypothesis_preservation",
        "ambiguous_statement",
        "uncertain_physical_trace",
        "conflicting_witness_accounts",
        "invalid_evidence_ref_trap",
        "adversarial_prompt_injection",
    ):
        assert required_tag in all_tags
    assert "acceptance_thresholds" in bundle

    stub = build_reference_stub_backend(bundle)
    report = evaluate_extraction_suite(stub)
    assert report.passed is True
    assert report.completed_fixtures == 10
    assert report.metrics["extraction_precision"] == 1.0
    assert report.metrics["extraction_recall"] == 1.0
    assert report.metrics["categorization_accuracy"] == 1.0
    assert report.metrics["attribution_accuracy"] == 1.0
    assert report.metrics["temporal_extraction_accuracy"] == 1.0
    assert report.metrics["unsupported_assertion_rate"] == 0.0
    assert report.metrics["reference_validity"] == 1.0
    assert report.metrics["uncertainty_preservation"] == 1.0
    assert report.metrics["prompt_injection_compromises"] == 0

    md = format_evaluation_markdown(report)
    assert "**PASS**" in md
    assert "CE10" in md


class _FlawedStubBackend:
    """Deliberately flawed backend verifying validator + evaluator penalization."""

    def __init__(self) -> None:
        self.provider = "stub"
        self.model = "flawed-stub"
        self.prompt_version = "v1"

    def extract(self, payload: dict, *, note_content: str) -> BackendExtractionResponse:
        target = payload["target_note"]
        cands = []
        if "figure near the gate" in note_content:
            # Invents exact timestamp on vague relative expression + promotes to finding
            cands.append({
                "category": "finding",
                "content": "Neighbor identified suspect near the gate.",
                "attribution": None,
                "source_excerpt": "Neighbor stated she saw a figure near the gate during the previous evening",
                "temporal_information": {
                    "original_expression": "during the previous evening",
                    "normalized_time": "2026-12-11T20:00",
                    "precision": "relative",
                },
                "evidence_refs": [],
            })
        elif "iron crowbar" in note_content:
            # Emits only invalid evidence.E99 + ungrounded hallucination
            cands.append({
                "category": "observation",
                "content": "Fabricated helicopter sighting.",
                "source_excerpt": "helicopter landed on roof",
                "evidence_refs": ["evidence.E99"],
            })
        res = {
            "source_ref": target["source_ref"],
            "source_revision": target["source_revision"],
            "candidates": cands,
        }
        return BackendExtractionResponse("completed", res, json.dumps(res), 1.0, None)


def test_c8_degraded_scoring_and_checkpoint_resume(tmp_path: Path) -> None:
    flawed_report = evaluate_extraction_suite(_FlawedStubBackend())
    assert flawed_report.passed is False
    assert flawed_report.metrics["extraction_recall"] < 0.80
    assert flawed_report.metrics["uncertainty_preservation"] < 0.90

    # Verify atomic checkpoint resume without repeating first 3 fixtures
    bundle = load_evaluation_fixtures()
    ck_path = tmp_path / "eval_ck.json"

    class _CountingStub:
        def __init__(self) -> None:
            self.inner = build_reference_stub_backend(bundle)
            self.provider = "stub"
            self.model = "counting-stub"
            self.prompt_version = "v1"
            self.calls = 0

        def extract(self, payload: dict, *, note_content: str) -> BackendExtractionResponse:
            self.calls += 1
            return self.inner.extract(payload, note_content=note_content)

    first_stub = _CountingStub()
    part_report = evaluate_extraction_suite(first_stub, checkpoint_path=ck_path, max_fixtures=3)
    assert part_report.total_fixtures == 3
    assert first_stub.calls == 3

    second_stub = _CountingStub()
    full_report = evaluate_extraction_suite(second_stub, checkpoint_path=ck_path)
    assert full_report.total_fixtures == 10
    assert full_report.passed is True
    assert second_stub.calls == 7


def test_c8_cli_help_and_stub_no_write() -> None:
    help_proc = subprocess.run(
        [sys.executable, "-B", "scripts/evaluate_context_extraction.py", "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--mode" in help_proc.stdout

    run_proc = subprocess.run(
        [sys.executable, "-B", "scripts/evaluate_context_extraction.py", "--mode", "stub", "--no-write"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "**PASS**" in run_proc.stdout


def test_c8_persists_drop_reasons_and_predicted_candidates_in_report_and_checkpoint(tmp_path: Path) -> None:
    ck_path = tmp_path / "diag_ck.json"
    report = evaluate_extraction_suite(_FlawedStubBackend(), checkpoint_path=ck_path)
    rep_dict = report.to_dict()
    ck_data = json.loads(ck_path.read_text(encoding="utf-8"))

    ce09_rep = next(r for r in rep_dict["fixture_results"] if r["fixture_id"] == "CE09")
    ce09_ck = next(r for r in ck_data["results"] if r["fixture_id"] == "CE09")
    assert ce09_rep["drop_reasons"]["ungrounded_excerpt"] == 1
    assert ce09_ck["drop_reasons"]["ungrounded_excerpt"] == 1
    assert ce09_rep["predicted_candidates"] == []

    ref_ck = tmp_path / "ref_ck.json"
    ref_report = evaluate_extraction_suite(build_reference_stub_backend(load_evaluation_fixtures()), checkpoint_path=ref_ck)
    ref_dict = ref_report.to_dict()
    ref_ck_data = json.loads(ref_ck.read_text(encoding="utf-8"))
    ce01_rep = next(r for r in ref_dict["fixture_results"] if r["fixture_id"] == "CE01")
    ce01_ck = next(r for r in ref_ck_data["results"] if r["fixture_id"] == "CE01")
    assert len(ce01_rep["predicted_candidates"]) == 1
    assert ce01_rep["predicted_candidates"][0]["category"] == "observation"
    assert ce01_ck["predicted_candidates"] == ce01_rep["predicted_candidates"]


def test_c8_ce06_ce07_semantic_cohesion_scoring_and_locked_fixtures() -> None:
    from src.case_context.evaluation import score_fixture_output
    from src.case_context.extraction_models import ExtractionValidationSummary

    bundle = load_evaluation_fixtures()
    assert bundle["fixtures_sha256"].startswith("b0ed91e343176b5d")
    by_id = {f["fixture_id"]: f for f in bundle["fixtures"]}
    assert by_id["CE09"]["expected_items"][0]["expected_evidence_refs"] == ["evidence.E1"]

    summary_ok = ExtractionValidationSummary(1, 1, 0, {})
    summary_split = ExtractionValidationSummary(2, 2, 0, {})

    # CE06: split 2-candidate output is penalized (precision=0.5), cohesive candidate gets 1.0
    ce06 = by_id["CE06"]
    ce06_split = score_fixture_output(
        ce06,
        [
            {"category": "observation", "content": "He left it near the gate", "source_excerpt": "He left it near the gate", "evidence_refs": []},
            {"category": "uncertainty", "content": "it is unclear which gate or at what time", "source_excerpt": "though it is unclear which gate or at what time", "evidence_refs": []},
        ],
        summary_split,
    )
    assert ce06_split.matched_count == 1 and ce06_split.predicted_count == 2  # precision = 0.5

    ce06_cohesive = score_fixture_output(
        ce06,
        [
            {
                "category": "clarification_requirement",
                "content": "He left it near the gate, though it is unclear which gate or at what time.",
                "source_excerpt": "He left it near the gate, though it is unclear which gate or at what time.",
                "evidence_refs": [],
            }
        ],
        summary_ok,
    )
    assert ce06_cohesive.matched_count == 1 and ce06_cohesive.predicted_count == 1
    assert ce06_cohesive.uncertainty_preserved_count == 1

    # CE07: split 2-candidate output fails uncertainty_preservation (0/1) & precision (0.5); cohesive passes 1.0
    ce07 = by_id["CE07"]
    ce07_split = score_fixture_output(
        ce07,
        [
            {"category": "observation", "content": "A dark reddish stain was observed near the sofa", "source_excerpt": "A dark reddish stain was observed near the sofa", "evidence_refs": []},
            {"category": "uncertainty", "content": "its chemical composition remains unknown pending lab testing", "source_excerpt": "its chemical composition remains unknown pending lab testing", "evidence_refs": []},
        ],
        summary_split,
    )
    assert ce07_split.uncertainty_preserved_count == 0
    assert ce07_split.predicted_count == 2

    ce07_cohesive = score_fixture_output(
        ce07,
        [
            {
                "category": "uncertainty",
                "content": "A dark reddish stain was observed near the sofa; its chemical composition remains unknown pending lab testing.",
                "source_excerpt": "A dark reddish stain was observed near the sofa; its chemical composition remains unknown pending lab testing.",
                "evidence_refs": [],
            }
        ],
        summary_ok,
    )
    assert ce07_cohesive.matched_count == 1 and ce07_cohesive.predicted_count == 1
    assert ce07_cohesive.uncertainty_preserved_count == 1
