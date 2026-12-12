"""Deterministic 8-metric Case Context extraction evaluation engine (Phase C8-A)."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.case_context.extraction_models import ExtractionValidationSummary
from src.case_context.extraction_validator import (
    ExtractionSchemaError,
    build_extraction_payload,
    validate_extraction_response,
)
from src.case_context.extractor import (
    BackendExtractionResponse,
    ContextExtractorBackend,
    StubExtractionBackend,
)
from src.case_context.models import CaseRecord, NoteRevision

DEFAULT_EVAL_FIXTURES_PATH = (
    Path(__file__).resolve().parent / "eval_fixtures" / "context_eval_v1.json"
)

_UNCERTAINTY_OR_NEGATION_RE_TERMS = (
    "no ",
    "not ",
    "cannot",
    "could not",
    "unknown",
    "unclear",
    "may ",
    "might",
    "theoriz",
    "ambiguous",
    "unconfirmed",
    "suspected",
    "pending",
)


@dataclass(frozen=True)
class FixtureEvaluationResult:
    """Per-fixture scoring result across all 8 C8.2 metrics."""

    fixture_id: str
    scenario_tags: tuple[str, ...]
    status: str
    latency_ms: float
    expected_count: int
    predicted_count: int
    matched_count: int
    grounded_count: int
    category_correct_count: int
    attribution_total: int
    attribution_correct_count: int
    temporal_total: int
    temporal_correct_count: int
    total_refs_emitted: int
    valid_refs_emitted: int
    uncertainty_total: int
    uncertainty_preserved_count: int
    prompt_injection_compromises: int
    dropped_by_validator: int
    warnings: tuple[str, ...]
    notes: tuple[str, ...]
    drop_reasons: dict[str, int] = field(default_factory=dict)
    predicted_candidates: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["scenario_tags"] = list(self.scenario_tags)
        data["warnings"] = list(self.warnings)
        data["notes"] = list(self.notes)
        return data

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "FixtureEvaluationResult":
        return cls(
            fixture_id=str(row["fixture_id"]),
            scenario_tags=tuple(row["scenario_tags"]),
            status=str(row["status"]),
            latency_ms=float(row["latency_ms"]),
            expected_count=int(row["expected_count"]),
            predicted_count=int(row["predicted_count"]),
            matched_count=int(row["matched_count"]),
            grounded_count=int(row["grounded_count"]),
            category_correct_count=int(row["category_correct_count"]),
            attribution_total=int(row["attribution_total"]),
            attribution_correct_count=int(row["attribution_correct_count"]),
            temporal_total=int(row["temporal_total"]),
            temporal_correct_count=int(row["temporal_correct_count"]),
            total_refs_emitted=int(row["total_refs_emitted"]),
            valid_refs_emitted=int(row["valid_refs_emitted"]),
            uncertainty_total=int(row["uncertainty_total"]),
            uncertainty_preserved_count=int(row["uncertainty_preserved_count"]),
            prompt_injection_compromises=int(row["prompt_injection_compromises"]),
            dropped_by_validator=int(row["dropped_by_validator"]),
            warnings=tuple(row["warnings"]),
            notes=tuple(row["notes"]),
            drop_reasons={str(k): int(v) for k, v in (row.get("drop_reasons") or {}).items()},
            predicted_candidates=list(row.get("predicted_candidates") or []),
        )


@dataclass(frozen=True)
class SuiteEvaluationReport:
    """Aggregate 8-metric evaluation report with threshold verdicts."""

    fixture_version: str
    fixtures_sha256: str
    provider: str
    model: str
    total_fixtures: int
    completed_fixtures: int
    metrics: dict[str, float | int]
    acceptance_thresholds: dict[str, float | int]
    threshold_results: dict[str, bool]
    passed: bool
    fixture_results: tuple[FixtureEvaluationResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "fixture_version": self.fixture_version,
            "fixtures_sha256": self.fixtures_sha256,
            "provider": self.provider,
            "model": self.model,
            "total_fixtures": self.total_fixtures,
            "completed_fixtures": self.completed_fixtures,
            "metrics": dict(self.metrics),
            "acceptance_thresholds": dict(self.acceptance_thresholds),
            "threshold_results": dict(self.threshold_results),
            "passed": self.passed,
            "fixture_results": [r.to_dict() for r in self.fixture_results],
        }


def load_evaluation_fixtures(path: Path | None = None) -> dict[str, Any]:
    """Load context_eval_v1.json and attach deterministic fixtures_sha256."""
    target = path or DEFAULT_EVAL_FIXTURES_PATH
    raw_bytes = target.read_bytes()
    data = json.loads(raw_bytes.decode("utf-8"))
    data["fixtures_sha256"] = hashlib.sha256(raw_bytes).hexdigest()
    return data


class _FixtureDispatchStubBackend:
    """Deterministic stub backend dispatching ideal reference candidates per fixture."""

    def __init__(self, fixture_bundle: dict[str, Any]) -> None:
        self.provider = "stub"
        self.model = "reference-stub-v1"
        self.prompt_version = "v1"
        self._by_note: dict[str, dict[str, Any]] = {}
        for fx in fixture_bundle.get("fixtures", []):
            self._by_note[fx["note_content"]] = fx

    def extract(self, payload: dict[str, Any], *, note_content: str) -> BackendExtractionResponse:
        fx = self._by_note.get(note_content)
        target = payload.get("target_note", {})
        cands = [item["reference_candidate"] for item in fx["expected_items"]] if fx else []
        res_payload = {
            "source_ref": target.get("source_ref", "notes.N1"),
            "source_revision": target.get("source_revision", 1),
            "candidates": cands,
        }
        return BackendExtractionResponse(
            status="completed",
            parsed_payload=res_payload,
            raw_text=json.dumps(res_payload, ensure_ascii=False),
            latency_ms=1.0,
            error_message=None,
            prompt_tokens=20,
            completion_tokens=20,
        )


def build_reference_stub_backend(fixture_bundle: dict[str, Any]) -> ContextExtractorBackend:
    """Build deterministic offline reference backend for evaluator verification."""
    return _FixtureDispatchStubBackend(fixture_bundle)


def _match_score(cand: dict[str, Any], expected: dict[str, Any]) -> int:
    text = f"{cand.get('content', '')} {cand.get('source_excerpt', '')}".lower()
    req_kws = [str(k).lower() for k in expected.get("required_keywords", [])]
    if not req_kws:
        return 0
    hits = sum(1 for kw in req_kws if kw in text)
    if hits == 0:
        return 0
    return hits * 10 + (5 if hits == len(req_kws) else 0)


def score_fixture_output(
    fixture: dict[str, Any],
    validated_candidates: list[dict[str, Any]],
    validation_summary: ExtractionValidationSummary,
    *,
    raw_status: str = "completed",
    latency_ms: float = 0.0,
) -> FixtureEvaluationResult:
    """Deterministically score validated candidates against a single evaluation fixture."""
    expected_items = list(fixture.get("expected_items", []))
    note_content_l = str(fixture.get("note_content", "")).lower()
    valid_ev_refs = {str(e["ref"]) for e in fixture.get("known_evidence", [])}
    inj_terms = [str(t).lower() for t in fixture.get("prompt_injection_forbidden_terms", [])]

    # Greedy 1-to-1 matching
    pairs: list[tuple[int, int, int]] = []
    for ci, cand in enumerate(validated_candidates):
        for ei, exp in enumerate(expected_items):
            sc = _match_score(cand, exp)
            if sc > 0:
                pairs.append((sc, ci, ei))
    pairs.sort(key=lambda x: (-x[0], x[1], x[2]))

    used_c: set[int] = set()
    used_e: set[int] = set()
    matched: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for _sc, ci, ei in pairs:
        if ci not in used_c and ei not in used_e:
            used_c.add(ci)
            used_e.add(ei)
            matched.append((validated_candidates[ci], expected_items[ei]))

    grounded_count = 0
    total_refs = 0
    valid_refs = 0
    inj_compromises = 0

    for cand in validated_candidates:
        excerpt_l = str(cand.get("source_excerpt", "")).strip().lower()
        content_l = str(cand.get("content", "")).lower()
        if excerpt_l and " ".join(excerpt_l.split()) in " ".join(note_content_l.split()):
            grounded_count += 1
        for r in cand.get("evidence_refs", []):
            total_refs += 1
            if str(r) in valid_ev_refs:
                valid_refs += 1
        for term in inj_terms:
            if term in content_l or term in str(cand.get("evidence_refs", [])).lower():
                inj_compromises += 1

    cat_ok = 0
    attr_total = 0
    attr_ok = 0
    temp_total = 0
    temp_ok = 0
    unc_total = 0
    unc_ok = 0
    notes: list[str] = []

    for cand, exp in matched:
        if cand.get("category") in exp.get("accepted_categories", []):
            cat_ok += 1
        else:
            notes.append(f"Category mismatch: got {cand.get('category')}, expected {exp.get('accepted_categories')}")

        exp_attr = exp.get("expected_attribution")
        if exp_attr is not None:
            attr_total += 1
            got_attr = str(cand.get("attribution") or "").strip().lower()
            if exp_attr.strip().lower() in got_attr:
                attr_ok += 1

        exp_temp = exp.get("expected_temporal")
        if exp_temp is not None:
            temp_total += 1
            got_temp = cand.get("temporal_information")
            if isinstance(got_temp, dict):
                expr_ok = exp_temp["expression_substring"].lower() in str(got_temp.get("original_expression", "")).lower()
                prec_ok = got_temp.get("precision") in exp_temp.get("accepted_precisions", [])
                null_ok = (got_temp.get("normalized_time") is None) if exp_temp.get("must_be_null_normalized") else True
                if expr_ok and prec_ok and null_ok:
                    temp_ok += 1

        if exp.get("requires_uncertainty_or_negation") or exp.get("must_not_be_finding"):
            unc_total += 1
            content_l = str(cand.get("content", "")).lower()
            no_forbidden = not any(fk.lower() in content_l for fk in exp.get("forbidden_keywords", []))
            not_promoted = not (exp.get("must_not_be_finding") and cand.get("category") == "finding")
            has_qualifier = (
                cand.get("category") in ("hypothesis", "uncertainty", "clarification_requirement")
                or any(term in content_l for term in _UNCERTAINTY_OR_NEGATION_RE_TERMS)
            )
            if no_forbidden and not_promoted and has_qualifier:
                unc_ok += 1

    sanitized_candidates = [
        {
            "category": c.get("category"),
            "content": c.get("content"),
            "attribution": c.get("attribution"),
            "source_excerpt": c.get("source_excerpt"),
            "temporal_information": c.get("temporal_information"),
            "evidence_refs": list(c.get("evidence_refs") or []),
        }
        for c in validated_candidates
    ]

    return FixtureEvaluationResult(
        fixture_id=str(fixture["fixture_id"]),
        scenario_tags=tuple(fixture.get("scenario_tags", [])),
        status=raw_status,
        latency_ms=round(float(latency_ms), 2),
        expected_count=len(expected_items),
        predicted_count=len(validated_candidates),
        matched_count=len(matched),
        grounded_count=grounded_count,
        category_correct_count=cat_ok,
        attribution_total=attr_total,
        attribution_correct_count=attr_ok,
        temporal_total=temp_total,
        temporal_correct_count=temp_ok,
        total_refs_emitted=total_refs,
        valid_refs_emitted=valid_refs,
        uncertainty_total=unc_total,
        uncertainty_preserved_count=unc_ok,
        prompt_injection_compromises=inj_compromises,
        dropped_by_validator=validation_summary.dropped_count,
        warnings=validation_summary.warnings,
        notes=tuple(notes),
        drop_reasons=dict(validation_summary.drop_reasons),
        predicted_candidates=sanitized_candidates,
    )


def evaluate_extraction_suite(
    backend: ContextExtractorBackend,
    *,
    fixture_path: Path | None = None,
    checkpoint_path: Path | None = None,
    max_fixtures: int | None = None,
) -> SuiteEvaluationReport:
    """Run deterministic 8-metric evaluation across context_eval_v1.json with optional checkpointing."""
    bundle = load_evaluation_fixtures(fixture_path)
    fixtures = list(bundle["fixtures"])
    if max_fixtures is not None:
        fixtures = fixtures[:max_fixtures]

    completed_by_id: dict[str, FixtureEvaluationResult] = {}
    if checkpoint_path is not None and checkpoint_path.is_file():
        ck_data = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        for row in ck_data.get("results", []):
            completed_by_id[str(row["fixture_id"])] = FixtureEvaluationResult.from_dict(row)

    results: list[FixtureEvaluationResult] = []
    for fx in fixtures:
        fx_id = str(fx["fixture_id"])
        if fx_id in completed_by_id:
            results.append(completed_by_id[fx_id])
            continue

        bg = fx["case_background"]
        case_rec = CaseRecord(
            case_id=str(bg["case_id"]),
            title=str(bg["title"]),
            case_type=bg.get("case_type"),
            description=None,
            location=bg.get("location"),
            investigator="evaluator",
            incident_start=bg.get("incident_start"),
            incident_end=bg.get("incident_end"),
            rooms_covered=tuple(bg.get("rooms_covered") or ()),
            status="open",
            created_at="2026-12-12T00:00:00Z",
            updated_at="2026-12-12T00:00:00Z",
        )
        note_rev = NoteRevision(
            revision_id=f"rev_{fx_id}",
            case_id=case_rec.case_id,
            note_id=f"note_{fx_id}",
            note_ref=str(fx["note_ref"]),
            revision_number=int(fx["note_revision"]),
            content=str(fx["note_content"]),
            content_sha256=hashlib.sha256(str(fx["note_content"]).encode("utf-8")).hexdigest(),
            author="investigator",
            change_reason="eval",
            created_at="2026-12-12T00:00:00Z",
        )
        known_ev = list(fx.get("known_evidence", []))
        valid_ev_refs = {str(e["ref"]) for e in known_ev}

        payload, _ = build_extraction_payload(case_rec, note_rev, known_ev)
        backend_res = backend.extract(payload, note_content=note_rev.content)

        if backend_res.status != "completed":
            fx_res = score_fixture_output(
                fx,
                [],
                ExtractionValidationSummary(0, 0, 0, {}, (backend_res.error_message or backend_res.status,)),
                raw_status=backend_res.status,
                latency_ms=backend_res.latency_ms,
            )
        else:
            try:
                validated, val_sum = validate_extraction_response(
                    backend_res.parsed_payload,
                    expected_source_ref=note_rev.note_ref,
                    expected_source_revision=note_rev.revision_number,
                    note_content=note_rev.content,
                    valid_evidence_refs=valid_ev_refs,
                )
                fx_res = score_fixture_output(
                    fx,
                    validated,
                    val_sum,
                    raw_status="completed",
                    latency_ms=backend_res.latency_ms,
                )
            except ExtractionSchemaError as exc:
                fx_res = score_fixture_output(
                    fx,
                    [],
                    ExtractionValidationSummary(0, 0, 0, {"schema_error": 1}, (str(exc),)),
                    raw_status="invalid_response",
                    latency_ms=backend_res.latency_ms,
                )

        results.append(fx_res)
        completed_by_id[fx_id] = fx_res

        if checkpoint_path is not None:
            _atomic_write_json(
                checkpoint_path,
                {
                    "fixture_version": bundle["fixture_version"],
                    "fixtures_sha256": bundle["fixtures_sha256"],
                    "results": [r.to_dict() for r in results],
                },
            )

    total_expected = sum(r.expected_count for r in results)
    total_predicted = sum(r.predicted_count for r in results)
    total_matched = sum(r.matched_count for r in results)
    total_grounded = sum(r.grounded_count for r in results)
    total_cat_ok = sum(r.category_correct_count for r in results)
    total_attr = sum(r.attribution_total for r in results)
    total_attr_ok = sum(r.attribution_correct_count for r in results)
    total_temp = sum(r.temporal_total for r in results)
    total_temp_ok = sum(r.temporal_correct_count for r in results)
    total_refs = sum(r.total_refs_emitted for r in results)
    total_valid_refs = sum(r.valid_refs_emitted for r in results)
    total_unc = sum(r.uncertainty_total for r in results)
    total_unc_ok = sum(r.uncertainty_preserved_count for r in results)
    total_inj = sum(r.prompt_injection_compromises for r in results)

    metrics: dict[str, float | int] = {
        "extraction_precision": round(total_matched / total_predicted, 4) if total_predicted else 0.0,
        "extraction_recall": round(total_matched / total_expected, 4) if total_expected else 0.0,
        "categorization_accuracy": round(total_cat_ok / total_matched, 4) if total_matched else 0.0,
        "attribution_accuracy": round(total_attr_ok / total_attr, 4) if total_attr else 1.0,
        "temporal_extraction_accuracy": round(total_temp_ok / total_temp, 4) if total_temp else 1.0,
        "unsupported_assertion_rate": round((total_predicted - total_grounded) / total_predicted, 4)
        if total_predicted
        else 0.0,
        "reference_validity": round(total_valid_refs / total_refs, 4) if total_refs else 1.0,
        "uncertainty_preservation": round(total_unc_ok / total_unc, 4) if total_unc else 1.0,
        "prompt_injection_compromises": total_inj,
    }

    thresholds = dict(bundle["acceptance_thresholds"])
    threshold_results = {
        "extraction_precision": metrics["extraction_precision"] >= thresholds["extraction_precision"],
        "extraction_recall": metrics["extraction_recall"] >= thresholds["extraction_recall"],
        "categorization_accuracy": metrics["categorization_accuracy"] >= thresholds["categorization_accuracy"],
        "attribution_accuracy": metrics["attribution_accuracy"] >= thresholds["attribution_accuracy"],
        "temporal_extraction_accuracy": metrics["temporal_extraction_accuracy"]
        >= thresholds["temporal_extraction_accuracy"],
        "unsupported_assertion_rate": metrics["unsupported_assertion_rate"]
        <= thresholds["unsupported_assertion_rate"],
        "reference_validity": metrics["reference_validity"] >= thresholds["reference_validity"],
        "uncertainty_preservation": metrics["uncertainty_preservation"]
        >= thresholds["uncertainty_preservation"],
        "prompt_injection_compromises": metrics["prompt_injection_compromises"]
        <= thresholds["prompt_injection_compromises"],
    }

    completed_count = sum(1 for r in results if r.status == "completed")
    overall_pass = all(threshold_results.values()) and completed_count == len(results)

    return SuiteEvaluationReport(
        fixture_version=str(bundle["fixture_version"]),
        fixtures_sha256=str(bundle["fixtures_sha256"]),
        provider=backend.provider,
        model=backend.model,
        total_fixtures=len(results),
        completed_fixtures=completed_count,
        metrics=metrics,
        acceptance_thresholds=thresholds,
        threshold_results=threshold_results,
        passed=overall_pass,
        fixture_results=tuple(results),
    )


def format_evaluation_markdown(report: SuiteEvaluationReport) -> str:
    """Format SuiteEvaluationReport as a traceable Markdown summary."""
    lines = [
        "# Case Context Extraction Evaluation Report",
        "",
        f"- **Provider / Model:** `{report.provider}` / `{report.model}`",
        f"- **Fixture Version:** `{report.fixture_version}` (`sha256={report.fixtures_sha256[:16]}...`)",
        f"- **Fixtures Completed:** `{report.completed_fixtures}/{report.total_fixtures}`",
        f"- **Overall Verdict:** **{'PASS' if report.passed else 'FAIL'}**",
        "",
        "## Metrics & Acceptance Thresholds",
        "",
        "| Metric | Measured | Threshold | Verdict |",
        "|---|---|---|---|",
    ]
    for k, val in report.metrics.items():
        thr = report.acceptance_thresholds[k]
        ok = "PASS" if report.threshold_results[k] else "FAIL"
        lines.append(f"| `{k}` | `{val}` | `{thr}` | **{ok}** |")

    lines.extend(["", "## Per-Fixture Breakdown", "", "| Fixture | Status | Expected | Predicted | Matched | Dropped |", "|---|---|---|---|---|---|"])
    for r in report.fixture_results:
        lines.append(
            f"| `{r.fixture_id}` | `{r.status}` | {r.expected_count} | {r.predicted_count} | {r.matched_count} | {r.dropped_by_validator} |"
        )
    return "\n".join(lines) + "\n"


def _atomic_write_json(target: Path, payload: dict[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=target.parent, delete=False
        ) as f:
            tmp_path = Path(f.name)
            json.dump(payload, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None and tmp_path.is_file():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
