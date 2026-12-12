"""Domain models and constants for Phase C3 Hybrid Context Extraction."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

EXTRACTION_RUN_STATUSES: tuple[str, ...] = (
    "pending",
    "completed",
    "failed",
    "rate_limited",
    "invalid_response",
)

CANDIDATE_REVIEW_STATUSES: tuple[str, ...] = (
    "pending",
    "accepted",
    "corrected",
    "rejected",
    "stale",
)


@dataclass(frozen=True)
class ExtractionConfig:
    """Configuration for LLM-assisted Case Context extraction."""

    provider: str = "groq"
    model: str = "openai/gpt-oss-120b"
    temperature: float = 0.0
    timeout_seconds: float = 30.0
    max_attempts: int = 2
    prompt_version: str = "v1"
    api_base_url: str = "https://api.groq.com/openai/v1/chat/completions"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TemporalExtraction:
    """Structured temporal expression extracted from a note."""

    original_expression: str
    normalized_time: str | None
    precision: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExtractionCandidate:
    """Unverified machine-extracted context candidate awaiting investigator review."""

    candidate_id: str
    case_id: str
    extraction_run_id: str
    source_note_id: str
    source_note_ref: str
    source_revision: int
    category: str
    content: str
    attribution: str | None
    source_excerpt: str
    temporal_information: TemporalExtraction | None
    evidence_refs: tuple[str, ...]
    review_status: str
    reviewed_by: str | None
    review_reason: str | None
    committed_record_id: str | None
    created_at: str
    reviewed_at: str | None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["evidence_refs"] = list(self.evidence_refs)
        if self.temporal_information is not None:
            data["temporal_information"] = self.temporal_information.to_dict()
        return data


@dataclass(frozen=True)
class ExtractionRun:
    """Provenance record for a single note extraction execution."""

    extraction_run_id: str
    case_id: str
    note_id: str
    note_ref: str
    source_revision: int
    provider: str
    model: str
    prompt_version: str
    input_sha256: str
    status: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    error_message: str | None
    created_at: str
    completed_at: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExtractionValidationSummary:
    """Deterministic validation metrics for an extraction response."""

    received_count: int
    accepted_count: int
    dropped_count: int
    drop_reasons: dict[str, int]
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["warnings"] = list(self.warnings)
        return data


@dataclass(frozen=True)
class ExtractionRunResult:
    """Combined result returned by ContextExtractionService.extract_note."""

    run: ExtractionRun
    candidates: tuple[ExtractionCandidate, ...]
    validation: ExtractionValidationSummary
    reused_existing: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "run": self.run.to_dict(),
            "candidates": [c.to_dict() for c in self.candidates],
            "validation": self.validation.to_dict(),
            "reused_existing": self.reused_existing,
        }
