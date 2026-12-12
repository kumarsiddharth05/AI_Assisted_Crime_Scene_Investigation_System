"""Domain models and canonical constants for Phase C2 Case Context management."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

CASE_STATUSES: tuple[str, ...] = ("open", "archived", "closed")
NOTE_TYPES: tuple[str, ...] = (
    "observation",
    "witness_statement",
    "statement",
    "general",
    "finding",
    "other",
)
CONTEXT_CATEGORIES: tuple[str, ...] = (
    "observation",
    "witness_statement",
    "finding",
    "hypothesis",
    "uncertainty",
    "evidence_association",
    "temporal_information",
    "clarification_requirement",
)
TEMPORAL_PRECISIONS: tuple[str, ...] = (
    "exact",
    "approximate",
    "date_only",
    "interval",
    "relative",
    "unknown",
)
CONTEXT_ORIGINS: tuple[str, ...] = ("manual", "llm_accepted", "llm_corrected")
CONTEXT_STATUSES: tuple[str, ...] = ("active", "superseded", "withdrawn")
REFERENCE_TARGET_TYPES: tuple[str, ...] = (
    "note",
    "photo",
    "detection",
    "evidence",
    "timeline",
    "context",
)


@dataclass(frozen=True)
class CaseRecord:
    """Administrative metadata for an investigation case."""

    case_id: str
    title: str
    case_type: str | None
    description: str | None
    location: str | None
    investigator: str | None
    incident_start: str | None
    incident_end: str | None
    rooms_covered: tuple[str, ...]
    status: str
    created_at: str
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["rooms_covered"] = list(self.rooms_covered)
        return data


@dataclass(frozen=True)
class NoteRevision:
    """Immutable revision snapshot of an original investigator note."""

    revision_id: str
    case_id: str
    note_id: str
    note_ref: str
    revision_number: int
    content: str
    content_sha256: str
    author: str
    change_reason: str | None
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class NoteRecord:
    """Original investigator note with current revision pointer."""

    note_id: str
    case_id: str
    ref: str
    note_type: str
    current_revision: int
    current_content: str
    author: str
    is_archived: bool
    created_at: str
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ContextReference:
    """Verified same-case link between a ContextRecord and a target entity."""

    link_id: str
    case_id: str
    context_record_id: str
    target_type: str
    target_ref: str
    relation: str
    verified: bool
    created_by: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ContextRecord:
    """Structured case context knowledge record grounded in case sources."""

    record_id: str
    case_id: str
    ref: str
    category: str
    content: str
    attribution: str | None
    source_note_id: str | None
    source_note_ref: str | None
    source_revision: int | None
    source_excerpt: str | None
    temporal_expression: str | None
    normalized_time: str | None
    temporal_precision: str | None
    origin: str
    original_candidate_id: str | None
    status: str
    created_by: str
    created_at: str
    updated_at: str
    references: tuple[ContextReference, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["references"] = [ref.to_dict() for ref in self.references]
        return data


@dataclass(frozen=True)
class CaseOverview:
    """Summary counts separating administrative case record from investigative records."""

    case_id: str
    title: str
    status: str
    notes_count: int
    archived_notes_count: int
    active_context_count: int
    context_counts_by_category: dict[str, int]
    photos_count: int
    detections_count: int
    evidence_count: int
    timeline_events_count: int
    analysis_runs_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
