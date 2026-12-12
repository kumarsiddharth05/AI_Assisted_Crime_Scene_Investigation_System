"""Domain models and constants for Phase C5 Deterministic Timeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

TIMELINE_PRECISIONS: tuple[str, ...] = (
    "exact",
    "approximate",
    "date_only",
    "interval",
    "relative",
    "unknown",
)

TIMELINE_STATUSES: tuple[str, ...] = (
    "active",
    "stale",
    "superseded",
)


@dataclass(frozen=True)
class NormalizedTemporal:
    """Deterministic normalization output for a temporal expression."""

    original_expression: str
    normalized_start: str | None
    normalized_end: str | None
    precision: str
    sort_key: str | None
    date_known: bool
    timezone_known: bool
    timezone_label: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TimelineEvent:
    """Derived timeline event grounded in a confirmed active ContextRecord."""

    event_id: str
    case_id: str
    ref: str
    description: str
    original_expression: str
    normalized_start: str | None
    normalized_end: str | None
    temporal_precision: str
    sort_key: str | None
    attribution: str | None
    source_ref: str
    source_revision: int
    evidence_refs: tuple[str, ...]
    status: str
    created_at: str
    updated_at: str
    source_context_ref: str | None = None
    source_context_record_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["evidence_refs"] = list(self.evidence_refs)
        return data


@dataclass(frozen=True)
class TimelineView:
    """Structured chronological and unresolved view of a case timeline."""

    case_id: str
    ordered_events: tuple[TimelineEvent, ...]
    unresolved_events: tuple[TimelineEvent, ...]
    overlapping_pairs: tuple[tuple[str, str], ...]
    stale_events: tuple[TimelineEvent, ...]
    superseded_events: tuple[TimelineEvent, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "ordered_events": [e.to_dict() for e in self.ordered_events],
            "unresolved_events": [e.to_dict() for e in self.unresolved_events],
            "overlapping_pairs": [list(p) for p in self.overlapping_pairs],
            "stale_events": [e.to_dict() for e in self.stale_events],
            "superseded_events": [e.to_dict() for e in self.superseded_events],
        }
