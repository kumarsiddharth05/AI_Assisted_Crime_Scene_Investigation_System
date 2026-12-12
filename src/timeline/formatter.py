"""Deterministic human-readable investigator formatter for TimelineView."""

from __future__ import annotations

from src.timeline.models import TimelineEvent, TimelineView


def _format_time_display(ev: TimelineEvent) -> str:
    if ev.normalized_start and ev.normalized_end:
        return f"{ev.normalized_start} to {ev.normalized_end} ({ev.temporal_precision}; raw: {ev.original_expression!r})"
    if ev.normalized_start:
        return f"{ev.normalized_start} ({ev.temporal_precision}; raw: {ev.original_expression!r})"
    return f"Unresolved ({ev.temporal_precision}; raw: {ev.original_expression!r})"


def _format_event_line(idx: int, ev: TimelineEvent) -> str:
    attr = f" [attribution: {ev.attribution}]" if ev.attribution else ""
    ev_refs = f" [evidence: {', '.join(ev.evidence_refs)}]" if ev.evidence_refs else ""
    return (
        f"  {idx}. [{ev.ref}] {_format_time_display(ev)} — {ev.description}"
        f" (source: {ev.source_ref} rev {ev.source_revision}){attr}{ev_refs}"
    )


def format_timeline_text(view: TimelineView) -> str:
    """Format a TimelineView into a deterministic investigator-facing report."""
    lines: list[str] = [f"=== Case Timeline: {view.case_id} ==="]

    lines.append("\nChronological Events:")
    if view.ordered_events:
        for idx, ev in enumerate(view.ordered_events, start=1):
            lines.append(_format_event_line(idx, ev))
    else:
        lines.append("  (none)")

    lines.append("\nUnresolved event times:")
    if view.unresolved_events:
        for idx, ev in enumerate(view.unresolved_events, start=1):
            lines.append(_format_event_line(idx, ev))
    else:
        lines.append("  (none)")

    if view.overlapping_pairs:
        lines.append("\nOverlapping Temporal Windows:")
        for ref_a, ref_b in view.overlapping_pairs:
            lines.append(f"  - {ref_a} overlaps {ref_b}")

    if view.stale_events:
        lines.append("\nStale Events (source note edited; regeneration required):")
        for ev in view.stale_events:
            lines.append(f"  - [{ev.ref}] {ev.description} (source: {ev.source_ref})")

    if view.superseded_events:
        lines.append("\nSuperseded Events:")
        for ev in view.superseded_events:
            lines.append(f"  - [{ev.ref}] {ev.description}")

    return "\n".join(lines)
