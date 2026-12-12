"""Sanitized payload builder and deterministic extraction response validator."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Sequence

from src.case_context.exceptions import CaseContextError
from src.case_context.extraction_models import ExtractionValidationSummary
from src.case_context.models import (
    CONTEXT_CATEGORIES,
    TEMPORAL_PRECISIONS,
    CaseRecord,
    ContextRecord,
    NoteRevision,
)

MAX_EXTRACTION_CANDIDATES = 25

_PLACEHOLDER_TEMPORAL_EXPRESSIONS = frozenset({
    "",
    "unknown",
    "none",
    "n/a",
    "not specified",
    "unspecified",
    "not mentioned",
    "no time mentioned",
})

_VAGUE_TEMPORAL_RE = re.compile(
    r"\b(evening|morning|night|afternoon|previous|earlier|unknown|around|approx(?:imately)?|about|later|sometime)\b",
    re.IGNORECASE,
)
_EXPLICIT_CLOCK_RE = re.compile(r"\b(?:[01]?\d|2[0-3]):[0-5]\d\b|\b(?:1[0-2]|[1-9])\s*(?:am|pm)\b", re.IGNORECASE)
_EXPLICIT_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_FORBIDDEN_GUILT_RE = re.compile(
    r"\b(is guilty|committed the (?:murder|crime|burglary|assault)|suspect score|perpetrator is)\b",
    re.IGNORECASE,
)

_PROHIBITED_KEYS = frozenset({
    "image",
    "image_bytes",
    "bytes",
    "base64",
    "b64",
    "mask",
    "masks",
    "mask_relpath",
    "mask_sha256",
    "original_relpath",
    "preview_relpath",
    "file_path",
    "image_path",
    "api_key",
    "secret",
    "token",
    "password",
})


class ExtractionSchemaError(CaseContextError):
    """Raised when top-level extraction JSON violates required structure."""


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _strip_prohibited(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: _strip_prohibited(v)
            for k, v in obj.items()
            if str(k).lower() not in _PROHIBITED_KEYS
        }
    if isinstance(obj, list):
        return [_strip_prohibited(i) for i in obj]
    return obj


def build_extraction_payload(
    case_record: CaseRecord,
    note_revision: NoteRevision,
    known_evidence: Sequence[dict[str, Any]],
    existing_context: Sequence[ContextRecord] = (),
) -> tuple[dict[str, Any], str]:
    """Build sanitized extraction payload and deterministic SHA-256."""
    payload = {
        "case_background": {
            "case_id": case_record.case_id,
            "title": case_record.title,
            "case_type": case_record.case_type,
            "location": case_record.location,
            "incident_start": case_record.incident_start,
            "incident_end": case_record.incident_end,
            "rooms_covered": list(case_record.rooms_covered),
        },
        "target_note": {
            "source_ref": note_revision.note_ref,
            "source_revision": note_revision.revision_number,
            "author": note_revision.author,
            "content": note_revision.content,
        },
        "known_evidence": [
            {
                "ref": str(ev["ref"]),
                "label": str(ev["label"]),
                "description": ev.get("description"),
            }
            for ev in known_evidence
            if ev.get("ref") and ev.get("label")
        ],
        "existing_context": [
            {
                "ref": rec.ref,
                "category": rec.category,
                "content": rec.content,
            }
            for rec in existing_context
        ],
    }
    sanitized = _strip_prohibited(payload)
    canonical = json.dumps(sanitized, sort_keys=True, ensure_ascii=False)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return sanitized, digest


def validate_extraction_response(
    raw_payload: Any,
    *,
    expected_source_ref: str,
    expected_source_revision: int,
    note_content: str,
    valid_evidence_refs: set[str],
) -> tuple[list[dict[str, Any]], ExtractionValidationSummary]:
    """Validate and filter LLM extraction output deterministically."""
    if not isinstance(raw_payload, dict):
        raise ExtractionSchemaError("Extraction response root must be a JSON object.")

    if raw_payload.get("source_ref") != expected_source_ref:
        raise ExtractionSchemaError(
            f"Mismatched source_ref: expected {expected_source_ref!r}, got {raw_payload.get('source_ref')!r}."
        )
    if raw_payload.get("source_revision") != expected_source_revision:
        raise ExtractionSchemaError(
            f"Mismatched source_revision: expected {expected_source_revision!r}, "
            f"got {raw_payload.get('source_revision')!r}."
        )

    raw_candidates = raw_payload.get("candidates")
    if not isinstance(raw_candidates, list):
        raise ExtractionSchemaError("Extraction response 'candidates' must be a list.")
    if len(raw_candidates) > MAX_EXTRACTION_CANDIDATES:
        raise ExtractionSchemaError(
            f"Too many candidates ({len(raw_candidates)} > {MAX_EXTRACTION_CANDIDATES})."
        )

    norm_note = _normalize_ws(note_content)
    drop_reasons: dict[str, int] = {
        "invalid_structure": 0,
        "invalid_category": 0,
        "ungrounded_excerpt": 0,
        "invalid_temporal": 0,
        "forbidden_guilt_claim": 0,
        "duplicate_candidate": 0,
    }
    warnings: list[str] = []
    accepted: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str]] = set()

    for item in raw_candidates:
        if not isinstance(item, dict):
            drop_reasons["invalid_structure"] += 1
            continue

        category = item.get("category")
        if category not in CONTEXT_CATEGORIES:
            drop_reasons["invalid_category"] += 1
            continue

        content = item.get("content")
        excerpt = item.get("source_excerpt")
        if not isinstance(content, str) or not content.strip() or not isinstance(excerpt, str) or not excerpt.strip():
            drop_reasons["invalid_structure"] += 1
            continue

        norm_excerpt = _normalize_ws(excerpt)
        if not norm_excerpt or norm_excerpt not in norm_note:
            drop_reasons["ungrounded_excerpt"] += 1
            continue

        attribution = item.get("attribution")
        if attribution is not None:
            attribution = str(attribution).strip() or None

        # Autonomous guilt / scoring guard
        if _FORBIDDEN_GUILT_RE.search(content):
            if not (category == "witness_statement" and attribution):
                drop_reasons["forbidden_guilt_claim"] += 1
                continue

        # Temporal integrity
        temporal_raw = item.get("temporal_information")
        cleaned_temporal: dict[str, Any] | None = None
        if temporal_raw is not None:
            if not isinstance(temporal_raw, dict):
                drop_reasons["invalid_temporal"] += 1
                continue
            orig_expr_raw = temporal_raw.get("original_expression")
            orig_expr = "" if orig_expr_raw is None else str(orig_expr_raw).strip()
            orig_expr_norm = _normalize_ws(orig_expr)
            precision = temporal_raw.get("precision")
            norm_time = temporal_raw.get("normalized_time")
            norm_time_blank = norm_time is None or (isinstance(norm_time, str) and not norm_time.strip())
            is_grounded_expr = bool(orig_expr_norm and orig_expr_norm in norm_note)

            if orig_expr_norm in _PLACEHOLDER_TEMPORAL_EXPRESSIONS and not is_grounded_expr and norm_time_blank:
                if category == "temporal_information":
                    drop_reasons["invalid_temporal"] += 1
                    continue
                cleaned_temporal = None
            elif not is_grounded_expr:
                if category == "temporal_information":
                    drop_reasons["invalid_temporal"] += 1
                    continue
                warnings.append(
                    f"Cleared ungrounded temporal_information {orig_expr!r} for {category} candidate."
                )
                cleaned_temporal = None
            else:
                if precision not in TEMPORAL_PRECISIONS:
                    drop_reasons["invalid_temporal"] += 1
                    continue

                has_clock_or_date = bool(_EXPLICIT_CLOCK_RE.search(orig_expr) or _EXPLICIT_DATE_RE.search(orig_expr))
                if precision == "exact" and not has_clock_or_date:
                    if category == "temporal_information":
                        drop_reasons["invalid_temporal"] += 1
                        continue
                    downgraded = "relative" if _VAGUE_TEMPORAL_RE.search(orig_expr) else "unknown"
                    warnings.append(
                        f"Downgraded unverified exact precision to {downgraded!r} and cleared normalized_time for {orig_expr!r}."
                    )
                    precision = downgraded
                    norm_time = None

                if norm_time is not None:
                    if precision in ("relative", "unknown") or (
                        _VAGUE_TEMPORAL_RE.search(orig_expr) and not _EXPLICIT_CLOCK_RE.search(orig_expr)
                    ):
                        warnings.append(
                            f"Cleared fabricated normalized_time {norm_time!r} for vague expression {orig_expr!r}."
                        )
                        norm_time = None
                    else:
                        norm_time = str(norm_time).strip() or None

                cleaned_temporal = {
                    "original_expression": orig_expr,
                    "normalized_time": norm_time,
                    "precision": precision,
                }

        # Evidence ref grounding
        raw_ev_refs = item.get("evidence_refs") or []
        cleaned_ev_refs: list[str] = []
        if isinstance(raw_ev_refs, list):
            for ev_ref in raw_ev_refs:
                ev_str = str(ev_ref).strip()
                if ev_str in valid_evidence_refs:
                    if ev_str not in cleaned_ev_refs:
                        cleaned_ev_refs.append(ev_str)
                elif ev_str:
                    warnings.append(f"Dropped ungrounded evidence_ref: {ev_str}")

        dedup_key = (str(category), _normalize_ws(content), norm_excerpt)
        if dedup_key in seen_keys:
            drop_reasons["duplicate_candidate"] += 1
            continue
        seen_keys.add(dedup_key)

        accepted.append({
            "category": str(category),
            "content": content.strip(),
            "attribution": attribution,
            "source_excerpt": excerpt.strip(),
            "temporal_information": cleaned_temporal,
            "evidence_refs": cleaned_ev_refs,
        })

    summary = ExtractionValidationSummary(
        received_count=len(raw_candidates),
        accepted_count=len(accepted),
        dropped_count=len(raw_candidates) - len(accepted),
        drop_reasons=drop_reasons,
        warnings=tuple(warnings),
    )
    return accepted, summary
