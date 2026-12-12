"""Draft-07 Case Context Prompt Builder with token budgeting and ref validation (Phase C6)."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import jsonschema

from src.analysis.refs import resolve_ref
from src.case_context.exceptions import (
    PromptBuildValidationError,
    TokenBudgetExceededError,
)
from src.case_context.service import CaseContextService
from src.case_context.yolo_store import SQLiteYoloStore
from src.persistence.workspace import InvestigationWorkspace
from src.timeline.service import TimelineService
from src.yolo.exporter import DEFAULT_CASE_CONTEXT_SCHEMA_PATH, export_yolo_sections

_PROHIBITED_KEYS = frozenset({
    "mask",
    "mask_path",
    "mask_relpath",
    "mask_sha256",
    "mask_area_pixels",
    "original_relpath",
    "image_bytes",
    "base64",
    "api_key",
    "h_img_to_plane",
    "h_plane_to_img",
    "homography",
    "monte_carlo_samples",
    "samples_raw",
    "rectified_bytes",
})


@dataclass(frozen=True)
class BuiltCaseContext:
    """Validated, token-estimated case_context payload ready for frozen Module 1."""

    case_id: str
    case_context: dict[str, Any]
    context_sha256: str
    estimated_tokens: int
    token_budget: int
    budget_exceeded: bool
    section_tokens: dict[str, int]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["warnings"] = list(self.warnings)
        return data


def estimate_tokens(payload: Any) -> int:
    """Deterministic conservative token estimator over canonical JSON."""
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    by_chars = math.ceil(len(canonical) / 4)
    by_words = math.ceil(len(canonical.split()) * 1.35)
    return max(by_chars, by_words)


def _find_prohibited_keys(node: Any, path: str = "") -> list[str]:
    hits: list[str] = []
    if isinstance(node, dict):
        for k, v in node.items():
            cur_path = f"{path}.{k}" if path else str(k)
            if str(k).lower() in _PROHIBITED_KEYS:
                hits.append(cur_path)
            hits.extend(_find_prohibited_keys(v, cur_path))
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            hits.extend(_find_prohibited_keys(item, f"{path}[{idx}]"))
    return hits


class CaseContextPromptBuilder:
    """Builds Draft-07 validated case_context JSON from SQLite with zero silent truncation."""

    def __init__(
        self,
        workspace: InvestigationWorkspace,
        *,
        default_token_budget: int = 4000,
        schema_path: Path | None = None,
    ) -> None:
        self.workspace = workspace
        self.default_token_budget = default_token_budget
        self.schema_path = schema_path or DEFAULT_CASE_CONTEXT_SCHEMA_PATH

    def build_case_context(
        self,
        case_id: str,
        *,
        token_budget: int | None = None,
        enforce_budget: bool = True,
        spatial_plane_id: str | None = None,
    ) -> BuiltCaseContext:
        """Assemble, validate, and token-budget check case_context for case_id."""
        budget = self.default_token_budget if token_budget is None else int(token_budget)
        ctx_svc = CaseContextService(self.workspace)
        tl_svc = TimelineService(self.workspace)
        yolo_store = SQLiteYoloStore(self.workspace)

        case_rec = ctx_svc.open_case(case_id)
        warnings: list[str] = []

        # 1. Photos & Evidence via frozen exporter
        photos_out, evidence_out, photo_rooms, _unproj, exp_warnings = export_yolo_sections(
            yolo_store,
            case_id,
            allow_layer3_extensions=True,
        )
        warnings.extend(exp_warnings)

        # 2. Case administrative metadata
        merged_rooms = sorted(
            {r.strip() for r in (*case_rec.rooms_covered, *photo_rooms) if isinstance(r, str) and r.strip()}
        )
        case_obj: dict[str, Any] = {
            "id": case_rec.case_id,
            "title": case_rec.title,
            "rooms_covered": merged_rooms,
        }
        if case_rec.case_type:
            case_obj["type"] = case_rec.case_type
        if case_rec.description:
            case_obj["description"] = case_rec.description
        if case_rec.location:
            case_obj["location"] = case_rec.location
        if case_rec.investigator:
            case_obj["investigator"] = case_rec.investigator
        if case_rec.incident_start or case_rec.incident_end:
            iw: dict[str, str] = {}
            if case_rec.incident_start:
                iw["start"] = case_rec.incident_start
            if case_rec.incident_end:
                iw["end"] = case_rec.incident_end
            case_obj["incident_window"] = iw

        # 3. Active non-archived notes + active confirmed grounded context records
        active_notes = ctx_svc.list_notes(case_id, include_archived=False)
        active_context = ctx_svc.list_context_records(case_id, status="active")

        ctx_by_note: dict[str, list[dict[str, Any]]] = {}
        standalone_context: list[dict[str, Any]] = []
        cat_counts: dict[str, int] = {}
        for rec in active_context:
            cat_counts[rec.category] = cat_counts.get(rec.category, 0) + 1
            compact = {
                "context_ref": rec.ref,
                "category": rec.category,
                "content": rec.content,
                "attribution": rec.attribution,
                "origin": rec.origin,
            }
            if rec.source_note_ref:
                ctx_by_note.setdefault(rec.source_note_ref, []).append(compact)
            else:
                standalone_context.append(compact)

        notes_out: list[dict[str, Any]] = []
        for note in sorted(active_notes, key=lambda n: n.note_id):
            n_entry: dict[str, Any] = {
                "ref": note.ref,
                "type": note.note_type,
                "text": note.current_content,
                "revision": note.current_revision,
            }
            grounded = ctx_by_note.get(note.ref)
            if grounded:
                n_entry["structured_context"] = grounded
            notes_out.append(n_entry)

        # 4. Active timeline events (exclude stale & superseded)
        tl_view = tl_svc.get_timeline(case_id)
        active_tl = [*tl_view.ordered_events, *tl_view.unresolved_events]
        timeline_out: list[dict[str, Any]] = []
        for ev in active_tl:
            if ev.normalized_start and ev.normalized_end:
                time_val = f"{ev.normalized_start} to {ev.normalized_end}"
            elif ev.normalized_start:
                time_val = ev.normalized_start
            else:
                time_val = "unresolved"

            source_val = f"{ev.attribution} ({ev.source_ref})" if ev.attribution else ev.source_ref
            if not source_val.strip():
                source_val = ev.source_context_ref or ev.ref

            timeline_out.append({
                "ref": ev.ref,
                "time": time_val,
                "description": ev.description,
                "source": source_val,
                "precision": ev.temporal_precision,
                "original_expression": ev.original_expression,
                "source_ref": ev.source_ref,
                "source_revision": ev.source_revision,
                "evidence_refs": list(ev.evidence_refs),
            })

        # 5. Module 3 spatial map (single-plane, metric-only, integrity-verified)
        from src.spatial.exporter import build_spatial_analytical_export

        spatial_export = build_spatial_analytical_export(
            self.workspace,
            case_id,
            plane_id=spatial_plane_id,
        )
        warnings.extend(spatial_export.warnings)
        map_out: dict[str, Any] = spatial_export.map_data
        if spatial_export.evidence_map_refs:
            for ev_item in evidence_out:
                ev_ref = ev_item.get("ref")
                if isinstance(ev_ref, str) and ev_ref in spatial_export.evidence_map_refs:
                    ev_item["map_ref"] = spatial_export.evidence_map_refs[ev_ref]

        # 6. Derived facts (active confirmed summary + stale count)
        derived_facts: dict[str, Any] = {
            "active_context_counts": cat_counts,
            "standalone_context": standalone_context,
            "stale_timeline_events_count": len(tl_view.stale_events),
        }

        case_context: dict[str, Any] = {
            "case": case_obj,
            "evidence": evidence_out,
            "photos": photos_out,
            "map": map_out,
            "timeline": timeline_out,
            "notes": notes_out,
            "derived_facts": derived_facts,
        }

        # 7. Pre-analysis validation (Draft-07 + hygiene + ref resolution)
        self._validate_case_context(case_context)

        canonical = json.dumps(case_context, sort_keys=True, ensure_ascii=False)
        context_sha256 = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

        section_tokens = {
            section: estimate_tokens(case_context[section])
            for section in ("case", "evidence", "photos", "map", "timeline", "notes", "derived_facts")
        }
        estimated_tokens = estimate_tokens(case_context)
        budget_exceeded = estimated_tokens > budget

        if budget_exceeded:
            if enforce_budget:
                raise TokenBudgetExceededError(
                    f"Estimated case_context tokens ({estimated_tokens}) exceed budget ({budget}) for case '{case_id}'.",
                    estimated_tokens=estimated_tokens,
                    token_budget=budget,
                    section_breakdown=section_tokens,
                )
            warnings.append(
                f"Token budget exceeded: estimated {estimated_tokens} > budget {budget}."
            )

        return BuiltCaseContext(
            case_id=case_id,
            case_context=case_context,
            context_sha256=context_sha256,
            estimated_tokens=estimated_tokens,
            token_budget=budget,
            budget_exceeded=budget_exceeded,
            section_tokens=section_tokens,
            warnings=tuple(warnings),
        )

    def _validate_case_context(self, case_context: dict[str, Any]) -> None:
        if not self.schema_path.is_file():
            raise PromptBuildValidationError(f"Case context schema not found: {self.schema_path}")
        schema = json.loads(self.schema_path.read_text(encoding="utf-8"))
        validator = jsonschema.Draft7Validator(schema)
        errors = sorted(validator.iter_errors(case_context), key=lambda e: list(e.path))
        if errors:
            formatted = [
                f"{'.'.join(str(p) for p in err.path) or '<root>'}: {err.message}"
                for err in errors
            ]
            raise PromptBuildValidationError(
                f"Built case_context failed Draft-07 validation: {'; '.join(formatted)}"
            )

        prohibited = _find_prohibited_keys(case_context)
        if prohibited:
            raise PromptBuildValidationError(
                f"Prohibited image/mask/path/secret keys detected in case_context: {prohibited}"
            )

        # Verify internal references resolve via frozen refs.py
        for ev in case_context.get("evidence", []):
            for key in ("photo_ref", "det_ref", "map_ref"):
                ref_val = ev.get(key)
                if ref_val is not None and resolve_ref(case_context, ref_val) is None:
                    raise PromptBuildValidationError(
                        f"Unresolvable {key}={ref_val!r} on evidence '{ev.get('ref')}'."
                    )

        for tl in case_context.get("timeline", []):
            src_ref = tl.get("source_ref")
            if isinstance(src_ref, str) and src_ref.startswith("notes."):
                if resolve_ref(case_context, src_ref) is None:
                    raise PromptBuildValidationError(
                        f"Unresolvable timeline source_ref={src_ref!r} on '{tl.get('ref')}'."
                    )
            for ev_ref in tl.get("evidence_refs", []):
                if resolve_ref(case_context, ev_ref) is None:
                    raise PromptBuildValidationError(
                        f"Unresolvable timeline evidence_ref={ev_ref!r} on '{tl.get('ref')}'."
                    )
