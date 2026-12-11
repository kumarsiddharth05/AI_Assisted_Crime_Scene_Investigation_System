"""Versioned 3-layer forensic vocabulary configuration, validator, and loader for Module 2."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_VOCAB_PATH = Path(__file__).resolve().parent / "vocab" / "forensic_vocab_v1.json"

VALID_LAYERS = frozenset({"default", "contextual", "custom"})
VALID_PRIORITIES = frozenset({"P0", "P1", "P2", "P3"})

# Guard against autonomous chemical/biological identification claims in display labels.
_DISALLOWED_CHEMICAL_CLAIMS = (
    "confirmed blood",
    "verified blood",
    "chemical blood",
    "confirmed dna",
    "verified dna",
)


def _validate_threshold(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number in (0.0, 1.0], got {value!r}")
    fval = float(value)
    if not math.isfinite(fval) or not (0.0 < fval <= 1.0):
        raise ValueError(f"{name} must be in (0.0, 1.0], got {value!r}")
    return fval


def _validate_display_label(canonical_label: str, display_label: str) -> None:
    if not isinstance(display_label, str) or not display_label.strip():
        raise ValueError(f"display_label for '{canonical_label}' must be a non-empty string")
    lowered = display_label.lower()
    for phrase in _DISALLOWED_CHEMICAL_CLAIMS:
        if phrase in lowered:
            raise ValueError(
                f"display_label '{display_label}' for '{canonical_label}' must not claim confirmed chemical identification"
            )
    if "blood" in canonical_label.lower() and "suspected" not in lowered:
        raise ValueError(
            f"display_label '{display_label}' for '{canonical_label}' must include 'suspected' to avoid claiming chemical blood identification"
        )


@dataclass(frozen=True)
class ConceptSpec:
    """Immutable specification for a single SAM 3 forensic detection concept."""

    concept_id: str
    canonical_label: str
    display_label: str
    layer: str
    category: str
    prompts: tuple[str, ...]
    experimental_prompts: tuple[str, ...] = ()
    enabled_by_default: bool = True
    confidence_threshold: float = 0.25
    mask_threshold: float = 0.50
    priority: str = "P3"
    configuration_version: str = "1.0.0"

    def __post_init__(self) -> None:
        if not isinstance(self.concept_id, str) or not self.concept_id.strip():
            raise ValueError("concept_id must be a non-empty string")
        if not isinstance(self.canonical_label, str) or not self.canonical_label.strip():
            raise ValueError("canonical_label must be a non-empty string")
        _validate_display_label(self.canonical_label, self.display_label)

        if self.layer not in VALID_LAYERS:
            raise ValueError(f"Invalid layer '{self.layer}'; expected one of {sorted(VALID_LAYERS)}")
        if self.priority not in VALID_PRIORITIES:
            raise ValueError(f"Invalid priority '{self.priority}'; expected one of {sorted(VALID_PRIORITIES)}")
        if not isinstance(self.category, str) or not self.category.strip():
            raise ValueError("category must be a non-empty string")
        if not isinstance(self.configuration_version, str) or not self.configuration_version.strip():
            raise ValueError("configuration_version must be a non-empty string")

        prompts_tuple = tuple(p.strip() for p in self.prompts if isinstance(p, str) and p.strip())
        if len(prompts_tuple) == 0 or len(prompts_tuple) != len(self.prompts):
            raise ValueError(f"prompts for '{self.canonical_label}' must be a non-empty sequence of non-blank strings")
        object.__setattr__(self, "prompts", prompts_tuple)

        exp_tuple = tuple(p.strip() for p in self.experimental_prompts if isinstance(p, str) and p.strip())
        if len(exp_tuple) != len(self.experimental_prompts):
            raise ValueError(f"experimental_prompts for '{self.canonical_label}' must not contain blank strings")
        object.__setattr__(self, "experimental_prompts", exp_tuple)

        object.__setattr__(self, "confidence_threshold", _validate_threshold(self.confidence_threshold, "confidence_threshold"))
        object.__setattr__(self, "mask_threshold", _validate_threshold(self.mask_threshold, "mask_threshold"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "concept_id": self.concept_id,
            "canonical_label": self.canonical_label,
            "display_label": self.display_label,
            "layer": self.layer,
            "category": self.category,
            "prompts": list(self.prompts),
            "experimental_prompts": list(self.experimental_prompts),
            "enabled_by_default": self.enabled_by_default,
            "confidence_threshold": self.confidence_threshold,
            "mask_threshold": self.mask_threshold,
            "priority": self.priority,
            "configuration_version": self.configuration_version,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConceptSpec:
        return cls(
            concept_id=str(data["concept_id"]),
            canonical_label=str(data["canonical_label"]),
            display_label=str(data["display_label"]),
            layer=str(data["layer"]),
            category=str(data["category"]),
            prompts=tuple(data.get("prompts", ())),
            experimental_prompts=tuple(data.get("experimental_prompts", ())),
            enabled_by_default=bool(data.get("enabled_by_default", True)),
            confidence_threshold=float(data.get("confidence_threshold", 0.25)),
            mask_threshold=float(data.get("mask_threshold", 0.50)),
            priority=str(data.get("priority", "P3")),
            configuration_version=str(data.get("configuration_version", "1.0.0")),
        )


@dataclass(frozen=True)
class ForensicVocabulary:
    """Immutable, versioned 3-layer forensic vocabulary configuration."""

    configuration_version: str
    concepts: tuple[ConceptSpec, ...]
    categories: tuple[str, ...] = ()
    baseline_reference: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.configuration_version, str) or not self.configuration_version.strip():
            raise ValueError("configuration_version must be a non-empty string")
        if not self.concepts:
            raise ValueError("ForensicVocabulary must contain at least one ConceptSpec")

        seen_ids: set[str] = set()
        seen_labels: set[str] = set()
        for c in self.concepts:
            if c.concept_id in seen_ids:
                raise ValueError(f"Duplicate concept_id: '{c.concept_id}'")
            seen_ids.add(c.concept_id)

            norm_label = c.canonical_label.strip().lower()
            if norm_label in seen_labels:
                raise ValueError(f"Duplicate canonical_label: '{c.canonical_label}'")
            seen_labels.add(norm_label)

        if not self.categories:
            inferred = tuple(dict.fromkeys(c.category for c in self.concepts))
            object.__setattr__(self, "categories", inferred)
        else:
            cat_set = set(self.categories)
            for c in self.concepts:
                if c.category not in cat_set:
                    raise ValueError(f"Concept '{c.concept_id}' references unknown category '{c.category}'")

    def to_dict(self) -> dict[str, Any]:
        return {
            "configuration_version": self.configuration_version,
            "baseline_reference": dict(self.baseline_reference),
            "categories": list(self.categories),
            "concepts": [c.to_dict() for c in self.concepts],
        }

    def config_sha256(self) -> str:
        """Return deterministic SHA-256 over canonical sorted JSON for reproducibility."""
        canonical_json = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()

    def active_concepts(
        self,
        include_contextual: bool = False,
        categories: list[str] | None = None,
        priorities: list[str] | None = None,
    ) -> list[ConceptSpec]:
        """Deterministic selection across Layer 1 (default), Layer 2 (contextual), and Layer 3 (custom)."""
        allowed_layers = {"default", "custom"}
        if include_contextual:
            allowed_layers.add("contextual")

        cat_filter = set(categories) if categories is not None else None
        pri_filter = set(priorities) if priorities is not None else None

        selected: list[ConceptSpec] = []
        for concept in self.concepts:
            if concept.layer not in allowed_layers:
                continue
            if not include_contextual and concept.layer == "contextual":
                continue
            if cat_filter is not None and concept.category not in cat_filter:
                continue
            if pri_filter is not None and concept.priority not in pri_filter:
                continue
            selected.append(concept)
        return selected

    def with_custom_concepts(
        self,
        custom_prompts: list[str],
        *,
        confidence_threshold: float = 0.25,
        mask_threshold: float = 0.50,
    ) -> ForensicVocabulary:
        """Return a new immutable ForensicVocabulary adding Layer 3 investigator-defined concepts."""
        conf_val = _validate_threshold(confidence_threshold, "confidence_threshold")
        mask_val = _validate_threshold(mask_threshold, "mask_threshold")

        existing_terms: set[str] = set()
        for c in self.concepts:
            existing_terms.add(c.canonical_label.strip().lower())
            existing_terms.add(c.display_label.strip().lower())
            for p in c.prompts:
                existing_terms.add(p.strip().lower())
            for ep in c.experimental_prompts:
                existing_terms.add(ep.strip().lower())

        existing_ids = {c.concept_id for c in self.concepts}
        next_idx = len(self.concepts) + 1
        new_concepts: list[ConceptSpec] = list(self.concepts)
        batch_seen: set[str] = set()

        for raw_prompt in custom_prompts:
            if not isinstance(raw_prompt, str) or not raw_prompt.strip():
                raise ValueError("Custom prompt must be a non-empty string")
            cleaned = raw_prompt.strip()
            norm = cleaned.lower()
            if norm in batch_seen:
                raise ValueError(f"Duplicate custom prompt in request: '{cleaned}'")
            if norm in existing_terms:
                raise ValueError(f"Custom prompt '{cleaned}' duplicates an existing vocabulary term")
            batch_seen.add(norm)

            canonical = re.sub(r"[^a-z0-9]+", "_", norm).strip("_") or f"custom_{next_idx}"
            if canonical in existing_terms:
                raise ValueError(f"Custom canonical label '{canonical}' duplicates an existing vocabulary term")
            existing_terms.add(norm)
            existing_terms.add(canonical)

            while f"CUS_{next_idx:03d}" in existing_ids:
                next_idx += 1
            cid = f"CUS_{next_idx:03d}"
            existing_ids.add(cid)
            next_idx += 1

            new_concepts.append(
                ConceptSpec(
                    concept_id=cid,
                    canonical_label=canonical,
                    display_label=cleaned,
                    layer="custom",
                    category="custom",
                    prompts=(cleaned,),
                    experimental_prompts=(),
                    enabled_by_default=True,
                    confidence_threshold=conf_val,
                    mask_threshold=mask_val,
                    priority="P1",
                    configuration_version=self.configuration_version,
                )
            )

        new_categories = self.categories if "custom" in self.categories else (*self.categories, "custom")
        return ForensicVocabulary(
            configuration_version=self.configuration_version,
            concepts=tuple(new_concepts),
            categories=new_categories,
            baseline_reference=dict(self.baseline_reference),
        )

    def resolve_canonical_label(self, text: str) -> tuple[str, str]:
        """Map any exact prompt, experimental prompt, canonical label, or display label to (canonical, display)."""
        if not isinstance(text, str):
            return ("", "")
        cleaned = text.strip()
        if not cleaned:
            return ("", "")
        norm = cleaned.lower()

        for concept in self.concepts:
            candidates = (
                concept.canonical_label,
                concept.display_label,
                *concept.prompts,
                *concept.experimental_prompts,
            )
            if any(c.strip().lower() == norm for c in candidates):
                return (concept.canonical_label, concept.display_label)

        fallback_canonical = re.sub(r"[^a-z0-9]+", "_", norm).strip("_") or norm
        return (fallback_canonical, cleaned)

    def export_colab_prompt_manifest(self, include_experimental: bool = False) -> dict[str, Any]:
        """Export a compact JSON-serializable manifest for Colab V3-Part B experiments."""
        prompt_to_canonical: dict[str, str] = {}
        concept_entries: list[dict[str, Any]] = []

        for concept in self.concepts:
            active_prompts = list(concept.prompts)
            if include_experimental:
                active_prompts.extend(concept.experimental_prompts)
            for p in active_prompts:
                prompt_to_canonical[p.lower()] = concept.canonical_label
            concept_entries.append(
                {
                    "concept_id": concept.concept_id,
                    "canonical_label": concept.canonical_label,
                    "display_label": concept.display_label,
                    "layer": concept.layer,
                    "category": concept.category,
                    "priority": concept.priority,
                    "prompts": active_prompts,
                    "confidence_threshold": concept.confidence_threshold,
                    "mask_threshold": concept.mask_threshold,
                }
            )

        return {
            "configuration_version": self.configuration_version,
            "config_sha256": self.config_sha256(),
            "include_experimental": include_experimental,
            "categories": list(self.categories),
            "concepts": concept_entries,
            "prompt_to_canonical": prompt_to_canonical,
        }


def load_vocabulary(path: Path | None = None) -> ForensicVocabulary:
    """Load and validate a ForensicVocabulary from JSON (defaults to forensic_vocab_v1.json)."""
    target = path if path is not None else DEFAULT_VOCAB_PATH
    raw = json.loads(target.read_text(encoding="utf-8"))

    raw_cats = raw.get("categories", ())
    if isinstance(raw_cats, dict):
        categories = tuple(raw_cats.keys())
    else:
        categories = tuple(raw_cats)

    concepts = tuple(ConceptSpec.from_dict(item) for item in raw.get("concepts", ()))
    return ForensicVocabulary(
        configuration_version=str(raw["configuration_version"]),
        concepts=concepts,
        categories=categories,
        baseline_reference=dict(raw.get("baseline_reference", {})),
    )
