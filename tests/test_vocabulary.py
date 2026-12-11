"""Offline unit tests for the versioned 3-layer forensic vocabulary (V3-A)."""

from __future__ import annotations

import json
from collections import Counter

import pytest

from src.yolo import ConceptSpec, ForensicVocabulary, load_vocabulary


def test_load_default_forensic_vocab_v1() -> None:
    vocab = load_vocabulary()
    assert vocab.configuration_version == "1.0.0"
    assert len(vocab.concepts) == 30
    assert len(vocab.categories) == 8
    assert list(vocab.categories) == [
        "physical_evidence",
        "trace_evidence_candidates",
        "forensic_equipment",
        "personal_belongings",
        "documents_and_accessories",
        "containers",
        "scene_context",
        "miscellaneous",
    ]

    priority_counts = Counter(c.priority for c in vocab.concepts)
    assert priority_counts == {"P0": 2, "P1": 3, "P2": 2, "P3": 23}

    by_label = {c.canonical_label: c for c in vocab.concepts}
    assert by_label["bloodstain"].display_label == "Suspected bloodstain"
    assert by_label["bloodstain"].priority == "P0"
    assert by_label["numbered_evidence_marker"].priority == "P0"

    # Deterministic SHA-256 across independent loads
    h1 = vocab.config_sha256()
    h2 = load_vocabulary().config_sha256()
    assert len(h1) == 64
    assert h1 == h2


def test_validation_failures() -> None:
    base = ConceptSpec(
        concept_id="CON_001",
        canonical_label="handgun",
        display_label="Handgun",
        layer="default",
        category="physical_evidence",
        prompts=("handgun",),
    )

    # Duplicate concept_id
    with pytest.raises(ValueError, match="Duplicate concept_id"):
        ForensicVocabulary(
            configuration_version="1.0.0",
            concepts=(
                base,
                ConceptSpec(
                    concept_id="CON_001",
                    canonical_label="knife",
                    display_label="Knife",
                    layer="default",
                    category="physical_evidence",
                    prompts=("knife",),
                ),
            ),
        )

    # Duplicate canonical_label
    with pytest.raises(ValueError, match="Duplicate canonical_label"):
        ForensicVocabulary(
            configuration_version="1.0.0",
            concepts=(
                base,
                ConceptSpec(
                    concept_id="CON_002",
                    canonical_label="handgun",
                    display_label="Handgun",
                    layer="default",
                    category="physical_evidence",
                    prompts=("pistol",),
                ),
            ),
        )

    # Empty prompts
    with pytest.raises(ValueError, match="prompts"):
        ConceptSpec(
            concept_id="CON_001",
            canonical_label="handgun",
            display_label="Handgun",
            layer="default",
            category="physical_evidence",
            prompts=(),
        )

    # Out-of-range thresholds
    for bad_val in (0.0, -0.1, 1.01, float("nan")):
        with pytest.raises(ValueError, match="confidence_threshold"):
            ConceptSpec(
                concept_id="CON_001",
                canonical_label="handgun",
                display_label="Handgun",
                layer="default",
                category="physical_evidence",
                prompts=("handgun",),
                confidence_threshold=bad_val,
            )
        with pytest.raises(ValueError, match="mask_threshold"):
            ConceptSpec(
                concept_id="CON_001",
                canonical_label="handgun",
                display_label="Handgun",
                layer="default",
                category="physical_evidence",
                prompts=("handgun",),
                mask_threshold=bad_val,
            )

    # Invalid layer / priority
    with pytest.raises(ValueError, match="Invalid layer"):
        ConceptSpec(
            concept_id="CON_001",
            canonical_label="handgun",
            display_label="Handgun",
            layer="experimental",
            category="physical_evidence",
            prompts=("handgun",),
        )

    with pytest.raises(ValueError, match="Invalid priority"):
        ConceptSpec(
            concept_id="CON_001",
            canonical_label="handgun",
            display_label="Handgun",
            layer="default",
            category="physical_evidence",
            prompts=("handgun",),
            priority="P9",
        )

    # Chemical identification guard
    with pytest.raises(ValueError, match="chemical identification"):
        ConceptSpec(
            concept_id="CON_007",
            canonical_label="bloodstain",
            display_label="Confirmed bloodstain",
            layer="default",
            category="trace_evidence_candidates",
            prompts=("bloodstain",),
        )
    with pytest.raises(ValueError, match="suspected"):
        ConceptSpec(
            concept_id="CON_007",
            canonical_label="bloodstain",
            display_label="Bloodstain",
            layer="default",
            category="trace_evidence_candidates",
            prompts=("bloodstain",),
        )


def test_layer_category_and_priority_filtering() -> None:
    vocab = load_vocabulary()

    default_only = vocab.active_concepts(include_contextual=False)
    assert len(default_only) == 18
    assert all(c.layer == "default" for c in default_only)

    with_contextual = vocab.active_concepts(include_contextual=True)
    assert len(with_contextual) == 30

    phys_p1 = vocab.active_concepts(categories=["physical_evidence"], priorities=["P1"])
    assert [c.canonical_label for c in phys_p1] == ["handgun", "knife"]

    p0_only = vocab.active_concepts(priorities=["P0"])
    assert {c.canonical_label for c in p0_only} == {"bloodstain", "numbered_evidence_marker"}


def test_layer3_with_custom_concepts_immutable_and_validated() -> None:
    base = load_vocabulary()
    base_hash = base.config_sha256()

    extended = base.with_custom_concepts(["padlock", "crowbar"], confidence_threshold=0.30, mask_threshold=0.55)
    assert len(base.concepts) == 30
    assert base.config_sha256() == base_hash
    assert len(extended.concepts) == 32

    active = extended.active_concepts(include_contextual=False)
    custom_active = [c for c in active if c.layer == "custom"]
    assert len(custom_active) == 2
    assert all(c.priority == "P1" for c in custom_active)
    assert all(c.confidence_threshold == 0.30 and c.mask_threshold == 0.55 for c in custom_active)

    with pytest.raises(ValueError, match="non-empty string"):
        base.with_custom_concepts(["   "])

    with pytest.raises(ValueError, match="Duplicate custom prompt"):
        base.with_custom_concepts(["padlock", "Padlock"])

    with pytest.raises(ValueError, match="duplicates an existing vocabulary term"):
        base.with_custom_concepts(["handgun"])


def test_resolve_canonical_label_v35_synonyms_and_fallback() -> None:
    vocab = load_vocabulary()

    expected_mappings = {
        "pistol": ("handgun", "Handgun"),
        "  Kitchen Knife ": ("knife", "Knife"),
        "reddish stain": ("bloodstain", "Suspected bloodstain"),
        "yellow evidence marker": ("numbered_evidence_marker", "Numbered evidence marker"),
        "blue nitrile glove": ("disposable_glove", "Disposable glove"),
        "footwear impression": ("shoe_print", "Shoe print"),
        "currency note": ("paper_banknote", "Paper banknote"),
        "smartphone": ("mobile_phone", "Mobile phone"),
    }
    for query, expected in expected_mappings.items():
        assert vocab.resolve_canonical_label(query) == expected

    # Unknown custom string falls back cleanly without inventing a taxonomy label
    assert vocab.resolve_canonical_label("  Red Suitcase ") == ("red_suitcase", "Red Suitcase")
    assert vocab.resolve_canonical_label("   ") == ("", "")


def test_export_colab_prompt_manifest() -> None:
    vocab = load_vocabulary()
    manifest_base = vocab.export_colab_prompt_manifest(include_experimental=False)
    manifest_exp = vocab.export_colab_prompt_manifest(include_experimental=True)

    assert manifest_base["configuration_version"] == "1.0.0"
    assert manifest_base["config_sha256"] == vocab.config_sha256()
    assert manifest_base["config_sha256"] == manifest_exp["config_sha256"]
    assert len(manifest_base["concepts"]) == 30
    assert "pistol" not in manifest_base["prompt_to_canonical"]
    assert manifest_exp["prompt_to_canonical"]["pistol"] == "handgun"

    # Must be JSON-serializable
    serialized = json.dumps(manifest_exp)
    assert "numbered_evidence_marker" in serialized


def test_split_manifest_v1_structure_and_integrity() -> None:
    from scripts.sam3_v3_colab_experiment import load_split_manifest

    manifest = load_split_manifest()
    assert manifest["manifest_version"] == "1.0.0"
    assert manifest["total_photos"] == 27
    assert manifest["dev_count"] == 7
    assert manifest["eval_count"] == 20
    assert manifest["duplicate_sha256s"] == []

    photos = manifest["photos"]
    assert len(photos) == 27
    photo_ids = [p["photo_id"] for p in photos]
    assert len(set(photo_ids)) == 27

    dev_photos = [p for p in photos if p["split"] == "dev"]
    eval_photos = [p for p in photos if p["split"] == "eval"]
    assert len(dev_photos) == 7
    assert len(eval_photos) == 20
    assert sum(1 for p in dev_photos if p["source_folder"] == "Labelled") == 3
    assert sum(1 for p in dev_photos if p["source_folder"] == "Unlabelled") == 4
    assert sum(1 for p in eval_photos if p["source_folder"] == "Labelled") == 10
    assert sum(1 for p in eval_photos if p["source_folder"] == "Unlabelled") == 10

    for entry in photos:
        sha = entry["sha256"]
        assert isinstance(sha, str) and len(sha) == 64
        assert all(ch in "0123456789abcdef" for ch in sha)
        assert entry["width"] > 0 and entry["height"] > 0


def test_colab_runner_dev_guard_plan_and_summary() -> None:
    from scripts.sam3_v3_colab_experiment import (
        build_v3_experiment_plan,
        load_split_manifest,
        select_dev_photos,
        summarize_experiment_results,
    )

    manifest = load_split_manifest()
    dev_only = select_dev_photos(manifest)
    assert len(dev_only) == 7
    assert all(p["split"] == "dev" for p in dev_only)

    eval_id = next(p["photo_id"] for p in manifest["photos"] if p["split"] == "eval")
    with pytest.raises(ValueError, match="Dev-Only Guard"):
        select_dev_photos(manifest, photo_ids=[dev_only[0]["photo_id"], eval_id])

    vocab = load_vocabulary()
    plan = build_v3_experiment_plan(vocab)
    planned_labels = {item["canonical_label"] for item in plan}
    assert planned_labels == {
        "bloodstain",
        "numbered_evidence_marker",
        "disposable_glove",
        "knife",
        "handgun",
        "shoe_print",
        "bullet_casing",
    }
    blood_item = next(item for item in plan if item["canonical_label"] == "bloodstain")
    assert blood_item["display_label"] == "Suspected bloodstain"
    assert "reddish stain" in blood_item["candidate_prompts"]

    synthetic_records = [
        {
            "photo_id": "IMG_001",
            "canonical_label": "handgun",
            "prompt_role": "baseline",
            "prompt_text": "handgun",
            "candidate_count": 2,
            "confidences": [0.40, 0.60],
            "mask_areas": [100.0, 200.0],
            "latency_ms": 120.0,
        },
        {
            "photo_id": "IMG_001",
            "canonical_label": "handgun",
            "prompt_role": "experimental",
            "prompt_text": "pistol",
            "candidate_count": 3,
            "confidences": [0.30, 0.50, 0.70],
            "mask_areas": [90.0, 150.0, 210.0],
            "latency_ms": 130.0,
        },
    ]
    summary = summarize_experiment_results(synthetic_records)
    assert summary["total_runs"] == 2
    by_prompt = {row["prompt_text"]: row for row in summary["prompt_summaries"]}
    assert by_prompt["handgun"]["candidate_delta_vs_baseline"] == 0
    assert by_prompt["pistol"]["candidate_delta_vs_baseline"] == 1
    assert by_prompt["pistol"]["confidence_stats"] == {"min": 0.3, "median": 0.5, "max": 0.7}

