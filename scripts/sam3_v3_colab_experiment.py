"""Reproducible Stage V3-B Colab prompt-experiment runner for facebook/sam3.

Offline-safe: imports torch/transformers/PIL lazily only inside `run_colab_experiment`,
enforces the V3-10 dev-only split guard, verifies SHA-256 photo identity, and writes
all outputs to a fresh timestamped directory without touching the 27-photo baseline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.yolo.preview import read_exif_orientation
from src.yolo.store import YoloCaseStore
from src.yolo.vocabulary import ForensicVocabulary, load_vocabulary

DEFAULT_MANIFEST_PATH = REPO_ROOT / "src" / "yolo" / "vocab" / "dataset_split_manifest_v1.json"
DEFAULT_DATASET_DIR = REPO_ROOT / "data" / "models" / "evaluation" / "Mock_Crime_Scene_Photos"


def _natural_sort_key(name: str) -> list[int | str]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", name)]


def _evenly_spaced_indices(total: int, count: int) -> set[int]:
    if count <= 0:
        return set()
    if count == 1:
        return {0}
    return {round(i * (total - 1) / (count - 1)) for i in range(count)}


def build_split_manifest(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    output_path: Path | None = DEFAULT_MANIFEST_PATH,
) -> dict[str, Any]:
    """Build the deterministic 7-dev / 20-eval SHA-256 split manifest (read-only on photos)."""
    store = YoloCaseStore()
    entries: list[dict[str, Any]] = []
    photo_idx = 1

    for folder, dev_count in (("Labelled", 3), ("Unlabelled", 4)):
        folder_dir = dataset_dir / folder
        if not folder_dir.is_dir():
            raise FileNotFoundError(f"Expected dataset subfolder not found: {folder_dir}")
        files = sorted((p for p in folder_dir.iterdir() if p.is_file()), key=lambda p: _natural_sort_key(p.name))
        dev_indices = _evenly_spaced_indices(len(files), dev_count)
        if len(dev_indices) != dev_count:
            raise ValueError(f"Could not select {dev_count} evenly spaced indices from {len(files)} files in {folder}")

        for idx, img_path in enumerate(files):
            raw = img_path.read_bytes()
            sha256 = hashlib.sha256(raw).hexdigest()
            _fmt, width, height = store._inspect_image_header(raw)
            exif_orientation = read_exif_orientation(raw)
            entries.append(
                {
                    "photo_id": f"IMG_{photo_idx:03d}",
                    "filename": img_path.name,
                    "source_folder": folder,
                    "relative_path": f"{folder}/{img_path.name}",
                    "sha256": sha256,
                    "file_size_bytes": len(raw),
                    "width": width,
                    "height": height,
                    "exif_orientation": exif_orientation,
                    "split": "dev" if idx in dev_indices else "eval",
                }
            )
            photo_idx += 1

    sha_counts: dict[str, int] = defaultdict(int)
    for entry in entries:
        sha_counts[entry["sha256"]] += 1
    duplicate_shas = sorted(sha for sha, cnt in sha_counts.items() if cnt > 1)

    manifest: dict[str, Any] = {
        "manifest_version": "1.0.0",
        "dataset_name": dataset_dir.name,
        "split_policy": (
            "Stratified evenly spaced natural-sorted internal split: "
            "3 Labelled + 4 Unlabelled -> dev (7); remaining 10 Labelled + 10 Unlabelled -> eval (20)."
        ),
        "internal_split_note": (
            "Internal split of the 27-photo dataset (not an unseen external test set, per V3.7). "
            "Eval photos are strictly reserved for Stage V5."
        ),
        "total_photos": len(entries),
        "dev_count": sum(1 for e in entries if e["split"] == "dev"),
        "eval_count": sum(1 for e in entries if e["split"] == "eval"),
        "duplicate_sha256s": duplicate_shas,
        "photos": entries,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return manifest


def load_split_manifest(path: Path | None = None) -> dict[str, Any]:
    target = path if path is not None else DEFAULT_MANIFEST_PATH
    return json.loads(target.read_text(encoding="utf-8"))


def select_dev_photos(
    manifest: dict[str, Any],
    photo_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """V3-10 hard dev-only guard: returns dev photos and refuses any eval photo."""
    photos = manifest.get("photos", [])
    by_id = {p["photo_id"]: p for p in photos}

    if photo_ids is not None:
        selected: list[dict[str, Any]] = []
        for pid in photo_ids:
            if pid not in by_id:
                raise ValueError(f"Unknown photo_id '{pid}' in manifest")
            entry = by_id[pid]
            if entry.get("split") != "dev":
                raise ValueError(
                    f"V3-10 Dev-Only Guard: photo '{pid}' ({entry.get('filename')}) belongs to "
                    f"split='{entry.get('split')}' and is reserved for Stage V5."
                )
            selected.append(entry)
        return selected

    dev_entries = [p for p in photos if p.get("split") == "dev"]
    for entry in dev_entries:
        if entry.get("split") != "dev":
            raise ValueError(f"V3-10 Dev-Only Guard: non-dev entry detected: {entry}")
    if not dev_entries:
        raise ValueError("No 'dev' split entries found in manifest")
    return dev_entries


def verify_photo_sha256(entry: dict[str, Any], dataset_dir: Path) -> Path:
    """Verify actual photo SHA-256 against manifest entry before inference."""
    photo_path = dataset_dir / entry["relative_path"]
    if not photo_path.is_file():
        raise FileNotFoundError(f"Dataset photo missing: {photo_path}")
    actual_sha = hashlib.sha256(photo_path.read_bytes()).hexdigest()
    expected_sha = entry["sha256"]
    if actual_sha != expected_sha:
        raise ValueError(
            f"SHA-256 mismatch for {entry['photo_id']} ({entry['filename']}): "
            f"expected {expected_sha}, got {actual_sha}"
        )
    return photo_path


def build_v3_experiment_plan(
    vocab: ForensicVocabulary,
    priorities: tuple[str, ...] = ("P0", "P1", "P2"),
) -> list[dict[str, Any]]:
    """Build the P0/P1/P2 baseline vs. V3.5 candidate prompt comparison matrix."""
    concepts = vocab.active_concepts(include_contextual=True, priorities=list(priorities))
    plan: list[dict[str, Any]] = []
    for concept in concepts:
        plan.append(
            {
                "concept_id": concept.concept_id,
                "canonical_label": concept.canonical_label,
                "display_label": concept.display_label,
                "priority": concept.priority,
                "category": concept.category,
                "baseline_prompt": concept.prompts[0],
                "candidate_prompts": list(concept.experimental_prompts),
                "confidence_threshold": concept.confidence_threshold,
                "mask_threshold": concept.mask_threshold,
            }
        )
    return plan


def _quantiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"min": None, "median": None, "max": None}
    return {
        "min": round(min(values), 4),
        "median": round(statistics.median(values), 4),
        "max": round(max(values), 4),
    }


def summarize_experiment_results(raw_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate candidate counts, confidence quantiles, mask areas, and baseline deltas."""
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in raw_records:
        key = (
            str(rec["canonical_label"]),
            str(rec["prompt_role"]),
            str(rec["prompt_text"]),
        )
        grouped[key].append(rec)

    baseline_totals: dict[str, int] = {}
    for (canonical, role, _prompt), items in grouped.items():
        if role == "baseline":
            baseline_totals[canonical] = sum(int(i.get("candidate_count", 0)) for i in items)

    rows: list[dict[str, Any]] = []
    for (canonical, role, prompt), items in sorted(grouped.items()):
        total_cands = sum(int(i.get("candidate_count", 0)) for i in items)
        all_confs = [float(c) for i in items for c in i.get("confidences", ())]
        all_areas = [float(a) for i in items for a in i.get("mask_areas", ())]
        latencies = [float(i.get("latency_ms", 0.0)) for i in items]
        base_total = baseline_totals.get(canonical, 0)
        rows.append(
            {
                "canonical_label": canonical,
                "prompt_role": role,
                "prompt_text": prompt,
                "photos_evaluated": len(items),
                "total_candidates": total_cands,
                "candidate_delta_vs_baseline": total_cands - base_total if role != "baseline" else 0,
                "confidence_stats": _quantiles(all_confs),
                "mask_area_stats": _quantiles(all_areas),
                "latency_ms_stats": _quantiles(latencies),
            }
        )

    return {
        "total_runs": len(raw_records),
        "prompt_summaries": rows,
    }


def _get_hf_token() -> str | None:
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    try:
        from google.colab import userdata  # type: ignore[import-not-found]
        return userdata.get("HF_TOKEN")
    except Exception:
        return None


def run_colab_experiment(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    vocab_path: Path | None = None,
    output_root: Path = Path("sam3_v3_runs"),
    model_id: str = "facebook/sam3",
    priorities: tuple[str, ...] = ("P0", "P1", "P2"),
    photo_ids: list[str] | None = None,
) -> Path:
    """Execute Stage V3-B prompt experiments on dev photos only in Colab (Tesla T4 FP16)."""
    import torch  # type: ignore[import-not-found]
    from PIL import Image, ImageDraw, ImageOps  # type: ignore[import-not-found]
    from transformers import Sam3Model, Sam3Processor  # type: ignore[import-not-found]
    import transformers  # type: ignore[import-not-found]

    vocab = load_vocabulary(vocab_path)
    manifest = load_split_manifest(manifest_path)
    dev_photos = select_dev_photos(manifest, photo_ids=photo_ids)
    plan = build_v3_experiment_plan(vocab, priorities=priorities)

    verified_paths = [(entry, verify_photo_sha256(entry, dataset_dir)) for entry in dev_photos]

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = output_root / f"sam3_v3_experiments_{ts}"
    overlays_dir = out_dir / "overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)

    token = _get_hf_token()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    processor = Sam3Processor.from_pretrained(model_id, token=token)
    model = Sam3Model.from_pretrained(model_id, torch_dtype=dtype, token=token).to(device)
    model.eval()
    checkpoint_rev = getattr(getattr(model, "config", None), "_commit_hash", "unknown")

    raw_records: list[dict[str, Any]] = []
    for entry, img_path in verified_paths:
        with Image.open(img_path) as im:
            rgb_img = ImageOps.exif_transpose(im).convert("RGB")

        for item in plan:
            prompts_to_run = [("baseline", item["baseline_prompt"])] + [
                ("experimental", p) for p in item["candidate_prompts"]
            ]
            for role, prompt_text in prompts_to_run:
                t0 = time.perf_counter()
                inputs = processor(images=rgb_img, text=prompt_text, return_tensors="pt").to(device)
                with torch.no_grad():
                    outputs = model(**inputs)
                results = processor.post_process_instance_segmentation(
                    outputs,
                    threshold=item["confidence_threshold"],
                    mask_threshold=item["mask_threshold"],
                    target_sizes=inputs.get("original_sizes").tolist(),
                )[0]
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

                scores = [float(s) for s in results["scores"].detach().cpu().tolist()]
                boxes = results["boxes"].detach().cpu().tolist()
                masks = results["masks"].detach().cpu().numpy()
                mask_areas = [float(m.sum()) for m in masks]

                raw_records.append(
                    {
                        "photo_id": entry["photo_id"],
                        "filename": entry["filename"],
                        "canonical_label": item["canonical_label"],
                        "display_label": item["display_label"],
                        "priority": item["priority"],
                        "prompt_role": role,
                        "prompt_text": prompt_text,
                        "candidate_count": len(scores),
                        "confidences": scores,
                        "mask_areas": mask_areas,
                        "latency_ms": latency_ms,
                    }
                )

                if boxes:
                    overlay = rgb_img.copy()
                    draw = ImageDraw.Draw(overlay)
                    for box, score in zip(boxes, scores):
                        draw.rectangle(box, outline=(255, 215, 0), width=3)
                        draw.text((box[0], max(0.0, box[1] - 12)), f"{item['display_label']} {score:.2f}", fill=(255, 215, 0))
                    safe_prompt = re.sub(r"[^a-z0-9]+", "_", prompt_text.lower()).strip("_")
                    overlay.save(overlays_dir / f"{entry['photo_id']}_{item['canonical_label']}_{safe_prompt}.png")

    summary = summarize_experiment_results(raw_records)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_id": model_id,
        "checkpoint_revision": checkpoint_rev,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "device": device,
        "vocab_configuration_version": vocab.configuration_version,
        "vocab_config_sha256": vocab.config_sha256(),
        "dev_photo_ids": [e["photo_id"] for e in dev_photos],
        "summary": summary,
        "raw_records": raw_records,
    }
    (out_dir / "v3_prompt_comparison_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_lines = [
        "# Stage V3-B Prompt Comparison Summary",
        f"- Model: `{model_id}` (rev: `{checkpoint_rev}`)",
        f"- Vocab SHA-256: `{vocab.config_sha256()}`",
        f"- Dev photos: `{len(dev_photos)}`",
        "",
        "| Canonical | Role | Prompt | Total Candidates | Delta vs Baseline | Median Conf |",
        "|---|---|---|---:|---:|---:|",
    ]
    for r in summary["prompt_summaries"]:
        med_conf = r["confidence_stats"]["median"]
        md_lines.append(
            f"| {r['canonical_label']} | {r['prompt_role']} | {r['prompt_text']} | "
            f"{r['total_candidates']} | {r['candidate_delta_vs_baseline']} | {med_conf} |"
        )
    (out_dir / "v3_prompt_comparison_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return out_dir


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage V3-B reproducible SAM 3 prompt-experiment runner (dev split only)."
    )
    parser.add_argument(
        "--build-manifest",
        action="store_true",
        help="Build/refresh dataset_split_manifest_v1.json from --photos-dir and exit.",
    )
    parser.add_argument(
        "--photos-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="Path to Mock_Crime_Scene_Photos directory containing Labelled/ and Unlabelled/.",
    )
    parser.add_argument(
        "--vocab",
        type=Path,
        default=None,
        help="Path to forensic vocabulary JSON (defaults to bundled forensic_vocab_v1.json).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Path to dataset_split_manifest_v1.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("sam3_v3_runs"),
        help="Root directory for timestamped experiment outputs (never overwrites baseline).",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="facebook/sam3",
        help="Hugging Face model identifier (default: facebook/sam3).",
    )
    parser.add_argument(
        "--priorities",
        nargs="+",
        default=["P0", "P1", "P2"],
        help="Priority tiers to evaluate (default: P0 P1 P2).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.build_manifest:
        manifest = build_split_manifest(dataset_dir=args.photos_dir, output_path=args.manifest)
        print(
            f"Manifest ready: {manifest['total_photos']} photos "
            f"(dev={manifest['dev_count']}, eval={manifest['eval_count']}, dups={manifest['duplicate_sha256s']})"
        )
        return 0

    out_dir = run_colab_experiment(
        dataset_dir=args.photos_dir,
        manifest_path=args.manifest,
        vocab_path=args.vocab,
        output_root=args.output_dir,
        model_id=args.model_id,
        priorities=tuple(args.priorities),
    )
    print(f"Colab V3 experiment outputs written to: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
