"""Stage V5 CLI for deterministic SAM 3 ground-truth evaluation and template generation."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.yolo.sam3_eval import (
    build_gt_template_from_manifest,
    compare_configurations,
    format_evaluation_markdown,
    load_ground_truth,
    load_predictions,
)

DEFAULT_MANIFEST_PATH = REPO_ROOT / "src" / "yolo" / "vocab" / "dataset_split_manifest_v1.json"
DEFAULT_TEMPLATE_PATH = REPO_ROOT / "src" / "yolo" / "vocab" / "gt_template_eval_20_v1.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "reports" / "sam3_v5"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage V5 deterministic SAM 3 ground-truth evaluation & A/B/C comparator."
    )
    parser.add_argument(
        "--build-template",
        action="store_true",
        help="Generate the blank 20-photo eval GT template from dataset_split_manifest_v1.json and exit.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Path to dataset_split_manifest_v1.json (used with --build-template).",
    )
    parser.add_argument(
        "--template-out",
        type=Path,
        default=DEFAULT_TEMPLATE_PATH,
        help="Output path for blank 20-photo GT template.",
    )
    parser.add_argument(
        "--ground-truth",
        type=Path,
        default=None,
        help="Path to human-annotated ground-truth JSON file.",
    )
    parser.add_argument("--config-a", type=Path, default=None, help="Predictions JSON for Config A (baseline).")
    parser.add_argument("--config-b", type=Path, default=None, help="Optional predictions JSON for Config B.")
    parser.add_argument("--config-c", type=Path, default=None, help="Optional predictions JSON for Config C.")
    parser.add_argument("--iou-threshold", type=float, default=0.50, help="Matching IoU threshold (default: 0.50).")
    parser.add_argument("--min-support", type=int, default=3, help="Min class support for macro averages (default: 3).")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where timestamped JSON and Markdown reports are written.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.build_template:
        tpl = build_gt_template_from_manifest(args.manifest, args.template_out)
        print(f"Generated blank GT template ({tpl['photo_count']} eval photos): {args.template_out}")
        return 0

    if args.ground_truth is None or args.config_a is None:
        raise SystemExit("--ground-truth and --config-a are required unless --build-template is set.")

    ground_truths = load_ground_truth(args.ground_truth)
    configs: dict[str, Any] = {}
    meta: dict[str, dict[str, Any]] = {}

    for label, path in (
        ("baseline", args.config_a),
        ("optimized_vocabulary", args.config_b),
        ("final_postprocessed", args.config_c),
    ):
        if path is not None:
            preds, cfg_meta = load_predictions(path)
            configs[label] = preds
            meta[label] = cfg_meta

    comparison = compare_configurations(
        ground_truths,
        configs,
        iou_threshold=args.iou_threshold,
        min_class_support=args.min_support,
        metadata=meta,
    )
    md_report = format_evaluation_markdown(comparison)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    json_out = args.output_dir / f"sam3_v5_eval_{ts}.json"
    md_out = args.output_dir / f"sam3_v5_eval_{ts}.md"
    json_out.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    md_out.write_text(md_report, encoding="utf-8")

    print(f"Wrote JSON report: {json_out}")
    print(f"Wrote Markdown report: {md_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
