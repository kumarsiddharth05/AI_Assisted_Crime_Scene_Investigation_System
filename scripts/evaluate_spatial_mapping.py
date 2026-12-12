"""CLI harness for Module 3 Phase S9 independent synthetic spatial evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.spatial.evaluation import (  # noqa: E402
    DEFAULT_SPATIAL_ACCEPTANCE_FIXTURES_PATH,
    format_spatial_evaluation_markdown,
    run_acceptance_evaluation,
    run_boundary_evaluation,
    run_development_sweep,
    run_synthetic_math_evaluation,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python scripts/evaluate_spatial_mapping.py",
        description="Module 3 Phase S9 Independent Synthetic Spatial Evaluation Harness",
    )
    parser.add_argument(
        "--mode",
        choices=("synthetic", "sweep", "acceptance", "boundary"),
        default="acceptance",
        help="Evaluation mode (default: acceptance)",
    )
    parser.add_argument(
        "--fixtures",
        type=Path,
        default=DEFAULT_SPATIAL_ACCEPTANCE_FIXTURES_PATH,
        help="Path to acceptance fixtures JSON",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports"),
        help="Directory for timestamped JSON and Markdown reports (default: reports)",
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Print summary to stdout without writing report files",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1001,
        help="Random seed for --mode sweep (default: 1001)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.mode == "synthetic":
        payload = run_synthetic_math_evaluation()
    elif args.mode == "sweep":
        payload = run_development_sweep(seed=args.seed)
    elif args.mode == "boundary":
        payload = run_boundary_evaluation(seed=args.seed)
    else:
        report = run_acceptance_evaluation(fixture_path=args.fixtures)
        payload = report.to_dict()

    md_text = format_spatial_evaluation_markdown(payload)
    print(md_text)

    if not args.no_write:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        json_path = args.output_dir / f"spatial_{args.mode}_{ts}.json"
        md_path = args.output_dir / f"spatial_{args.mode}_{ts}.md"
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        md_path.write_text(md_text, encoding="utf-8")
        print(f"Saved JSON report: {json_path}")
        print(f"Saved Markdown report: {md_path}")

    return 0 if payload.get("passed", False) else 1


if __name__ == "__main__":
    raise SystemExit(main())
