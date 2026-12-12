"""Checkpointed CLI runner for Case Context extraction evaluation (Phase C8)."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.case_context.evaluation import (
    build_reference_stub_backend,
    evaluate_extraction_suite,
    format_evaluation_markdown,
    load_evaluation_fixtures,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python scripts/evaluate_context_extraction.py",
        description="Evaluate Case Context extraction against context_eval_v1.json.",
    )
    parser.add_argument(
        "--mode",
        choices=("stub", "groq"),
        default="stub",
        help="Evaluation backend mode (default: stub — 100%% offline).",
    )
    parser.add_argument(
        "--fixtures",
        type=Path,
        default=None,
        help="Optional path to evaluation fixtures JSON (defaults to context_eval_v1.json).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports"),
        help="Directory for timestamped JSON/Markdown reports (default: reports).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional JSON checkpoint file path for resumable evaluation.",
    )
    parser.add_argument(
        "--max-fixtures",
        type=int,
        default=None,
        help="Optional limit on number of fixtures to evaluate.",
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Skip writing report files to --output-dir.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    bundle = load_evaluation_fixtures(args.fixtures)
    if args.mode == "stub":
        backend = build_reference_stub_backend(bundle)
    else:
        from dotenv import load_dotenv

        from src.case_context.extractor import GroqExtractionClient

        load_dotenv()
        backend = GroqExtractionClient()

    report = evaluate_extraction_suite(
        backend,
        fixture_path=args.fixtures,
        checkpoint_path=args.checkpoint,
        max_fixtures=args.max_fixtures,
    )
    md_text = format_evaluation_markdown(report)
    print(md_text)

    if not args.no_write:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        json_path = args.output_dir / f"context_eval_{args.mode}_{ts}.json"
        md_path = args.output_dir / f"context_eval_{args.mode}_{ts}.md"
        json_path.write_text(
            json.dumps(report.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        md_path.write_text(md_text, encoding="utf-8")
        print(f"Wrote reports: {json_path} and {md_path}")

    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
