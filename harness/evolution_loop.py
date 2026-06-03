"""Self-evolving harness orchestration CLI.

自进化 Harness 编排入口。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from harness.run_manager import run_dataset_once


def load_harness_environment() -> bool:
    """Load local .env for CLI runs, matching the FastAPI startup behavior."""
    return load_dotenv(dotenv_path=Path.cwd() / ".env")


def main() -> None:
    """Command-line entrypoint."""
    load_harness_environment()
    parser = argparse.ArgumentParser(description="Deep Research self-evolving harness.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_once = subparsers.add_parser("run-once", help="Run one eval dataset pass.")
    run_once.add_argument("--dataset", required=True)
    run_once.add_argument("--config", default="")
    run_once.add_argument("--traces-dir", default="traces/runs")
    run_once.add_argument("--reports-dir", default="evals/reports")
    run_once.add_argument(
        "--live",
        action="store_true",
        help="Execute tasks without fixtures through the Deep Research graph.",
    )
    run_once.add_argument("--output", default="")
    args = parser.parse_args()

    if args.command == "run-once":
        summary = run_dataset_once(
            dataset_path=args.dataset,
            config_path=args.config or None,
            traces_dir=args.traces_dir,
            reports_dir=args.reports_dir,
            use_fixtures_only=not args.live,
        )
        payload = summary.model_dump()
        if args.output:
            Path(args.output).write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
