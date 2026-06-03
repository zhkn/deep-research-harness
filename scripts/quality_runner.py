#!/usr/bin/env python3
"""Unified local entrypoint for benchmark and regression checks."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TEST_TARGETS = [
    "tests/test_utils_helpers.py",
    "tests/test_researcher_loop_guards.py",
    "tests/test_benchmark_evaluator.py",
    "tests/test_benchmark_suite.py",
    "tests/test_task_artifacts.py",
]


def run_command(command: list[str]) -> int:
    print(f"$ {' '.join(shlex.quote(part) for part in command)}")
    completed = subprocess.run(command, cwd=str(ROOT))
    return int(completed.returncode)


def run_tests(pytest_args: list[str]) -> int:
    targets = pytest_args or DEFAULT_TEST_TARGETS
    return run_command([sys.executable, "-m", "pytest", "-q", *targets])


def run_suite(manifest: str, output_format: str, baseline: str, output: str) -> int:
    command = [
        sys.executable,
        "benchmark_suite.py",
        "--manifest",
        manifest,
        "--format",
        output_format,
    ]
    if baseline:
        command.extend(["--baseline", baseline])
    if output:
        command.extend(["--output", output])
    return run_command(command)


def run_single(
    log_path: str,
    report_path: str,
    task_id: str,
    task_class: str,
    topic: str,
    trace_task_id: str,
    output_format: str,
    output: str,
) -> int:
    command = [
        sys.executable,
        "benchmark_evaluator.py",
        "--log",
        log_path,
        "--report",
        report_path,
        "--format",
        output_format,
    ]
    if task_id:
        command.extend(["--task-id", task_id])
    if task_class:
        command.extend(["--task-class", task_class])
    if topic:
        command.extend(["--topic", topic])
    if trace_task_id:
        command.extend(["--trace-task-id", trace_task_id])
    if output:
        command.extend(["--output", output])
    return run_command(command)


def run_e2e(
    topic: str,
    webhook_url: str,
    host: str,
    port: int,
    registry_path: str,
    timeout_seconds: int,
    ready_timeout_seconds: int,
    poll_interval_seconds: float,
    start_service: bool,
    output: str,
) -> int:
    command = [
        sys.executable,
        "scripts/e2e_runner.py",
        "--topic",
        topic,
        "--webhook-url",
        webhook_url,
        "--host",
        host,
        "--port",
        str(port),
        "--registry-path",
        registry_path,
        "--timeout-seconds",
        str(timeout_seconds),
        "--ready-timeout-seconds",
        str(ready_timeout_seconds),
        "--poll-interval-seconds",
        str(poll_interval_seconds),
    ]
    if start_service:
        command.append("--start-service")
    if output:
        command.extend(["--output", output])
    return run_command(command)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified local runner for regression tests and benchmark suite."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    tests_parser = subparsers.add_parser("tests", help="Run regression tests")
    tests_parser.add_argument(
        "pytest_args",
        nargs="*",
        help="Optional pytest file/path selectors. Defaults to benchmark-related tests.",
    )

    suite_parser = subparsers.add_parser("suite", help="Run benchmark suite manifest")
    suite_parser.add_argument(
        "--manifest",
        default="benchmark_manifest.json",
        help="Path to benchmark manifest JSON",
    )
    suite_parser.add_argument(
        "--format",
        default="summary",
        choices=["json", "summary", "markdown", "compare-markdown"],
        help="Benchmark suite output format",
    )
    suite_parser.add_argument(
        "--baseline",
        default="",
        help="Optional baseline JSON path for compare-markdown",
    )
    suite_parser.add_argument(
        "--output",
        default="",
        help="Optional output file path",
    )

    single_parser = subparsers.add_parser("single", help="Evaluate one log/report pair")
    single_parser.add_argument("--log", required=True, help="Path to log file")
    single_parser.add_argument("--report", required=True, help="Path to report file")
    single_parser.add_argument("--task-id", default="", help="Benchmark task id")
    single_parser.add_argument("--task-class", default="", help="Benchmark task class")
    single_parser.add_argument("--topic", default="", help="Optional topic override")
    single_parser.add_argument(
        "--trace-task-id",
        default="",
        help="Optional runtime task id for filtering shared logs",
    )
    single_parser.add_argument(
        "--format",
        default="summary",
        choices=["json", "summary"],
        help="Single benchmark output format",
    )
    single_parser.add_argument("--output", default="", help="Optional output file path")

    e2e_parser = subparsers.add_parser(
        "e2e",
        help="Submit one end-to-end task and wait for archived outputs",
    )
    e2e_parser.add_argument("--topic", required=True, help="Research topic")
    e2e_parser.add_argument(
        "--webhook-url",
        default="https://example.com/",
        help="Webhook URL",
    )
    e2e_parser.add_argument("--host", default="127.0.0.1", help="Service host")
    e2e_parser.add_argument("--port", type=int, default=5000, help="Service port")
    e2e_parser.add_argument(
        "--registry-path",
        default="task_runs/registry.jsonl",
        help="Task archive registry path",
    )
    e2e_parser.add_argument(
        "--timeout-seconds",
        type=int,
        default=1800,
        help="Maximum wait time for task archive completion",
    )
    e2e_parser.add_argument(
        "--ready-timeout-seconds",
        type=int,
        default=30,
        help="Maximum wait time for service readiness when auto-starting",
    )
    e2e_parser.add_argument(
        "--poll-interval-seconds",
        type=float,
        default=2.0,
        help="Registry polling interval",
    )
    e2e_parser.add_argument(
        "--start-service",
        action="store_true",
        help="Start main_fastapi.py automatically before submitting the task",
    )
    e2e_parser.add_argument("--output", default="", help="Optional output JSON path")

    all_parser = subparsers.add_parser(
        "all",
        help="Run default regression tests then benchmark suite",
    )
    all_parser.add_argument(
        "--manifest",
        default="benchmark_manifest.json",
        help="Path to benchmark manifest JSON",
    )
    all_parser.add_argument(
        "--baseline",
        default="benchmark_baseline_20260317.json",
        help="Optional baseline JSON path",
    )
    all_parser.add_argument(
        "--suite-format",
        default="compare-markdown",
        choices=["json", "summary", "markdown", "compare-markdown"],
        help="Benchmark suite output format",
    )
    all_parser.add_argument(
        "--suite-output",
        default="",
        help="Optional benchmark suite output file path",
    )
    all_parser.add_argument(
        "pytest_args",
        nargs="*",
        help="Optional pytest selectors. Defaults to benchmark-related tests.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "tests":
        return run_tests(args.pytest_args)

    if args.command == "suite":
        return run_suite(args.manifest, args.format, args.baseline, args.output)

    if args.command == "single":
        return run_single(
            log_path=args.log,
            report_path=args.report,
            task_id=args.task_id,
            task_class=args.task_class,
            topic=args.topic,
            trace_task_id=args.trace_task_id,
            output_format=args.format,
            output=args.output,
        )

    if args.command == "e2e":
        return run_e2e(
            topic=args.topic,
            webhook_url=args.webhook_url,
            host=args.host,
            port=args.port,
            registry_path=args.registry_path,
            timeout_seconds=args.timeout_seconds,
            ready_timeout_seconds=args.ready_timeout_seconds,
            poll_interval_seconds=args.poll_interval_seconds,
            start_service=args.start_service,
            output=args.output,
        )

    if args.command == "all":
        test_code = run_tests(args.pytest_args)
        if test_code != 0:
            return test_code
        return run_suite(
            manifest=args.manifest,
            output_format=args.suite_format,
            baseline=args.baseline,
            output=args.suite_output,
        )

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
