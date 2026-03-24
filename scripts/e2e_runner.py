#!/usr/bin/env python3
"""Minimal end-to-end runner for Deep Research tasks."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 5000
DEFAULT_WEBHOOK_URL = "https://example.com/"
DEFAULT_REGISTRY_PATH = ROOT / "task_runs" / "registry.jsonl"


def read_registry_entries(registry_path: Path) -> list[dict[str, Any]]:
    if not registry_path.exists():
        return []
    entries: list[dict[str, Any]] = []
    for raw_line in registry_path.read_text(encoding="utf-8").splitlines():
        line = str(raw_line or "").strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            entries.append(payload)
    return entries


def find_registry_entry_by_task_id(
    registry_path: Path,
    task_id: str,
) -> Optional[dict[str, Any]]:
    for entry in reversed(read_registry_entries(registry_path)):
        if str(entry.get("task_id") or "").strip() == task_id:
            return entry
    return None


def wait_for_registry_entry(
    registry_path: Path,
    task_id: str,
    timeout_seconds: int,
    poll_interval_seconds: float,
) -> dict[str, Any]:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        entry = find_registry_entry_by_task_id(registry_path, task_id)
        if entry is not None:
            return entry
        time.sleep(poll_interval_seconds)
    raise TimeoutError(
        f"Timed out waiting for task archive entry: task_id={task_id} registry={registry_path}"
    )


def launch_service(host: str, port: int) -> subprocess.Popen[str]:
    env = os.environ.copy()
    env["HOST"] = host
    env["PORT"] = str(port)
    command = [sys.executable, "main_fastapi.py"]
    return subprocess.Popen(
        command,
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )


def wait_for_service_ready(url: str, timeout_seconds: int) -> None:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        try:
            completed = subprocess.run(
                ["curl", "-sS", f"{url}/health"],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
        except OSError:
            completed = None
        if completed and completed.returncode == 0 and "\"healthy\"" in (completed.stdout or ""):
            return
        time.sleep(1.0)
    raise TimeoutError(f"Service did not become ready within {timeout_seconds}s: {url}")


def submit_task(
    *,
    url: str,
    topic: str,
    webhook_url: str,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "topic": topic,
        "webhook_url": webhook_url,
    }

    completed = subprocess.run(
        [
            "curl",
            "-sS",
            "-X",
            "POST",
            f"{url}/api/v1/research",
            "-H",
            "accept: application/json",
            "-H",
            "Content-Type: application/json",
            "-d",
            json.dumps(payload, ensure_ascii=False),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"Task submission failed: {completed.stderr.strip()}")
    try:
        response = json.loads(completed.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Task submission returned invalid JSON: {completed.stdout}") from exc
    if not isinstance(response, dict) or not response.get("task_id"):
        raise RuntimeError(f"Task submission missing task_id: {response}")
    return response


def load_task_metadata(entry: dict[str, Any]) -> dict[str, Any]:
    metadata_path = Path(str(entry.get("metadata_path") or ""))
    if not metadata_path.exists():
        raise FileNotFoundError(f"Task metadata not found: {metadata_path}")
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def render_summary(task_id: str, metadata: dict[str, Any]) -> str:
    benchmark = metadata.get("benchmark") or {}
    benchmark_result = benchmark.get("result") or {}
    tests = metadata.get("tests") or {}
    tests_result = tests.get("result") or {}
    lines = [
        f"task_id: {task_id}",
        f"status: {metadata.get('status', '')}",
        f"run_directory: {Path(str(metadata.get('report_path', ''))).parent}",
        f"report_path: {metadata.get('report_path', '')}",
        f"merged_log_path: {metadata.get('merged_log_path', '')}",
    ]
    if benchmark_result:
        lines.append(
            "benchmark: "
            f"total={benchmark_result.get('total_score', 0)} "
            f"hard_fail={benchmark_result.get('hard_fail', False)} "
            f"reasons={','.join(benchmark_result.get('hard_fail_reasons', [])) or '-'}"
        )
    else:
        lines.append(
            "benchmark: skipped"
            if benchmark.get("skipped")
            else "benchmark: unavailable"
        )
    if tests_result:
        lines.append(
            f"tests: returncode={tests_result.get('returncode', -1)} "
            f"command={' '.join(shlex.quote(part) for part in tests_result.get('command', []))}"
        )
    else:
        lines.append("tests: skipped" if tests.get("skipped") else "tests: unavailable")
    return "\n".join(lines)


def terminate_process(process: Optional[subprocess.Popen[str]]) -> None:
    if process is None or process.poll() is not None:
        return
    process.send_signal(signal.SIGINT)
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Launch an end-to-end Deep Research task and wait for archived outputs.",
    )
    parser.add_argument("--topic", required=True, help="Research topic")
    parser.add_argument("--webhook-url", default=DEFAULT_WEBHOOK_URL, help="Webhook URL")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Service host")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Service port")
    parser.add_argument(
        "--registry-path",
        default=str(DEFAULT_REGISTRY_PATH),
        help="Task archive registry path",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=int,
        default=1800,
        help="Maximum wait time for task archive completion",
    )
    parser.add_argument(
        "--ready-timeout-seconds",
        type=int,
        default=30,
        help="Maximum wait time for service readiness when auto-starting",
    )
    parser.add_argument(
        "--poll-interval-seconds",
        type=float,
        default=2.0,
        help="Registry polling interval",
    )
    parser.add_argument(
        "--start-service",
        action="store_true",
        help="Start main_fastapi.py automatically before submitting the task",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Optional path to write summary JSON",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    base_url = f"http://{args.host}:{args.port}"
    registry_path = Path(args.registry_path)
    service_process: Optional[subprocess.Popen[str]] = None

    try:
        if args.start_service:
            service_process = launch_service(args.host, args.port)
            wait_for_service_ready(base_url, args.ready_timeout_seconds)

        response = submit_task(
            url=base_url,
            topic=args.topic,
            webhook_url=args.webhook_url,
        )
        task_id = str(response["task_id"])
        entry = wait_for_registry_entry(
            registry_path=registry_path,
            task_id=task_id,
            timeout_seconds=args.timeout_seconds,
            poll_interval_seconds=args.poll_interval_seconds,
        )
        metadata = load_task_metadata(entry)
        payload = {
            "task_id": task_id,
            "submission": response,
            "registry_entry": entry,
            "metadata": metadata,
            "summary": render_summary(task_id, metadata),
        }
        if args.output:
            Path(args.output).write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        print(payload["summary"])
        return 0
    finally:
        terminate_process(service_process)


if __name__ == "__main__":
    sys.exit(main())
