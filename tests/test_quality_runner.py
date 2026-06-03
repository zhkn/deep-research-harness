"""Tests for scripts/quality_runner.py."""

from __future__ import annotations

import sys

from scripts import quality_runner


def test_run_e2e_builds_expected_command(monkeypatch) -> None:
    captured: dict[str, list[str]] = {}

    def fake_run_command(command: list[str]) -> int:
        captured["command"] = command
        return 0

    monkeypatch.setattr(quality_runner, "run_command", fake_run_command)

    exit_code = quality_runner.run_e2e(
        topic="固态电池",
        webhook_url="https://example.com/",
        host="127.0.0.1",
        port=5000,
        registry_path="task_runs/registry.jsonl",
        timeout_seconds=600,
        ready_timeout_seconds=20,
        poll_interval_seconds=1.5,
        start_service=True,
        output="/tmp/e2e.json",
    )

    assert exit_code == 0
    assert captured["command"] == [
        sys.executable,
        "scripts/e2e_runner.py",
        "--topic",
        "固态电池",
        "--webhook-url",
        "https://example.com/",
        "--host",
        "127.0.0.1",
        "--port",
        "5000",
        "--registry-path",
        "task_runs/registry.jsonl",
        "--timeout-seconds",
        "600",
        "--ready-timeout-seconds",
        "20",
        "--poll-interval-seconds",
        "1.5",
        "--start-service",
        "--output",
        "/tmp/e2e.json",
    ]
