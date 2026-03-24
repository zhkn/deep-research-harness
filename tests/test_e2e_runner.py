"""Tests for scripts/e2e_runner.py."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.e2e_runner import (
    find_registry_entry_by_task_id,
    read_registry_entries,
    render_summary,
    wait_for_registry_entry,
)


def test_read_registry_entries_and_find_by_task_id(tmp_path: Path) -> None:
    registry = tmp_path / "registry.jsonl"
    registry.write_text(
        "\n".join(
            [
                json.dumps({"task_id": "task-a", "metadata_path": "/tmp/a.json"}, ensure_ascii=False),
                json.dumps({"task_id": "task-b", "metadata_path": "/tmp/b.json"}, ensure_ascii=False),
            ]
        ),
        encoding="utf-8",
    )

    entries = read_registry_entries(registry)

    assert len(entries) == 2
    assert find_registry_entry_by_task_id(registry, "task-b") == entries[1]


def test_wait_for_registry_entry_returns_existing_entry_immediately(tmp_path: Path) -> None:
    registry = tmp_path / "registry.jsonl"
    registry.write_text(
        json.dumps({"task_id": "task-1", "metadata_path": "/tmp/1.json"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    entry = wait_for_registry_entry(
        registry_path=registry,
        task_id="task-1",
        timeout_seconds=1,
        poll_interval_seconds=0.01,
    )

    assert entry["task_id"] == "task-1"


def test_render_summary_includes_benchmark_and_tests() -> None:
    metadata = {
        "status": "completed",
        "report_path": "/tmp/task_runs/20260318/001/report.txt",
        "merged_log_path": "/tmp/task_runs/20260318/001/task.log",
        "benchmark": {
            "result": {
                "total_score": 88,
                "hard_fail": False,
                "hard_fail_reasons": [],
            }
        },
        "tests": {
            "result": {
                "returncode": 0,
                "command": ["python3", "scripts/quality_runner.py", "tests"],
            }
        },
    }

    summary = render_summary("task-9", metadata)

    assert "task_id: task-9" in summary
    assert "benchmark: total=88 hard_fail=False reasons=-" in summary
    assert "tests: returncode=0" in summary
