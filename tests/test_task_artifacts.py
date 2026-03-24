"""Tests for task artifact archiving."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from core.task_artifacts import (
    allocate_task_run_directory,
    archive_task_run,
    extract_task_log_slice,
)


def test_allocate_task_run_directory_increments_daily_sequence(tmp_path: Path) -> None:
    run_a, date_key, seq_a = allocate_task_run_directory(
        tmp_path,
        now=datetime(2026, 3, 18, 10, 0, 0),
    )
    run_b, _, seq_b = allocate_task_run_directory(
        tmp_path,
        now=datetime(2026, 3, 18, 11, 0, 0),
    )

    assert date_key == "20260318"
    assert seq_a == 1
    assert seq_b == 2
    assert run_a.name == "001"
    assert run_b.name == "002"


def test_extract_task_log_slice_filters_by_task_id(tmp_path: Path) -> None:
    log_path = tmp_path / "service.log"
    log_path.write_text(
        "\n".join(
            [
                "2026-03-18 10:00:00,000 - INFO - Task [task-a] STARTED. Topic: A",
                "2026-03-18 10:00:01,000 - INFO - Task [task-b] STARTED. Topic: B",
                "2026-03-18 10:00:02,000 - INFO - Task [task-a] COMPLETED successfully.",
            ]
        ),
        encoding="utf-8",
    )

    slice_text = extract_task_log_slice(task_id="task-a", source_path=log_path)

    assert "task-a" in slice_text
    assert "task-b" not in slice_text


def test_archive_task_run_writes_bundle_and_benchmark(tmp_path: Path) -> None:
    log_dir = tmp_path / "logs"
    runs_dir = tmp_path / "task_runs"
    log_dir.mkdir()

    task_id = "task-123"
    service_log = log_dir / "deep_research_service.log"
    service_log.write_text(
        "\n".join(
            [
                f"2026-03-18 10:00:00,000 - INFO - Task [{task_id}] STARTED. Topic: 固态电池",
                "2026-03-18 10:00:05,000 - INFO - 最终报告来源注册表: cleaned=2 citation_candidates=2 fact_sources=3",
                "2026-03-18 10:00:06,000 - INFO - 最终报告证据覆盖率: ratio=0.40 covered=2 total=5 mode=standard_report body_reference_count=2 min_body_reference_count=1",
                f"2026-03-18 10:00:07,000 - INFO - Task [{task_id}] COMPLETED successfully.",
            ]
        ),
        encoding="utf-8",
    )
    debug_log = log_dir / "deep_research_debug.log"
    debug_log.write_text(
        "\n".join(
            [
                f'2026-03-18 10:00:01,000 - INFO - TRACE_RESEARCHER {{"task_id":"{task_id}","researcher_id":"1","phase":"tool_finish","role":"general"}}',
                '2026-03-18 10:00:01,500 - INFO - TRACE_RESEARCHER {"task_id":"task-x","researcher_id":"9","phase":"tool_finish","role":"general"}',
            ]
        ),
        encoding="utf-8",
    )

    report_text = """
# 固态电池报告

## 1. 执行摘要

正文[1][2]。2028 年量产窗口和 400 Wh/kg 目标。

## 参考资料
[1] Example - https://example.com/a
[2] Example - https://example.com/b
""".strip()

    with patch("core.task_artifacts.run_regression_tests") as mock_run_tests:
        mock_run_tests.return_value = {"returncode": 0, "command": ["pytest"]}
        bundle = archive_task_run(
            task_id=task_id,
            topic="固态电池",
            status="completed",
            started_at=datetime(2026, 3, 18, 10, 0, 0),
            completed_at=datetime(2026, 3, 18, 10, 5, 0),
            report_content=report_text,
            log_dir=log_dir,
            runs_dir=runs_dir,
            run_benchmark=True,
            run_tests=True,
        )

    metadata = json.loads(Path(bundle.metadata_path).read_text(encoding="utf-8"))
    benchmark_payload = json.loads(
        Path(bundle.benchmark_json_path).read_text(encoding="utf-8")
    )

    assert Path(bundle.run_directory).exists()
    assert Path(bundle.merged_log_path).read_text(encoding="utf-8").count(task_id) >= 2
    assert "task-x" not in Path(bundle.debug_log_path).read_text(encoding="utf-8")
    assert metadata["task_id"] == task_id
    assert metadata["benchmark"]["result"]["total_score"] >= 0
    assert benchmark_payload["task_id"] == task_id
    assert metadata["tests"]["result"]["returncode"] == 0
    assert Path(bundle.registry_path).read_text(encoding="utf-8").strip()
