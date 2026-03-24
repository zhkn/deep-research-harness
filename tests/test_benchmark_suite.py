"""Tests for benchmark suite manifest runner."""

import json
from pathlib import Path

from benchmark_suite import (
    BenchmarkTaskSpec,
    BenchmarkTaskRun,
    BenchmarkSuiteResult,
    build_topic_group_summary,
    compare_suite_results,
    load_manifest,
    render_comparison_markdown,
    render_suite_markdown,
    run_suite,
    run_task,
)


def test_load_manifest_reads_tasks() -> None:
    suite_name, version, tasks = load_manifest("benchmark_manifest.json")

    assert suite_name == "deep_research_regression_suite"
    assert version == "2026-03-17"
    assert len(tasks) >= 6
    assert tasks[0].task_id == "0316-1"
    assert tasks[0].topic_group == "solid_state_battery_20260316"
    assert any(task.expected_hard_fail is False for task in tasks)


def test_run_suite_returns_summary_for_manifest() -> None:
    result = run_suite("benchmark_manifest.json")

    assert result.task_count >= 3
    assert result.hard_fail_count >= 1
    assert result.average_total_score >= 0
    assert len(result.tasks) == result.task_count


def test_manifest_json_is_valid() -> None:
    payload = json.loads(Path("benchmark_manifest.json").read_text(encoding="utf-8"))

    assert "tasks" in payload
    assert isinstance(payload["tasks"], list)


def test_render_suite_markdown_includes_tables() -> None:
    result = run_suite("benchmark_manifest.json")

    markdown = render_suite_markdown(result)

    assert "# deep_research_regression_suite 回归结果" in markdown
    assert "| topic_group | task_ids | avg_score |" in markdown
    assert "| task_id | class | total |" in markdown
    assert "mode_ok" in markdown


def test_compare_suite_results_detects_zero_delta_against_baseline() -> None:
    current = run_suite("benchmark_manifest.json")
    baseline = BenchmarkSuiteResult(**json.loads(Path("benchmark_baseline_20260317.json").read_text(encoding="utf-8")))

    comparison = compare_suite_results(baseline, current)
    markdown = render_comparison_markdown(comparison)

    assert comparison.average_total_score_delta == 0.0
    assert comparison.hard_fail_count_delta == 0
    assert "| task_id | baseline_score | current_score | delta |" in markdown


def test_run_task_detects_expected_reasons() -> None:
    spec = BenchmarkTaskSpec(
        task_id="0317-3",
        task_class="D",
        topic_group="solid_state_battery_20260317",
        topic="demo",
        log_path="logs/0317/3.log",
        report_path="research_outputs/调研一下固态电池。我需要知道这东西什么时候能成，谁最厉害，以及这里面有没有什么坑_20260317_140707.txt",
        expected_hard_fail=True,
        expected_reasons=["conduct_research_schema_mismatch", "research_topic_drift"],
    )

    run = run_task(spec)

    assert run.hard_fail is True
    assert run.expectation_met is True
    assert run.mode_expectation_met is True


def test_run_task_marks_expectation_unmet_when_expected_reason_is_missing() -> None:
    spec = BenchmarkTaskSpec(
        task_id="0316-1",
        task_class="B",
        topic_group="solid_state_battery_20260316",
        topic="demo",
        log_path="logs/0316-1.log",
        report_path="research_outputs/0316-1.txt",
        expected_hard_fail=True,
        expected_reasons=["research_topic_drift"],
    )

    run = run_task(spec)

    assert run.hard_fail is False
    assert run.expectation_met is False
    assert "research_topic_drift" in run.missing_expected_reasons


def test_run_task_checks_expected_delivery_mode_when_provided() -> None:
    spec = BenchmarkTaskSpec(
        task_id="0317-3",
        task_class="D",
        topic_group="solid_state_battery_20260317",
        topic="demo",
        log_path="logs/0317/3.log",
        report_path="research_outputs/调研一下固态电池。我需要知道这东西什么时候能成，谁最厉害，以及这里面有没有什么坑_20260317_140707.txt",
        expected_hard_fail=True,
        expected_reasons=["conduct_research_schema_mismatch", "research_topic_drift"],
        expected_delivery_mode="bounded_report",
    )

    run = run_task(spec)

    assert run.mode_expectation_met is True


def test_build_topic_group_summary_sorts_and_computes_delta() -> None:
    runs = [
        BenchmarkTaskRun(
            task_id="b-2",
            topic="demo",
            task_class="B",
            topic_group="group-a",
            total_score=80,
            hard_fail=False,
            hard_fail_reasons=[],
            expected_hard_fail=False,
            expected_delivery_mode="standard_report",
            expected_completion_without_error=None,
            expectation_met=True,
            missing_expected_reasons=[],
            mode_expectation_met=True,
            completion_expectation_met=True,
            result={},
        ),
        BenchmarkTaskRun(
            task_id="b-1",
            topic="demo",
            task_class="B",
            topic_group="group-a",
            total_score=60,
            hard_fail=True,
            hard_fail_reasons=["x"],
            expected_hard_fail=True,
            expected_delivery_mode="bounded_report",
            expected_completion_without_error=None,
            expectation_met=True,
            missing_expected_reasons=[],
            mode_expectation_met=True,
            completion_expectation_met=True,
            result={},
        ),
    ]

    summary = build_topic_group_summary(runs)

    assert summary == [
        {
            "topic_group": "group-a",
            "task_ids": ["b-1", "b-2"],
            "average_total_score": 70.0,
            "hard_fail_count": 1,
            "latest_total_score": 80,
            "score_delta_first_to_last": 20,
        }
    ]


def test_compare_suite_results_handles_added_task_and_hard_fail_change() -> None:
    baseline = BenchmarkSuiteResult(
        suite_name="demo",
        version="v1",
        task_count=1,
        passed_expectations=1,
        hard_fail_count=1,
        average_total_score=40.0,
        topic_groups=[],
        tasks=[
            {
                "task_id": "t-1",
                "total_score": 40,
                "hard_fail": True,
                "hard_fail_reasons": ["x"],
            }
        ],
    )
    current = BenchmarkSuiteResult(
        suite_name="demo",
        version="v2",
        task_count=2,
        passed_expectations=2,
        hard_fail_count=0,
        average_total_score=75.0,
        topic_groups=[],
        tasks=[
            {
                "task_id": "t-1",
                "total_score": 70,
                "hard_fail": False,
                "hard_fail_reasons": [],
            },
            {
                "task_id": "t-2",
                "total_score": 80,
                "hard_fail": False,
                "hard_fail_reasons": [],
            },
        ],
    )

    comparison = compare_suite_results(baseline, current)

    assert comparison.average_total_score_delta == 35.0
    assert comparison.hard_fail_count_delta == -1
    assert comparison.task_delta_count == 2
    assert comparison.task_deltas[0]["hard_fail_changed"] is True
    assert comparison.task_deltas[1]["baseline_total_score"] == 0


def test_run_suite_with_temporary_manifest(tmp_path) -> None:
    log_path = tmp_path / "sample.log"
    report_path = tmp_path / "sample.txt"
    manifest_path = tmp_path / "manifest.json"

    log_path.write_text(
        """
2026-03-17 10:00:00,000 - INFO - 研究简报生成完毕 (前100字): 我需要一份固态电池报告。...
2026-03-17 10:05:00,000 - INFO - 最终报告来源注册表: cleaned=4 citation_candidates=4 fact_sources=4
2026-03-17 10:05:10,000 - INFO - 最终报告证据覆盖率: ratio=0.45 covered=4 total=9 mode=parallel body_reference_count=4 min_body_reference_count=4
""".strip(),
        encoding="utf-8",
    )
    report_path.write_text(
        """
# 固态电池报告

## 1. 执行摘要

正文[1][2][3][4]。

## 2. 技术成熟度

正文。

## 3. 竞争格局

正文。

## 4. 供应链风险

正文。

## 5. 结论

正文。

## 参考资料
[1] A - https://example.com/1
[2] B - https://example.com/2
[3] C - https://example.com/3
[4] D - https://example.com/4
""".strip(),
        encoding="utf-8",
    )
    manifest_path.write_text(
        json.dumps(
            {
                "suite_name": "tmp-suite",
                "version": "v-test",
                "tasks": [
                    {
                        "task_id": "tmp-1",
                        "task_class": "B",
                        "topic_group": "tmp-group",
                        "topic": "tmp topic",
                        "log_path": str(log_path),
                        "report_path": str(report_path),
                        "expected_hard_fail": False,
                        "expected_reasons": [],
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    result = run_suite(str(manifest_path))

    assert result.suite_name == "tmp-suite"
    assert result.version == "v-test"
    assert result.task_count == 1
    assert result.passed_expectations == 1
    assert result.hard_fail_count == 0
    assert result.topic_groups[0]["topic_group"] == "tmp-group"
