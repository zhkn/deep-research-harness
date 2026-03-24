"""Batch benchmark runner for Deep Research evaluation manifests."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from benchmark_evaluator import BenchmarkResult, evaluate_files


ROOT = Path(__file__).resolve().parent


@dataclass
class BenchmarkTaskSpec:
    task_id: str
    task_class: str
    topic_group: str
    topic: str
    log_path: str
    report_path: str
    expected_hard_fail: bool = False
    expected_reasons: list[str] | None = None
    expected_delivery_mode: str = ""
    expected_completion_without_error: bool | None = None


@dataclass
class BenchmarkTaskRun:
    task_id: str
    topic: str
    task_class: str
    topic_group: str
    total_score: int
    hard_fail: bool
    hard_fail_reasons: list[str]
    expected_hard_fail: bool
    expected_delivery_mode: str
    expected_completion_without_error: bool | None
    expectation_met: bool
    missing_expected_reasons: list[str]
    mode_expectation_met: bool
    completion_expectation_met: bool
    result: dict[str, Any]


@dataclass
class BenchmarkSuiteResult:
    suite_name: str
    version: str
    task_count: int
    passed_expectations: int
    hard_fail_count: int
    average_total_score: float
    topic_groups: list[dict[str, Any]]
    tasks: list[dict[str, Any]]


@dataclass
class BenchmarkComparison:
    baseline_version: str
    current_version: str
    task_delta_count: int
    average_total_score_delta: float
    hard_fail_count_delta: int
    task_deltas: list[dict[str, Any]]


def load_manifest(manifest_path: str) -> tuple[str, str, list[BenchmarkTaskSpec]]:
    payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    suite_name = str(payload.get("suite_name") or "benchmark_suite")
    version = str(payload.get("version") or "")
    tasks = [
        BenchmarkTaskSpec(
            task_id=str(item["task_id"]),
            task_class=str(item.get("task_class") or ""),
            topic_group=str(item.get("topic_group") or ""),
            topic=str(item.get("topic") or ""),
            log_path=str(item["log_path"]),
            report_path=str(item["report_path"]),
            expected_hard_fail=bool(item.get("expected_hard_fail", False)),
            expected_reasons=list(item.get("expected_reasons") or []),
            expected_delivery_mode=str(item.get("expected_delivery_mode") or ""),
            expected_completion_without_error=item.get("expected_completion_without_error"),
        )
        for item in payload.get("tasks", [])
    ]
    return suite_name, version, tasks


def _resolve_artifact_path(raw_path: str) -> str:
    """Resolve legacy benchmark fixture paths against the current workspace layout."""
    candidate = Path(raw_path)
    if candidate.exists():
        return str(candidate)

    rooted_candidate = ROOT / raw_path
    if rooted_candidate.exists():
        return str(rooted_candidate)

    if not candidate.parts:
        return str(rooted_candidate)

    top_level = candidate.parts[0]
    if top_level not in {"logs", "research_outputs"}:
        return str(rooted_candidate)

    search_root = ROOT / top_level
    if not search_root.exists():
        return str(rooted_candidate)

    matches = sorted(path for path in search_root.rglob(candidate.name) if path.is_file())
    if matches:
        return str(matches[0])

    return str(rooted_candidate)


def run_task(spec: BenchmarkTaskSpec) -> BenchmarkTaskRun:
    result: BenchmarkResult = evaluate_files(
        log_path=_resolve_artifact_path(spec.log_path),
        report_path=_resolve_artifact_path(spec.report_path),
        task_id=spec.task_id,
        task_class=spec.task_class,
        topic=spec.topic,
    )
    expected_reasons = spec.expected_reasons or []
    missing_expected_reasons = [
        reason for reason in expected_reasons if reason not in result.hard_fail_reasons
    ]
    actual_delivery_mode = str(
        result.key_metrics.get("delivery_mode")
        or result.log_metrics.get("delivery_mode_selected")
        or result.report_metrics.get("delivery_mode_detected")
        or ""
    ).strip()
    actual_completion_without_error = bool(
        result.key_metrics.get("completion_without_error", False)
    )
    mode_expectation_met = (
        not spec.expected_delivery_mode
        or actual_delivery_mode == spec.expected_delivery_mode
    )
    completion_expectation_met = (
        spec.expected_completion_without_error is None
        or actual_completion_without_error == bool(spec.expected_completion_without_error)
    )
    expectation_met = (
        result.hard_fail == spec.expected_hard_fail
        and not missing_expected_reasons
        and mode_expectation_met
        and completion_expectation_met
    )
    return BenchmarkTaskRun(
        task_id=spec.task_id,
        topic=spec.topic,
        task_class=spec.task_class,
        topic_group=spec.topic_group,
        total_score=result.scores["total"],
        hard_fail=result.hard_fail,
        hard_fail_reasons=result.hard_fail_reasons,
        expected_hard_fail=spec.expected_hard_fail,
        expected_delivery_mode=spec.expected_delivery_mode,
        expected_completion_without_error=spec.expected_completion_without_error,
        expectation_met=expectation_met,
        missing_expected_reasons=missing_expected_reasons,
        mode_expectation_met=mode_expectation_met,
        completion_expectation_met=completion_expectation_met,
        result=asdict(result),
    )


def build_topic_group_summary(task_runs: list[BenchmarkTaskRun]) -> list[dict[str, Any]]:
    grouped: dict[str, list[BenchmarkTaskRun]] = {}
    for run in task_runs:
        key = run.topic_group or run.task_class or "ungrouped"
        grouped.setdefault(key, []).append(run)

    summaries: list[dict[str, Any]] = []
    for key, items in grouped.items():
        ordered = sorted(items, key=lambda item: item.task_id)
        scores = [item.total_score for item in ordered]
        hard_fail_count = sum(item.hard_fail for item in ordered)
        delta = scores[-1] - scores[0] if len(scores) >= 2 else 0
        summaries.append(
            {
                "topic_group": key,
                "task_ids": [item.task_id for item in ordered],
                "average_total_score": round(sum(scores) / len(scores), 2),
                "hard_fail_count": hard_fail_count,
                "latest_total_score": scores[-1],
                "score_delta_first_to_last": delta,
            }
        )
    return sorted(summaries, key=lambda item: item["topic_group"])


def render_suite_markdown(result: BenchmarkSuiteResult) -> str:
    lines = [
        f"# {result.suite_name} 回归结果",
        "",
        f"- version: `{result.version}`",
        f"- task_count: `{result.task_count}`",
        f"- hard_fail_count: `{result.hard_fail_count}`",
        f"- passed_expectations: `{result.passed_expectations}`",
        f"- average_total_score: `{result.average_total_score}`",
        "",
        "## Topic Groups",
        "",
        "| topic_group | task_ids | avg_score | hard_fail_count | latest_score | delta |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for item in result.topic_groups:
        lines.append(
            f"| {item['topic_group']} | {', '.join(item['task_ids'])} | "
            f"{item['average_total_score']} | {item['hard_fail_count']} | "
            f"{item['latest_total_score']} | {item['score_delta_first_to_last']} |"
        )

    lines.extend(
        [
            "",
            "## Tasks",
            "",
            "| task_id | class | total | hard_fail | expectation_met | mode_ok | completion_ok | reasons |",
            "| --- | --- | ---: | --- | --- | --- | --- | --- |",
        ]
    )
    for item in result.tasks:
        lines.append(
            f"| {item['task_id']} | {item['task_class']} | {item['total_score']} | "
            f"{item['hard_fail']} | {item['expectation_met']} | "
            f"{item['mode_expectation_met']} | {item['completion_expectation_met']} | "
            f"{', '.join(item['hard_fail_reasons']) or '-'} |"
        )
    return "\n".join(lines) + "\n"


def compare_suite_results(
    baseline: BenchmarkSuiteResult,
    current: BenchmarkSuiteResult,
) -> BenchmarkComparison:
    baseline_tasks = {
        str(item["task_id"]): item for item in baseline.tasks
    }
    current_tasks = {
        str(item["task_id"]): item for item in current.tasks
    }
    task_ids = sorted(set(baseline_tasks) | set(current_tasks))
    task_deltas: list[dict[str, Any]] = []
    for task_id in task_ids:
        before = baseline_tasks.get(task_id)
        after = current_tasks.get(task_id)
        before_score = int(before["total_score"]) if before else 0
        after_score = int(after["total_score"]) if after else 0
        before_hard_fail = bool(before["hard_fail"]) if before else False
        after_hard_fail = bool(after["hard_fail"]) if after else False
        task_deltas.append(
            {
                "task_id": task_id,
                "baseline_total_score": before_score,
                "current_total_score": after_score,
                "total_score_delta": after_score - before_score,
                "baseline_hard_fail": before_hard_fail,
                "current_hard_fail": after_hard_fail,
                "hard_fail_changed": before_hard_fail != after_hard_fail,
                "baseline_reasons": before["hard_fail_reasons"] if before else [],
                "current_reasons": after["hard_fail_reasons"] if after else [],
            }
        )

    return BenchmarkComparison(
        baseline_version=baseline.version,
        current_version=current.version,
        task_delta_count=len(task_deltas),
        average_total_score_delta=round(
            current.average_total_score - baseline.average_total_score, 2
        ),
        hard_fail_count_delta=current.hard_fail_count - baseline.hard_fail_count,
        task_deltas=task_deltas,
    )


def render_comparison_markdown(comparison: BenchmarkComparison) -> str:
    lines = [
        "# Benchmark Baseline 对比",
        "",
        f"- baseline_version: `{comparison.baseline_version}`",
        f"- current_version: `{comparison.current_version}`",
        f"- average_total_score_delta: `{comparison.average_total_score_delta}`",
        f"- hard_fail_count_delta: `{comparison.hard_fail_count_delta}`",
        "",
        "| task_id | baseline_score | current_score | delta | baseline_hard_fail | current_hard_fail | changed |",
        "| --- | ---: | ---: | ---: | --- | --- | --- |",
    ]
    for item in comparison.task_deltas:
        lines.append(
            f"| {item['task_id']} | {item['baseline_total_score']} | "
            f"{item['current_total_score']} | {item['total_score_delta']} | "
            f"{item['baseline_hard_fail']} | {item['current_hard_fail']} | "
            f"{item['hard_fail_changed']} |"
        )
    return "\n".join(lines) + "\n"


def run_suite(manifest_path: str) -> BenchmarkSuiteResult:
    suite_name, version, specs = load_manifest(manifest_path)
    task_runs = [run_task(spec) for spec in specs]
    task_count = len(task_runs)
    hard_fail_count = sum(run.hard_fail for run in task_runs)
    passed_expectations = sum(run.expectation_met for run in task_runs)
    average_total_score = round(
        sum(run.total_score for run in task_runs) / task_count, 2
    ) if task_count else 0.0
    topic_groups = build_topic_group_summary(task_runs)
    return BenchmarkSuiteResult(
        suite_name=suite_name,
        version=version,
        task_count=task_count,
        passed_expectations=passed_expectations,
        hard_fail_count=hard_fail_count,
        average_total_score=average_total_score,
        topic_groups=topic_groups,
        tasks=[asdict(run) for run in task_runs],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a benchmark suite manifest.")
    parser.add_argument(
        "--manifest",
        default="benchmark_manifest.json",
        help="Path to benchmark manifest JSON",
    )
    parser.add_argument(
        "--format",
        choices=("json", "summary", "markdown", "compare-markdown"),
        default="json",
        help="Output format",
    )
    parser.add_argument("--output", default="", help="Optional output JSON path")
    parser.add_argument(
        "--baseline",
        default="",
        help="Optional baseline suite result JSON for comparison",
    )
    args = parser.parse_args()
    result = run_suite(args.manifest)
    payload = asdict(result)
    comparison_payload = None
    comparison_markdown = ""
    if args.baseline:
        baseline_data = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        baseline_result = BenchmarkSuiteResult(**baseline_data)
        comparison = compare_suite_results(baseline_result, result)
        comparison_payload = asdict(comparison)
        comparison_markdown = render_comparison_markdown(comparison)
    if args.output:
        if args.format == "markdown":
            Path(args.output).write_text(
                render_suite_markdown(result),
                encoding="utf-8",
            )
        elif args.format == "compare-markdown":
            Path(args.output).write_text(
                comparison_markdown,
                encoding="utf-8",
            )
        else:
            Path(args.output).write_text(
                json.dumps(
                    comparison_payload if args.format == "compare-markdown" else payload,
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
    if args.format == "summary":
        print(
            f"{result.suite_name} v{result.version} | tasks={result.task_count} | "
            f"hard_fail={result.hard_fail_count} | avg={result.average_total_score}"
        )
        for item in result.tasks:
            print(
                f"- {item['task_id']}: total={item['total_score']} "
                f"hard_fail={item['hard_fail']} "
                f"expectation_met={item['expectation_met']} "
                f"reasons={','.join(item['hard_fail_reasons']) or '-'}"
            )
    elif args.format == "markdown":
        print(render_suite_markdown(result))
    elif args.format == "compare-markdown":
        print(comparison_markdown or render_comparison_markdown(compare_suite_results(result, result)))
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
