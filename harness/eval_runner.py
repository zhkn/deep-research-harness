"""Evaluation runner for harness artifacts.

基于现有 benchmark_evaluator 输出 Harness 标准评测结果。
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from benchmark_evaluator import evaluate_files
from harness.schemas import EvalResult


def _metrics_from_benchmark(payload: dict[str, Any]) -> dict[str, Any]:
    key_metrics = payload.get("key_metrics") or {}
    scores = payload.get("scores") or {}
    report_metrics = payload.get("report_metrics") or {}
    overall = int(scores.get("total", 0) or 0)
    citation_candidates = int(key_metrics.get("citation_candidates", 0) or 0)
    body_refs = int(key_metrics.get("body_reference_count", 0) or report_metrics.get("body_reference_count", 0) or 0)
    citation_grounding = body_refs / max(1, citation_candidates or body_refs or 1)
    return {
        "overall_score": overall,
        "coverage": float(key_metrics.get("coverage_ratio", 0.0) or 0.0),
        "citation_grounding": round(min(citation_grounding, 1.0), 3),
        "source_quality": 1.0 if citation_candidates >= 3 else round(citation_candidates / 3, 3),
        "latency_minutes": float(key_metrics.get("elapsed_minutes", 0.0) or 0.0),
        "cost": float(key_metrics.get("cost", 0.0) or 0.0),
    }


def render_eval_summary(result: EvalResult) -> str:
    """Render a compact markdown summary."""
    metrics = result.metrics
    return "\n".join(
        [
            f"# Harness Eval Summary: {result.run_id}",
            "",
            f"- task_id: `{result.task_id}`",
            f"- overall_score: `{metrics.get('overall_score', 0)}`",
            f"- coverage: `{metrics.get('coverage', 0.0)}`",
            f"- citation_grounding: `{metrics.get('citation_grounding', 0.0)}`",
            f"- source_quality: `{metrics.get('source_quality', 0.0)}`",
            f"- hard_fail: `{result.hard_fail}`",
            f"- failure_tags: `{', '.join(result.failure_tags) or '-'}`",
            "",
        ]
    )


def compare_eval_results(
    before: dict[str, Any],
    after: dict[str, Any],
) -> dict[str, Any]:
    """Compare two standard eval payloads and expose dimension deltas."""
    before_metrics = before.get("metrics") or {}
    after_metrics = after.get("metrics") or {}
    dimensions = sorted(set(before_metrics) | set(after_metrics))
    dimension_deltas: dict[str, float] = {}
    regressions: list[str] = []
    for dimension in dimensions:
        before_value = before_metrics.get(dimension)
        after_value = after_metrics.get(dimension)
        if not isinstance(before_value, (int, float)) or not isinstance(after_value, (int, float)):
            continue
        delta = round(float(after_value) - float(before_value), 6)
        dimension_deltas[dimension] = delta
        if delta < 0 and dimension not in {"cost", "latency_minutes"}:
            regressions.append(dimension)
    return {
        "baseline_report_id": before.get("report_id") or before.get("run_id", ""),
        "current_report_id": after.get("report_id") or after.get("run_id", ""),
        "overall_score_delta": dimension_deltas.get("overall_score", 0.0),
        "dimension_deltas": dimension_deltas,
        "regressions": regressions,
    }


def run_eval_for_artifacts(
    *,
    run_id: str,
    task_id: str,
    topic: str,
    log_path: Path | str,
    report_path: Path | str,
    reports_dir: Path | str = "evals/reports",
) -> EvalResult:
    """Evaluate one run artifact bundle."""
    benchmark = evaluate_files(
        log_path=str(log_path),
        report_path=str(report_path),
        task_id=task_id,
        topic=topic,
        trace_task_id=task_id,
    )
    payload = asdict(benchmark)
    result = EvalResult(
        report_id=run_id,
        run_id=run_id,
        task_id=task_id,
        topic=topic,
        metrics=_metrics_from_benchmark(payload),
        scores=payload.get("scores") or {},
        failure_tags=list(payload.get("hard_fail_reasons") or []),
        hard_fail=bool(payload.get("hard_fail", False)),
        notes=list(payload.get("notes") or []),
    )
    output_dir = Path(reports_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{run_id}.eval.json"
    summary_path = output_dir / f"{run_id}.summary.md"
    result.output_json_path = str(json_path)
    result.output_summary_path = str(summary_path)
    json_path.write_text(json.dumps(result.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
    summary_path.write_text(render_eval_summary(result), encoding="utf-8")
    return result


def main() -> None:
    """CLI entrypoint for evaluating one artifact bundle."""
    parser = argparse.ArgumentParser(description="Run harness eval for existing artifacts.")
    subparsers = parser.add_subparsers(dest="command")
    run_parser = subparsers.add_parser("run", help="Evaluate one artifact bundle.")
    run_parser.add_argument("--run-id", required=True)
    run_parser.add_argument("--task-id", required=True)
    run_parser.add_argument("--topic", required=True)
    run_parser.add_argument("--log-path", required=True)
    run_parser.add_argument("--report-path", required=True)
    run_parser.add_argument("--reports-dir", default="evals/reports")
    compare_parser = subparsers.add_parser("compare", help="Compare two eval JSON files.")
    compare_parser.add_argument("--before", required=True)
    compare_parser.add_argument("--after", required=True)
    args = parser.parse_args()
    if args.command == "compare":
        before = json.loads(Path(args.before).read_text(encoding="utf-8"))
        after = json.loads(Path(args.after).read_text(encoding="utf-8"))
        print(json.dumps(compare_eval_results(before, after), ensure_ascii=False, indent=2))
        return
    result = run_eval_for_artifacts(
        run_id=args.run_id,
        task_id=args.task_id,
        topic=args.topic,
        log_path=args.log_path,
        report_path=args.report_path,
        reports_dir=args.reports_dir,
    )
    print(json.dumps(result.model_dump(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
