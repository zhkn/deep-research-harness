"""Run manager for the self-evolving harness.

管理 eval dataset、run_id、产物目录和批量评测。
"""

from __future__ import annotations

import json
import os
import shutil
import uuid
import asyncio
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from langchain_core.messages import HumanMessage

from core.graph import compile_graph
from harness.eval_runner import run_eval_for_artifacts
from harness.schemas import EvalTask, HarnessRunSummary, RunArtifacts, RunConfig
from harness.trace_collector import collect_trace_events_from_log, write_trace_jsonl


def _debug_log_path() -> Path:
    """Return the active DeepResearch debug log path."""
    default_log_dir = Path(__file__).resolve().parents[1] / "logs"
    return Path(os.getenv("LOG_DIR", str(default_log_dir))) / "deep_research_debug.log"


def _read_log_segment(path: Path, offset: int) -> str:
    """Read log content appended after offset, tolerating missing/rotated logs."""
    if not path.exists():
        return ""
    try:
        size = path.stat().st_size
        safe_offset = offset if 0 <= offset <= size else 0
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            handle.seek(safe_offset)
            return handle.read()
    except OSError:
        return ""


def load_eval_dataset(dataset_path: Path | str) -> list[EvalTask]:
    """Load JSONL eval tasks."""
    path = Path(dataset_path)
    tasks: list[EvalTask] = []
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc
        tasks.append(EvalTask(**payload))
    return tasks


def _new_run_id(task_id: str) -> str:
    safe_task = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in task_id)[:40]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{safe_task}-{uuid.uuid4().hex[:8]}"


def _copy_or_write_fixture(task: EvalTask, run_dir: Path) -> tuple[Path, Path]:
    report_path = run_dir / "final_report.md"
    log_path = run_dir / "logs.txt"
    if task.fixture_report_path:
        shutil.copyfile(task.fixture_report_path, report_path)
    else:
        report_path.write_text(
            f"# {task.topic}\n\nNo fixture report was supplied for this harness task.\n",
            encoding="utf-8",
        )
    if task.fixture_log_path:
        shutil.copyfile(task.fixture_log_path, log_path)
    else:
        log_path.write_text("", encoding="utf-8")
    return report_path, log_path


def load_run_config(config_path: Optional[Path | str]) -> RunConfig:
    """Load a small baseline config file.

    Supports JSON and simple YAML-like `key: value` files without adding dependencies.
    """
    if not config_path:
        return RunConfig()
    path = Path(config_path)
    if not path.exists():
        return RunConfig(config_path=str(config_path))
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        payload = json.loads(text or "{}")
    else:
        payload: dict[str, Any] = {}
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or ":" not in line:
                continue
            key, raw_value = line.split(":", 1)
            value = raw_value.strip()
            lowered = value.lower()
            if lowered in {"true", "false"}:
                parsed: Any = lowered == "true"
            else:
                try:
                    parsed = int(value)
                except ValueError:
                    parsed = value
            payload[key.strip()] = parsed
    payload["config_path"] = str(config_path)
    return RunConfig(**payload)


def _safe_json_value(value: Any) -> Any:
    """Coerce graph state values into JSON-safe payloads."""
    try:
        json.dumps(value, ensure_ascii=False)
        return value
    except TypeError:
        if isinstance(value, dict):
            return {str(key): _safe_json_value(item) for key, item in value.items()}
        if isinstance(value, list):
            return [_safe_json_value(item) for item in value]
        return str(value)


async def _execute_live_task(
    *,
    task: EvalTask,
    run_dir: Path,
    run_config: RunConfig,
    graph: Any,
) -> tuple[Path, Path, dict[str, Any]]:
    """Execute one task through the Deep Research graph."""
    report_path = run_dir / "final_report.md"
    log_path = run_dir / "logs.txt"
    graph_config = {
        "recursion_limit": run_config.recursion_limit,
        "configurable": {
            "thread_id": task.task_id,
            "task_id": task.task_id,
            "max_researcher_iterations": run_config.max_researcher_iterations,
            "max_concurrent_research_units": run_config.max_concurrent_research_units,
            "max_react_tool_calls": run_config.max_react_tool_calls,
            "max_repair_tool_calls": run_config.max_repair_tool_calls,
            "max_research_review_attempts": run_config.max_research_review_attempts,
        },
    }
    debug_log_path = _debug_log_path()
    log_offset = debug_log_path.stat().st_size if debug_log_path.exists() else 0
    result: dict[str, Any] = {}
    try:
        result = await graph.ainvoke(
            {"messages": [HumanMessage(content=task.topic)]},
            graph_config,
        )
        final_report = str((result or {}).get("final_report") or "")
        result_payload = _safe_json_value(result)
    except Exception as exc:
        final_report = f"# Live harness run failed\n\n{exc}\n"
        result_payload = {"error": str(exc)}
    report_path.write_text(final_report, encoding="utf-8")
    log_path.write_text(_read_log_segment(debug_log_path, log_offset), encoding="utf-8")
    return report_path, log_path, result_payload


async def run_dataset_once_async(
    *,
    dataset_path: Path | str,
    config_path: Optional[Path | str] = None,
    traces_dir: Path | str = "traces/runs",
    reports_dir: Path | str = "evals/reports",
    graph: Any = None,
    use_fixtures_only: Optional[bool] = None,
) -> HarnessRunSummary:
    """Run one eval dataset pass, supporting fixture and live graph tasks."""
    tasks = load_eval_dataset(dataset_path)
    run_config = load_run_config(config_path)
    if use_fixtures_only is not None:
        run_config.use_fixtures_only = bool(use_fixtures_only)
    round_id = datetime.now(timezone.utc).strftime("round-%Y%m%dT%H%M%SZ")
    summary = HarnessRunSummary(round_id=round_id)
    traces_root = Path(traces_dir)
    traces_root.mkdir(parents=True, exist_ok=True)
    Path(reports_dir).mkdir(parents=True, exist_ok=True)
    active_graph = graph

    for task in tasks:
        run_id = _new_run_id(task.task_id)
        run_dir = traces_root / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        if task.fixture_log_path or task.fixture_report_path or run_config.use_fixtures_only:
            report_path, log_path = _copy_or_write_fixture(task, run_dir)
            result_payload: dict[str, Any] = {
                "task_id": task.task_id,
                "topic": task.topic,
                "fixture_mode": True,
            }
        else:
            if active_graph is None:
                active_graph = compile_graph()
            report_path, log_path, result_payload = await _execute_live_task(
                task=task,
                run_dir=run_dir,
                run_config=run_config,
                graph=active_graph,
            )
        log_text = log_path.read_text(encoding="utf-8")
        events = collect_trace_events_from_log(log_text, run_id=run_id, task_id=task.task_id)
        trace_path = run_dir / "trace.jsonl"
        write_trace_jsonl(events, trace_path)
        final_state_path = run_dir / "final_state.json"
        execution_summary_path = run_dir / "execution_summary.json"
        final_state_path.write_text(
            json.dumps(
                {
                    "task_id": task.task_id,
                    "topic": task.topic,
                    "fixture_mode": bool(task.fixture_log_path or task.fixture_report_path),
                    "config_path": str(config_path or ""),
                    "result": result_payload,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        execution_summary_path.write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "task_id": task.task_id,
                    "trace_event_count": len(events),
                    "completed_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                    "mode": "fixture" if (task.fixture_log_path or task.fixture_report_path) else "live",
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        eval_result = run_eval_for_artifacts(
            run_id=run_id,
            task_id=task.task_id,
            topic=task.topic,
            log_path=log_path,
            report_path=report_path,
            reports_dir=reports_dir,
        )
        artifacts = RunArtifacts(
            run_id=run_id,
            task_id=task.task_id,
            run_directory=str(run_dir),
            trace_path=str(trace_path),
            final_report_path=str(report_path),
            final_state_path=str(final_state_path),
            execution_summary_path=str(execution_summary_path),
            logs_path=str(log_path),
            eval_json_path=eval_result.output_json_path,
            eval_summary_path=eval_result.output_summary_path,
        )
        summary.run_ids.append(run_id)
        summary.artifacts.append(artifacts)
        summary.eval_results.append(eval_result)
    return summary


def run_dataset_once(
    *,
    dataset_path: Path | str,
    config_path: Optional[Path | str] = None,
    traces_dir: Path | str = "traces/runs",
    reports_dir: Path | str = "evals/reports",
    use_fixtures_only: Optional[bool] = None,
) -> HarnessRunSummary:
    """Synchronous wrapper for one eval dataset pass."""
    return asyncio.run(
        run_dataset_once_async(
            dataset_path=dataset_path,
            config_path=config_path,
            traces_dir=traces_dir,
            reports_dir=reports_dir,
            use_fixtures_only=use_fixtures_only,
        )
    )
