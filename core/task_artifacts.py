"""Task-scoped artifact archiving and quality checks."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from benchmark_evaluator import evaluate_files


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RUNS_DIR = ROOT / "task_runs"
DEFAULT_LOG_DIR = ROOT / "logs"
DEFAULT_TEST_COMMAND = [sys.executable, "scripts/quality_runner.py", "tests"]


@dataclass
class TaskArtifactBundle:
    run_directory: str
    date_key: str
    sequence: int
    metadata_path: str
    merged_log_path: str
    service_log_path: str
    debug_log_path: str
    report_path: str
    benchmark_json_path: str
    benchmark_summary_path: str
    test_output_path: str
    registry_path: str


def _safe_read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return ""


def _parse_timestamp(line: str) -> Optional[datetime]:
    prefix = str(line or "")[:23]
    try:
        return datetime.strptime(prefix, "%Y-%m-%d %H:%M:%S,%f")
    except ValueError:
        return None


def allocate_task_run_directory(
    base_dir: Path | str = DEFAULT_RUNS_DIR,
    now: Optional[datetime] = None,
) -> tuple[Path, str, int]:
    base_path = Path(base_dir)
    current_time = now or datetime.now()
    date_key = current_time.strftime("%Y%m%d")
    date_dir = base_path / date_key
    date_dir.mkdir(parents=True, exist_ok=True)

    sequences: list[int] = []
    for child in date_dir.iterdir():
        if not child.is_dir():
            continue
        try:
            sequences.append(int(child.name))
        except ValueError:
            continue
    next_sequence = (max(sequences) + 1) if sequences else 1
    run_dir = date_dir / f"{next_sequence:03d}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir, date_key, next_sequence


def extract_task_log_slice(
    *,
    task_id: str,
    source_path: Path | str,
    started_at: Optional[datetime] = None,
    completed_at: Optional[datetime] = None,
    include_taskless_lines: bool = False,
) -> str:
    source = Path(source_path)
    text = _safe_read_text(source)
    if not text:
        return ""

    matched_lines: list[str] = []
    for raw_line in text.splitlines():
        line = str(raw_line or "")
        if not line.strip():
            continue
        contains_task_id = task_id in line
        if contains_task_id:
            matched_lines.append(line)
            continue
        if not include_taskless_lines:
            continue
        ts = _parse_timestamp(line)
        if ts is None or started_at is None or completed_at is None:
            continue
        if started_at <= ts <= completed_at:
            matched_lines.append(line)
    return "\n".join(matched_lines).strip()


def build_merged_task_log(
    *,
    task_id: str,
    service_log_path: Path | str,
    debug_log_path: Path | str,
    started_at: Optional[datetime] = None,
    completed_at: Optional[datetime] = None,
) -> tuple[str, str, str]:
    service_slice = extract_task_log_slice(
        task_id=task_id,
        source_path=service_log_path,
        started_at=started_at,
        completed_at=completed_at,
        include_taskless_lines=True,
    )
    debug_slice = extract_task_log_slice(
        task_id=task_id,
        source_path=debug_log_path,
        started_at=started_at,
        completed_at=completed_at,
        include_taskless_lines=False,
    )

    sections: list[str] = []
    if service_slice:
        sections.append("=== service_log ===")
        sections.append(service_slice)
    if debug_slice:
        sections.append("=== debug_log ===")
        sections.append(debug_slice)
    return "\n".join(sections).strip(), service_slice, debug_slice


def write_task_registry_entry(registry_path: Path | str, payload: dict[str, Any]) -> None:
    registry = Path(registry_path)
    registry.parent.mkdir(parents=True, exist_ok=True)
    with registry.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def run_single_benchmark(
    *,
    log_path: Path | str,
    report_path: Path | str,
    task_id: str,
    topic: str,
    output_json_path: Path | str,
    output_summary_path: Path | str,
) -> dict[str, Any]:
    result = evaluate_files(
        log_path=str(log_path),
        report_path=str(report_path),
        task_id=task_id,
        topic=topic,
        trace_task_id=task_id,
    )
    payload = asdict(result)
    Path(output_json_path).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    summary = (
        f"{result.task_id or '-'} | total={result.scores['total']} | "
        f"hard_fail={result.hard_fail} | reasons={','.join(result.hard_fail_reasons) or '-'}\n"
    )
    Path(output_summary_path).write_text(summary, encoding="utf-8")
    return {
        "total_score": int(result.scores.get("total", 0)),
        "hard_fail": bool(result.hard_fail),
        "hard_fail_reasons": list(result.hard_fail_reasons),
        "summary": summary.strip(),
    }


def run_regression_tests(
    output_path: Path | str,
    command: Optional[list[str]] = None,
) -> dict[str, Any]:
    completed = subprocess.run(
        command or DEFAULT_TEST_COMMAND,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    combined_output = (completed.stdout or "") + (completed.stderr or "")
    Path(output_path).write_text(combined_output, encoding="utf-8")
    return {
        "returncode": int(completed.returncode),
        "command": list(command or DEFAULT_TEST_COMMAND),
    }


def archive_task_run(
    *,
    task_id: str,
    topic: str,
    status: str,
    started_at: datetime,
    completed_at: datetime,
    report_content: str,
    log_dir: Path | str = DEFAULT_LOG_DIR,
    runs_dir: Path | str = DEFAULT_RUNS_DIR,
    error_message: str = "",
    run_benchmark: bool = True,
    run_tests: bool = True,
) -> TaskArtifactBundle:
    log_root = Path(log_dir)
    run_dir, date_key, sequence = allocate_task_run_directory(runs_dir, now=started_at)

    service_source_path = log_root / "deep_research_service.log"
    debug_source_path = log_root / "deep_research_debug.log"
    merged_log_path = run_dir / "task.log"
    service_log_path = run_dir / "service.log"
    debug_log_path = run_dir / "debug.log"
    report_path = run_dir / "report.txt"
    metadata_path = run_dir / "task.json"
    benchmark_json_path = run_dir / "benchmark.json"
    benchmark_summary_path = run_dir / "benchmark.summary.txt"
    test_output_path = run_dir / "tests.txt"
    registry_path = Path(runs_dir) / "registry.jsonl"

    merged_log, service_slice, debug_slice = build_merged_task_log(
        task_id=task_id,
        service_log_path=service_source_path,
        debug_log_path=debug_source_path,
        started_at=started_at,
        completed_at=completed_at,
    )
    merged_log_path.write_text(merged_log, encoding="utf-8")
    service_log_path.write_text(service_slice, encoding="utf-8")
    debug_log_path.write_text(debug_slice, encoding="utf-8")
    report_path.write_text(report_content or "", encoding="utf-8")

    metadata: dict[str, Any] = {
        "task_id": task_id,
        "topic": topic,
        "status": status,
        "started_at": started_at.isoformat(),
        "completed_at": completed_at.isoformat(),
        "date_key": date_key,
        "sequence": sequence,
        "report_path": str(report_path),
        "merged_log_path": str(merged_log_path),
        "service_log_path": str(service_log_path),
        "debug_log_path": str(debug_log_path),
        "error_message": error_message,
        "benchmark": {"enabled": run_benchmark},
        "tests": {"enabled": run_tests},
    }

    if run_benchmark and merged_log.strip() and (report_content or "").strip():
        metadata["benchmark"]["result"] = run_single_benchmark(
            log_path=merged_log_path,
            report_path=report_path,
            task_id=task_id,
            topic=topic,
            output_json_path=benchmark_json_path,
            output_summary_path=benchmark_summary_path,
        )
    else:
        benchmark_json_path.write_text("{}", encoding="utf-8")
        benchmark_summary_path.write_text("", encoding="utf-8")
        metadata["benchmark"]["skipped"] = True
        metadata["benchmark"]["skip_reason"] = "missing_log_or_report"

    if run_tests:
        metadata["tests"]["result"] = run_regression_tests(test_output_path)
    else:
        test_output_path.write_text("", encoding="utf-8")
        metadata["tests"]["skipped"] = True

    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_task_registry_entry(
        registry_path,
        {
            "task_id": task_id,
            "topic": topic,
            "status": status,
            "date_key": date_key,
            "sequence": sequence,
            "run_directory": str(run_dir),
            "metadata_path": str(metadata_path),
            "completed_at": completed_at.isoformat(),
        },
    )

    return TaskArtifactBundle(
        run_directory=str(run_dir),
        date_key=date_key,
        sequence=sequence,
        metadata_path=str(metadata_path),
        merged_log_path=str(merged_log_path),
        service_log_path=str(service_log_path),
        debug_log_path=str(debug_log_path),
        report_path=str(report_path),
        benchmark_json_path=str(benchmark_json_path),
        benchmark_summary_path=str(benchmark_summary_path),
        test_output_path=str(test_output_path),
        registry_path=str(registry_path),
    )
