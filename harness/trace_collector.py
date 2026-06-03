"""Trace collection helpers for existing Deep Research logs.

将现有日志中的 TRACE_* 行转换为标准 trace.jsonl。
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from harness.schemas import TraceEvent


TRACE_PREFIXES = {
    "TRACE_SUPERVISOR_DISPATCH": "research_supervisor",
    "TRACE_RESEARCHER": "researcher",
    "TRACE_TOOL_CALL": "tool",
}


def _parse_log_timestamp(line: str) -> datetime:
    match = re.search(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),(\d{3})", line)
    if not match:
        return datetime.now(timezone.utc)
    value = f"{match.group(1)}.{match.group(2)}"
    return datetime.strptime(value, "%Y-%m-%d %H:%M:%S.%f").replace(tzinfo=timezone.utc)


def _extract_payload(line: str, prefix: str) -> Optional[dict[str, Any]]:
    if prefix not in line:
        return None
    raw = line.split(prefix, 1)[1].strip()
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _event_type_for(prefix: str, payload: dict[str, Any]) -> str:
    if prefix == "TRACE_TOOL_CALL":
        event = str(payload.get("event") or "").lower()
        if event == "start":
            return "tool_call"
        if event in {"finish", "complete"}:
            return "tool_result"
        if str(payload.get("status") or "").lower() in {"error", "timeout"}:
            return "error"
        return "tool_call"
    if prefix == "TRACE_RESEARCHER":
        phase = str(payload.get("phase") or "").lower()
        if phase in {"enter", "start"}:
            return "node_start"
        if phase.endswith("_end") or phase in {"compress_end", "complete"}:
            return "node_end"
        return "metric"
    return "metric"


def collect_trace_events_from_log(log_text: str, run_id: str, task_id: str = "") -> list[TraceEvent]:
    """Collect standard trace events from raw log text."""
    events: list[TraceEvent] = []
    for raw_line in str(log_text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        for prefix, stage in TRACE_PREFIXES.items():
            payload = _extract_payload(line, prefix)
            if payload is None:
                continue
            resolved_task_id = str(task_id or payload.get("task_id") or "").strip()
            researcher_id = str(payload.get("researcher_id") or "").strip()
            role = str(payload.get("role") or "").strip()
            agent = ":".join(part for part in [role, researcher_id] if part) or None
            metrics = {
                key: value
                for key, value in payload.items()
                if key
                not in {
                    "task_id",
                    "researcher_id",
                    "role",
                    "event",
                    "phase",
                    "tool_call_id",
                    "tool_name",
                }
            }
            events.append(
                TraceEvent(
                    run_id=run_id,
                    task_id=resolved_task_id,
                    ts=_parse_log_timestamp(line),
                    stage=stage,
                    event_type=_event_type_for(prefix, payload),  # type: ignore[arg-type]
                    agent=agent,
                    input={
                        "tool_name": payload.get("tool_name"),
                        "tool_call_id": payload.get("tool_call_id"),
                        "event": payload.get("event") or payload.get("phase"),
                    },
                    output={"status": payload.get("status")} if payload.get("status") else None,
                    metrics=metrics,
                    error=str(payload.get("error") or "") or None,
                )
            )
            break
    return events


def write_trace_jsonl(events: list[TraceEvent], output_path: Path | str) -> None:
    """Write trace events as JSONL."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for event in events:
            handle.write(json.dumps(event.model_dump(mode="json"), ensure_ascii=False) + "\n")
