"""Archived research task API routes."""

import json
import logging
import os
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException

router = APIRouter(prefix="/api/v1/tasks", tags=["tasks"])
logger = logging.getLogger("DeepResearchService")


def _task_runs_dir() -> Path:
    return Path(
        os.getenv(
            "TASK_RUNS_DIR",
            os.path.join(os.path.dirname(os.path.dirname(__file__)), "task_runs"),
        )
    )


def _read_json_file(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8") or "{}")
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=500, detail=f"invalid json artifact: {path.name}") from exc


def _read_registry_entries() -> list[dict[str, Any]]:
    registry_path = _task_runs_dir() / "registry.jsonl"
    if not registry_path.exists():
        return []
    entries: list[dict[str, Any]] = []
    for raw_line in registry_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            logger.error("Skipping invalid task registry line: %s", line[:200])
    return entries


def _find_task_entry(task_id: str) -> dict[str, Any]:
    for entry in reversed(_read_registry_entries()):
        if entry.get("task_id") == task_id:
            return entry
    raise HTTPException(status_code=404, detail="task not found")


@router.get("")
async def list_research_tasks() -> dict[str, Any]:
    """列出已归档研究任务 / List archived research tasks."""

    return {"tasks": _read_registry_entries()}


@router.get("/{task_id}")
async def get_research_task(task_id: str) -> dict[str, Any]:
    """读取单个任务摘要 / Read one archived task summary."""

    entry = _find_task_entry(task_id)
    metadata_path = Path(str(entry.get("metadata_path") or ""))
    metadata = _read_json_file(metadata_path) if metadata_path.exists() else {}
    return {"task": entry, "metadata": metadata}


@router.get("/{task_id}/report")
async def get_research_task_report(task_id: str) -> dict[str, Any]:
    """读取单个任务报告 / Read one archived task report."""

    entry = _find_task_entry(task_id)
    metadata_path = Path(str(entry.get("metadata_path") or ""))
    metadata = _read_json_file(metadata_path) if metadata_path.exists() else {}
    report_path = Path(str(metadata.get("report_path") or ""))
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="task report not found")
    return {
        "task_id": task_id,
        "report_path": str(report_path),
        "report": report_path.read_text(encoding="utf-8"),
    }

