"""Trace helpers for researcher subgraph execution."""

import json
import logging
from contextvars import ContextVar
from typing import Any

from langchain_core.runnables import RunnableConfig

logger = logging.getLogger("DeepResearch")

TRACE_RESEARCHER_PREFIX = "TRACE_RESEARCHER"
TRACE_TOOL_CALL_PREFIX = "TRACE_TOOL_CALL"
TRACE_TASK_ID_CTX: ContextVar[str] = ContextVar("trace_task_id", default="")


def _emit_trace(prefix: str, payload: dict[str, Any]) -> None:
    """Emit compact structured trace lines for benchmark reconstruction."""

    current_task_id = TRACE_TASK_ID_CTX.get().strip()
    safe_payload: dict[str, Any] = {}
    if current_task_id and "task_id" not in payload:
        safe_payload["task_id"] = current_task_id[:120]
    for key, value in payload.items():
        if value is None:
            continue
        if isinstance(value, str):
            safe_payload[key] = value[:400]
        elif isinstance(value, list):
            safe_payload[key] = value[:12]
        else:
            safe_payload[key] = value
    logger.info(
        "%s %s",
        prefix,
        json.dumps(safe_payload, ensure_ascii=False, sort_keys=True),
    )


def set_trace_task_id_from_config(config: RunnableConfig) -> str:
    """Bind the current top-level task id into trace context for async child spans."""

    configurable = {}
    if isinstance(config, dict):
        configurable = config.get("configurable", {}) or {}
    task_id = str(
        configurable.get("thread_id")
        or configurable.get("task_id")
        or ""
    ).strip()
    TRACE_TASK_ID_CTX.set(task_id)
    return task_id


def emit_researcher_trace(
    researcher_id: str,
    role: str,
    phase: str,
    **extra: Any,
) -> None:
    """Emit a researcher phase trace / 输出研究员阶段 trace。"""

    payload = {
        "researcher_id": str(researcher_id or "N/A"),
        "role": str(role or "general").lower(),
        "phase": phase,
        **extra,
    }
    _emit_trace(TRACE_RESEARCHER_PREFIX, payload)


def emit_tool_call_trace(
    researcher_id: str,
    role: str,
    tool_name: str,
    tool_call_id: str,
    tool_index: int,
    iteration: int,
    event: str,
    **extra: Any,
) -> None:
    """Emit a tool call trace / 输出工具调用 trace。"""

    payload = {
        "researcher_id": str(researcher_id or "N/A"),
        "role": str(role or "general").lower(),
        "tool_name": str(tool_name or "unknown_tool"),
        "tool_call_id": str(tool_call_id or f"missing_id_{tool_index}"),
        "tool_index": int(tool_index),
        "iteration": int(iteration),
        "event": event,
        **extra,
    }
    _emit_trace(TRACE_TOOL_CALL_PREFIX, payload)


def classify_tool_trace_status(tool_name: str, observation_text: str) -> str:
    """Map tool observation text to a compact trace status."""

    obs_str = str(observation_text or "")
    normalized_obs = obs_str.lower()
    explicit_timeout_markers = [
        f"工具 {tool_name} 调用超时",
        "timed out",
    ]
    if any(marker in obs_str or marker in normalized_obs for marker in explicit_timeout_markers):
        return "timeout"

    explicit_error_prefixes = [
        f"工具 {tool_name} 执行失败:",
        f"工具 {tool_name} 调用失败:",
    ]
    if any(obs_str.startswith(prefix) for prefix in explicit_error_prefixes):
        return "error"
    return "ok"

