"""Shared schemas for the Deep Research self-evolving harness.

Deep Research 自进化 Harness 的共享数据模型。
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_serializer


TraceEventType = Literal[
    "node_start",
    "node_end",
    "llm_call",
    "tool_call",
    "tool_result",
    "state_snapshot",
    "error",
    "metric",
]


class TraceEvent(BaseModel):
    """Structured event emitted for a harness run.

    Harness run 中的标准结构化事件。
    """

    run_id: str
    task_id: str
    ts: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    stage: str
    event_type: TraceEventType
    agent: Optional[str] = None
    input: Any = None
    output: Any = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None

    @field_serializer("ts")
    def serialize_ts(self, value: datetime) -> str:
        """Serialize timestamps in stable UTC form."""
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


class EvalTask(BaseModel):
    """One task in a harness eval dataset.

    Harness 评测数据集中的单个任务。
    """

    task_id: str
    topic: str
    expected_delivery_mode: str = ""
    expected_hard_fail: bool = False
    expected_reasons: list[str] = Field(default_factory=list)
    fixture_log_path: str = ""
    fixture_report_path: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class RunConfig(BaseModel):
    """Runtime options for a harness batch.

    Harness 批量运行配置。
    """

    max_concurrency: int = 1
    model_provider: str = ""
    config_path: str = ""
    use_fixtures_only: bool = True
    recursion_limit: int = 60
    max_researcher_iterations: int = 3
    max_concurrent_research_units: int = 3
    max_react_tool_calls: int = 5
    max_repair_tool_calls: int = 2
    max_research_review_attempts: int = 2


class RunArtifacts(BaseModel):
    """Artifact paths produced by one harness run.

    单次 Harness run 生成的产物路径。
    """

    run_id: str
    task_id: str
    run_directory: str
    trace_path: str
    final_report_path: str
    final_state_path: str
    execution_summary_path: str
    logs_path: str
    eval_json_path: str = ""
    eval_summary_path: str = ""


class EvalResult(BaseModel):
    """Standard evaluation result written by the harness.

    Harness 写出的标准评测结果。
    """

    report_id: str
    run_id: str
    task_id: str
    topic: str
    metrics: dict[str, Any] = Field(default_factory=dict)
    scores: dict[str, Any] = Field(default_factory=dict)
    failure_tags: list[str] = Field(default_factory=list)
    hard_fail: bool = False
    notes: list[str] = Field(default_factory=list)
    output_json_path: str = ""
    output_summary_path: str = ""


class HarnessRunSummary(BaseModel):
    """Summary for a completed batch run.

    批量运行的汇总信息。
    """

    round_id: str
    run_ids: list[str] = Field(default_factory=list)
    artifacts: list[RunArtifacts] = Field(default_factory=list)
    eval_results: list[EvalResult] = Field(default_factory=list)
