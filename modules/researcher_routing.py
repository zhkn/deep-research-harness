"""Researcher routing helpers."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, Literal

from langchain_core.messages import BaseMessage, SystemMessage
from langgraph.types import Command

from modules.researcher_loop import should_retry_missing_tool_calls
from modules.researcher_trace import emit_researcher_trace

logger = logging.getLogger("DeepResearch")
TraceEmitter = Callable[..., None]
ObservationEmitter = Callable[..., None]


def route_model_timeout_handoff(
    *,
    researcher_id: str,
    role: str,
    topic_excerpt: str,
    researcher_messages: list[BaseMessage],
    trace_emitter: TraceEmitter = emit_researcher_trace,
    route_logger: logging.Logger | None = None,
) -> Command[Literal["review_research"]]:
    """Route a researcher model timeout to quality review.

    处理研究员模型调用超时时的审查交接路由。
    """

    active_logger = route_logger or logger
    active_logger.error("子研究员模型调用超时，进入审查阶段")
    trace_emitter(
        researcher_id,
        role,
        "model_timeout_handoff",
        topic_excerpt=topic_excerpt,
    )
    return Command(
        goto="review_research",
        update={
            "researcher_messages": researcher_messages,
            "researcher_retry_count": 0,
        },
    )


def route_completed_research_handoff(
    *,
    researcher_id: str,
    role: str,
    topic_summary: str,
    review_seed_messages: list[BaseMessage],
    tool_outputs: list[BaseMessage],
    accumulated_raw_notes: list[Any],
    update_repair_state: dict[str, Any],
    search_tool_calls_this_round: int,
    low_signal_search_calls_this_round: int,
    search_observation_summaries: list[dict[str, Any]],
    current_iteration: int,
    exceeded_iterations: bool,
    observation_emitter: ObservationEmitter,
    trace_emitter: TraceEmitter = emit_researcher_trace,
    route_logger: logging.Logger | None = None,
) -> Command[Literal["review_research"]]:
    """Route completed research or exhausted iterations to quality review.

    处理 ResearchComplete 或最大工具调用次数触发的审查交接路由。
    """

    active_logger = route_logger or logger
    active_logger.info("[%s] %s... - 完成，准备进入审查", role.upper(), topic_summary)
    observation_emitter(
        researcher_id,
        role,
        search_tool_calls_this_round,
        low_signal_search_calls_this_round,
        search_observation_summaries,
        "review",
    )
    trace_emitter(
        researcher_id,
        role,
        "handoff_review",
        reason="max_iterations" if exceeded_iterations else "research_complete",
        tool_call_iterations=current_iteration,
    )
    return Command(
        goto="review_research",
        update={
            "researcher_messages": review_seed_messages + tool_outputs,
            "raw_notes": accumulated_raw_notes,
            **update_repair_state,
        },
    )


def route_missing_tool_calls(
    *,
    retry_count: int,
    max_retries: int,
    tool_call_iterations: int,
    in_repair_mode: bool,
    response_content: str,
    researcher_id: str,
    role: str,
    research_topic: str,
    researcher_messages: list[BaseMessage],
    current_iteration: int,
    trace_emitter: TraceEmitter = emit_researcher_trace,
    route_logger: logging.Logger | None = None,
) -> Command[Literal["researcher", "review_research"]]:
    """Route a researcher response that did not include tool calls.

    处理研究员未返回 tool_calls 时的重试或审查交接路由。
    """

    active_logger = route_logger or logger
    topic_summary = research_topic[:50] if len(research_topic) > 50 else research_topic
    active_logger.warning(
        "researcher[%s - %s] 未返回 tool calls (第%d次尝试, 最多%d次)",
        researcher_id,
        role.upper(),
        retry_count + 1,
        max_retries,
    )

    if should_retry_missing_tool_calls(
        retry_count=retry_count,
        max_retries=max_retries,
        tool_call_iterations=tool_call_iterations,
        in_repair_mode=in_repair_mode,
        response_content=response_content,
    ):
        active_logger.info(
            "researcher[%s - %s] 将重试 (重试次数: %d/%d) 主题: %s...",
            researcher_id,
            role.upper(),
            retry_count + 1,
            max_retries,
            topic_summary,
        )
        trace_emitter(
            researcher_id,
            role,
            "retry_no_tool_calls",
            tool_call_iterations=current_iteration,
            retry_count=retry_count + 1,
            topic_excerpt=research_topic[:180],
        )
        return Command(
            goto="researcher",
            update={
                "researcher_retry_count": retry_count + 1,
                "researcher_messages": [
                    SystemMessage(
                        content=(
                            "上一轮你输出了研究计划或说明文字，但没有实际执行工具。"
                            "下一条回复必须直接调用搜索工具或返回 ResearchComplete；"
                            "禁止再次输出“研究启动声明”“第一步计划”之类的铺垫文本。"
                        )
                    )
                ],
                "research_topic": research_topic,
                "researcher_id": researcher_id,
                "tool_call_iterations": tool_call_iterations,
            },
        )

    active_logger.error(
        "researcher[%s] 已重试%d次仍未返回 tool calls, 进入压缩阶段",
        researcher_id,
        max_retries,
    )
    trace_emitter(
        researcher_id,
        role,
        "handoff_review_no_tool_calls",
        tool_call_iterations=current_iteration,
        retry_count=retry_count,
        topic_excerpt=research_topic[:180],
    )
    return Command(
        goto="review_research",
        update={
            "researcher_messages": researcher_messages,
            "researcher_retry_count": 0,
        },
    )


def route_repair_budget_exhausted(
    *,
    researcher_id: str,
    role: str,
    route_logger: logging.Logger | None = None,
) -> Command[Literal["compress_research"]]:
    """Route exhausted repair attempts to compression.

    处理修复模式工具调用预算耗尽时的压缩交接路由。
    """

    active_logger = route_logger or logger
    active_logger.warning(
        "researcher[%s - %s] 修复预算已耗尽，强制进入压缩阶段",
        researcher_id,
        role.upper(),
    )
    return Command(
        goto="compress_research",
        update={
            "last_review_decision": "fail",
            "review_feedback": "修复预算已耗尽",
            "in_repair_mode": False,
        },
    )
