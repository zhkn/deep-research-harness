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
RawNotesExtender = Callable[[list[Any], list[BaseMessage]], list[Any]]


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


def route_low_signal_search_handoff(
    *,
    researcher_id: str,
    role: str,
    review_seed_messages: list[BaseMessage],
    tool_outputs: list[BaseMessage],
    accumulated_raw_notes: list[Any],
    update_repair_state: dict[str, Any],
    search_tool_calls_this_round: int,
    low_signal_search_calls_this_round: int,
    search_observation_summaries: list[dict[str, Any]],
    current_iteration: int,
    low_signal_search_streak: int,
    observation_emitter: ObservationEmitter,
    raw_notes_extender: RawNotesExtender,
    trace_emitter: TraceEmitter = emit_researcher_trace,
    route_logger: logging.Logger | None = None,
) -> Command[Literal["compress_research"]]:
    """Route repeated low-signal searches to compression.

    处理连续低信号搜索导致的轻量压缩交接路由。
    """

    gap_message = (
        f"连续 {low_signal_search_streak} 轮搜索未获得可用外部来源或有效证据，"
        "为避免 researcher 空转，提前结束检索并直接进入轻量压缩。"
    )
    active_logger = route_logger or logger
    active_logger.info(
        "researcher[%s - %s] %s",
        researcher_id,
        role.upper(),
        gap_message,
    )
    observation_emitter(
        researcher_id,
        role,
        search_tool_calls_this_round,
        low_signal_search_calls_this_round,
        search_observation_summaries,
        "compress",
    )
    trace_emitter(
        researcher_id,
        role,
        "handoff_compress",
        reason="low_signal_search_streak",
        tool_call_iterations=current_iteration,
        low_signal_search_streak=low_signal_search_streak,
    )
    gap_system_message = SystemMessage(content=gap_message)
    return Command(
        goto="compress_research",
        update={
            "researcher_messages": review_seed_messages
            + tool_outputs
            + [gap_system_message],
            "raw_notes": raw_notes_extender(
                accumulated_raw_notes,
                [gap_system_message],
            ),
            "researcher_retry_count": 0,
            "skip_review_due_to_low_signal": True,
            **update_repair_state,
        },
    )


def route_continue_research_loop(
    *,
    researcher_id: str,
    role: str,
    topic_summary: str,
    tool_outputs: list[BaseMessage],
    accumulated_raw_notes: list[Any],
    update_repair_state: dict[str, Any],
    search_tool_calls_this_round: int,
    low_signal_search_calls_this_round: int,
    search_observation_summaries: list[dict[str, Any]],
    current_iteration: int,
    tool_call_count: int,
    observation_emitter: ObservationEmitter,
    trace_emitter: TraceEmitter = emit_researcher_trace,
    route_logger: logging.Logger | None = None,
) -> Command[Literal["researcher"]]:
    """Route completed tool execution back to the researcher loop.

    处理工具执行后继续研究的循环路由。
    """

    active_logger = route_logger or logger
    active_logger.info("[%s] %s... - 继续研究，已完成工具执行", role.upper(), topic_summary)
    observation_emitter(
        researcher_id,
        role,
        search_tool_calls_this_round,
        low_signal_search_calls_this_round,
        search_observation_summaries,
        "continue",
    )
    trace_emitter(
        researcher_id,
        role,
        "loop_continue",
        tool_call_iterations=current_iteration,
        tool_call_count=tool_call_count,
    )
    return Command(
        goto="researcher",
        update={
            "researcher_messages": tool_outputs,
            "raw_notes": accumulated_raw_notes,
            "researcher_retry_count": 0,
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


def route_review_disabled(
    *,
    route_logger: logging.Logger | None = None,
) -> Command[Literal["compress_research"]]:
    """Route directly to compression when research review is disabled.

    处理关闭研究审查时的压缩交接路由。
    """

    active_logger = route_logger or logger
    active_logger.info("研究审查已禁用，直接进入压缩阶段")
    return Command(goto="compress_research")


def route_review_attempts_exhausted(
    *,
    review_count: int,
    max_attempts: int,
    route_logger: logging.Logger | None = None,
) -> Command[Literal["compress_research"]]:
    """Route to compression when the review attempt budget is exhausted.

    处理达到最大审查次数时的压缩交接路由。
    """

    active_logger = route_logger or logger
    active_logger.warning("已达到最大审查次数 (%s)，进入压缩阶段", max_attempts)
    return Command(
        goto="compress_research",
        update={
            "last_review_decision": "fail",
            "review_feedback": "已达到最大审查次数",
            "review_count": review_count + 1,
            "in_repair_mode": False,
        },
    )


def route_review_passed(
    *,
    researcher_id: str,
    role: str,
    confidence_score: float,
    review_count: int,
    trace_emitter: TraceEmitter = emit_researcher_trace,
    route_logger: logging.Logger | None = None,
) -> Command[Literal["compress_research"]]:
    """Route a passed review to compression.

    处理审查通过后的压缩交接路由。
    """

    active_logger = route_logger or logger
    active_logger.info("审查通过，进入压缩阶段")
    trace_emitter(
        researcher_id,
        role,
        "review_result",
        status="pass",
        confidence=confidence_score,
        review_count=review_count + 1,
    )
    return Command(
        goto="compress_research",
        update={
            "last_review_decision": "pass",
            "review_count": review_count + 1,
            "in_repair_mode": False,
        },
    )


def route_review_soft_failed(
    *,
    researcher_id: str,
    role: str,
    feedback: str,
    confidence_score: float,
    soft_fail_issues: list[str],
    review_count: int,
    soft_fail_rounds_used: int,
    soft_fail_round_cap: int,
    in_repair_mode: bool,
    main_budget_exhausted: bool,
    trace_emitter: TraceEmitter = emit_researcher_trace,
    route_logger: logging.Logger | None = None,
) -> Command[Literal["researcher"]]:
    """Route a soft-failed review back to the researcher for repair.

    处理审查软失败后的补证研究路由。
    """

    merged_feedback = (
        f"{feedback}\n\n质量增强建议：\n"
        + "\n".join(f"- {issue}" for issue in soft_fail_issues)
    )
    guidance_message = (
        "请继续补充研究以提升报告效果（准确性/丰富性/专业性）：\n"
        + "\n".join(f"- {issue}" for issue in soft_fail_issues)
        + "\n仅允许本轮补证，完成后再调用 ResearchComplete。"
    )
    active_logger = route_logger or logger
    active_logger.info(
        "审查软失败：进入补证轮次（%s/%s）",
        soft_fail_rounds_used + 1,
        soft_fail_round_cap,
    )
    trace_emitter(
        researcher_id,
        role,
        "review_result",
        status="soft_fail",
        confidence=confidence_score,
        review_count=review_count + 1,
    )
    return Command(
        goto="researcher",
        update={
            "researcher_messages": [SystemMessage(content=guidance_message)],
            "review_feedback": merged_feedback,
            "last_review_decision": "fail",
            "review_count": review_count + 1,
            "in_repair_mode": in_repair_mode or main_budget_exhausted,
        },
    )


def route_review_failed(
    *,
    review_result: Any,
    researcher_id: str,
    role: str,
    feedback: str,
    specific_issues: list[str],
    confidence_score: float,
    review_count: int,
    failure_context: dict[str, Any],
    failure_handler: Callable[..., Any],
    trace_emitter: TraceEmitter = emit_researcher_trace,
    route_logger: logging.Logger | None = None,
) -> Any:
    """Route a failed review through the failure handler.

    处理审查失败后的失败路由委托。
    """

    active_logger = route_logger or logger
    active_logger.info("审查未通过: %s", feedback)
    active_logger.info("具体问题: %s", ", ".join(specific_issues))
    trace_emitter(
        researcher_id,
        role,
        "review_result",
        status="fail",
        confidence=confidence_score,
        review_count=review_count + 1,
    )
    return failure_handler(review_result, **failure_context)


def route_review_fallback_passed(
    *,
    researcher_id: str,
    role: str,
    confidence_score: float,
    review_count: int,
    trace_emitter: TraceEmitter = emit_researcher_trace,
) -> Command[Literal["compress_research"]]:
    """Route a fallback parsed pass decision to compression.

    处理回退审查解析为通过时的压缩交接路由。
    """

    trace_emitter(
        researcher_id,
        role,
        "review_result",
        status="pass_fallback",
        confidence=confidence_score,
        review_count=review_count + 1,
    )
    return Command(
        goto="compress_research",
        update={
            "last_review_decision": "pass",
            "review_count": review_count + 1,
            "in_repair_mode": False,
        },
    )


def route_review_fallback_failed(
    *,
    review_result: Any,
    researcher_id: str,
    role: str,
    confidence_score: float,
    review_count: int,
    failure_context: dict[str, Any],
    failure_handler: Callable[..., Any],
    trace_emitter: TraceEmitter = emit_researcher_trace,
) -> Any:
    """Route a fallback parsed fail decision through the failure handler.

    处理回退审查解析为失败时的失败路由委托。
    """

    trace_emitter(
        researcher_id,
        role,
        "review_result",
        status="fail_fallback",
        confidence=confidence_score,
        review_count=review_count + 1,
    )
    return failure_handler(review_result, **failure_context)


def route_review_error_compression(
    *,
    researcher_id: str,
    role: str,
    review_count: int,
    trace_emitter: TraceEmitter = emit_researcher_trace,
    route_logger: logging.Logger | None = None,
) -> Command[Literal["compress_research"]]:
    """Route unrecoverable review errors to compression.

    处理审查和回退审查都失败后的压缩兜底路由。
    """

    active_logger = route_logger or logger
    active_logger.info("审查失败，进入压缩阶段")
    trace_emitter(
        researcher_id,
        role,
        "review_result",
        status="error",
        review_count=review_count + 1,
    )
    return Command(
        goto="compress_research",
        update={
            "last_review_decision": "fail",
            "review_feedback": "审查失败，进入压缩阶段",
            "review_count": review_count + 1,
            "in_repair_mode": False,
        },
    )
