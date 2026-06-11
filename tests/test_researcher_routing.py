"""Tests for researcher routing helpers."""

from __future__ import annotations

from langchain_core.messages import AIMessage, SystemMessage

from modules.researcher_routing import (
    route_completed_research_handoff,
    route_continue_research_loop,
    route_low_signal_search_handoff,
    route_model_timeout_handoff,
    route_missing_tool_calls,
    route_repair_budget_exhausted,
    route_review_attempts_exhausted,
    route_review_disabled,
    route_review_failed,
    route_review_fallback_failed,
    route_review_fallback_passed,
    route_review_error_compression,
    route_review_passed,
    route_review_soft_failed,
)


def test_route_missing_tool_calls_retries_planning_only_response() -> None:
    traces: list[tuple[str, dict]] = []

    def trace_emitter(researcher_id: str, role: str, phase: str, **payload):
        traces.append((phase, payload))

    result = route_missing_tool_calls(
        retry_count=0,
        max_retries=2,
        tool_call_iterations=0,
        in_repair_mode=False,
        response_content="第一步，我将先规划检索路径。",
        researcher_id="r-1",
        role="market",
        research_topic="固态电池市场机会",
        researcher_messages=[AIMessage(content="第一步，我将先规划检索路径。")],
        current_iteration=0,
        trace_emitter=trace_emitter,
    )

    assert result.goto == "researcher"
    assert result.update["researcher_retry_count"] == 1
    assert result.update["researcher_id"] == "r-1"
    assert result.update["research_topic"] == "固态电池市场机会"
    assert isinstance(result.update["researcher_messages"][0], SystemMessage)
    assert "必须直接调用搜索工具" in result.update["researcher_messages"][0].content
    assert traces[0][0] == "retry_no_tool_calls"
    assert traces[0][1]["retry_count"] == 1


def test_route_missing_tool_calls_hands_off_to_review_after_retry_budget() -> None:
    traces: list[tuple[str, dict]] = []
    messages = [AIMessage(content="没有工具调用")]

    def trace_emitter(researcher_id: str, role: str, phase: str, **payload):
        traces.append((phase, payload))

    result = route_missing_tool_calls(
        retry_count=2,
        max_retries=2,
        tool_call_iterations=0,
        in_repair_mode=False,
        response_content="没有工具调用",
        researcher_id="r-2",
        role="general",
        research_topic="Agent harness",
        researcher_messages=messages,
        current_iteration=0,
        trace_emitter=trace_emitter,
    )

    assert result.goto == "review_research"
    assert result.update["researcher_messages"] is messages
    assert result.update["researcher_retry_count"] == 0
    assert traces[0][0] == "handoff_review_no_tool_calls"
    assert traces[0][1]["retry_count"] == 2


def test_route_repair_budget_exhausted_hands_off_to_compression() -> None:
    result = route_repair_budget_exhausted(
        researcher_id="r-3",
        role="technical",
    )

    assert result.goto == "compress_research"
    assert result.update == {
        "last_review_decision": "fail",
        "review_feedback": "修复预算已耗尽",
        "in_repair_mode": False,
    }


def test_route_model_timeout_handoff_routes_to_review() -> None:
    traces: list[tuple[str, dict]] = []
    messages = [AIMessage(content="已有研究上下文")]

    def trace_emitter(researcher_id: str, role: str, phase: str, **payload):
        traces.append((phase, payload))

    result = route_model_timeout_handoff(
        researcher_id="r-timeout",
        role="policy",
        topic_excerpt="AI governance",
        researcher_messages=messages,
        trace_emitter=trace_emitter,
    )

    assert result.goto == "review_research"
    assert result.update == {
        "researcher_messages": messages,
        "researcher_retry_count": 0,
    }
    assert traces == [
        (
            "model_timeout_handoff",
            {"topic_excerpt": "AI governance"},
        )
    ]


def test_route_completed_research_handoff_routes_max_iterations_to_review() -> None:
    observations: list[tuple[str, int, int, str]] = []
    traces: list[tuple[str, dict]] = []
    review_messages = [AIMessage(content="研究员响应")]
    tool_outputs = [SystemMessage(content="工具输出")]
    update_repair_state = {"repair_tool_calls_used": 2, "in_repair_mode": True}

    def observation_emitter(
        researcher_id: str,
        role: str,
        search_calls: int,
        low_signal_calls: int,
        summaries: list[dict],
        action: str,
    ) -> None:
        observations.append((researcher_id, search_calls, low_signal_calls, action))

    def trace_emitter(researcher_id: str, role: str, phase: str, **payload):
        traces.append((phase, payload))

    result = route_completed_research_handoff(
        researcher_id="r-complete",
        role="market",
        topic_summary="固态电池",
        review_seed_messages=review_messages,
        tool_outputs=tool_outputs,
        accumulated_raw_notes=["note-a"],
        update_repair_state=update_repair_state,
        search_tool_calls_this_round=2,
        low_signal_search_calls_this_round=1,
        search_observation_summaries=[{"tool": "web_search"}],
        current_iteration=5,
        exceeded_iterations=True,
        observation_emitter=observation_emitter,
        trace_emitter=trace_emitter,
    )

    assert result.goto == "review_research"
    assert result.update == {
        "researcher_messages": review_messages + tool_outputs,
        "raw_notes": ["note-a"],
        "repair_tool_calls_used": 2,
        "in_repair_mode": True,
    }
    assert observations == [("r-complete", 2, 1, "review")]
    assert traces == [
        (
            "handoff_review",
            {"reason": "max_iterations", "tool_call_iterations": 5},
        )
    ]


def test_route_completed_research_handoff_routes_research_complete_to_review() -> None:
    traces: list[tuple[str, dict]] = []

    def trace_emitter(researcher_id: str, role: str, phase: str, **payload):
        traces.append((phase, payload))

    result = route_completed_research_handoff(
        researcher_id="r-complete",
        role="market",
        topic_summary="固态电池",
        review_seed_messages=[],
        tool_outputs=[],
        accumulated_raw_notes=[],
        update_repair_state={},
        search_tool_calls_this_round=0,
        low_signal_search_calls_this_round=0,
        search_observation_summaries=[],
        current_iteration=3,
        exceeded_iterations=False,
        observation_emitter=lambda *args: None,
        trace_emitter=trace_emitter,
    )

    assert result.goto == "review_research"
    assert result.update == {
        "researcher_messages": [],
        "raw_notes": [],
    }
    assert traces == [
        (
            "handoff_review",
            {"reason": "research_complete", "tool_call_iterations": 3},
        )
    ]


def test_route_low_signal_search_handoff_routes_to_compression() -> None:
    observations: list[tuple[str, int, int, str]] = []
    traces: list[tuple[str, dict]] = []
    review_messages = [AIMessage(content="研究员响应")]
    tool_outputs = [SystemMessage(content="低信号工具输出")]
    update_repair_state = {"repair_tool_calls_used": 1, "in_repair_mode": True}
    raw_note_inputs: list[tuple[list[str], list[SystemMessage]]] = []

    def observation_emitter(
        researcher_id: str,
        role: str,
        search_calls: int,
        low_signal_calls: int,
        summaries: list[dict],
        action: str,
    ) -> None:
        observations.append((researcher_id, search_calls, low_signal_calls, action))

    def trace_emitter(researcher_id: str, role: str, phase: str, **payload):
        traces.append((phase, payload))

    def raw_notes_extender(
        existing_notes: list[str],
        new_messages: list[SystemMessage],
    ) -> list[str]:
        raw_note_inputs.append((existing_notes, new_messages))
        return existing_notes + ["gap-note"]

    result = route_low_signal_search_handoff(
        researcher_id="r-low",
        role="market",
        review_seed_messages=review_messages,
        tool_outputs=tool_outputs,
        accumulated_raw_notes=["note-a"],
        update_repair_state=update_repair_state,
        search_tool_calls_this_round=2,
        low_signal_search_calls_this_round=2,
        search_observation_summaries=[{"tool": "web_search"}],
        current_iteration=4,
        low_signal_search_streak=2,
        observation_emitter=observation_emitter,
        raw_notes_extender=raw_notes_extender,
        trace_emitter=trace_emitter,
    )

    assert result.goto == "compress_research"
    assert result.update["researcher_messages"][:2] == review_messages + tool_outputs
    gap_message = result.update["researcher_messages"][-1]
    assert isinstance(gap_message, SystemMessage)
    assert "连续 2 轮搜索未获得可用外部来源或有效证据" in gap_message.content
    assert result.update["raw_notes"] == ["note-a", "gap-note"]
    assert result.update["researcher_retry_count"] == 0
    assert result.update["skip_review_due_to_low_signal"] is True
    assert result.update["repair_tool_calls_used"] == 1
    assert result.update["in_repair_mode"] is True
    assert raw_note_inputs == [(["note-a"], [gap_message])]
    assert observations == [("r-low", 2, 2, "compress")]
    assert traces == [
        (
            "handoff_compress",
            {
                "reason": "low_signal_search_streak",
                "tool_call_iterations": 4,
                "low_signal_search_streak": 2,
            },
        )
    ]


def test_route_continue_research_loop_routes_back_to_researcher() -> None:
    observations: list[tuple[str, int, int, str]] = []
    traces: list[tuple[str, dict]] = []
    tool_outputs = [SystemMessage(content="工具输出")]
    update_repair_state = {
        "repair_tool_calls_used": 3,
        "in_repair_mode": True,
        "low_signal_search_streak": 0,
    }

    def observation_emitter(
        researcher_id: str,
        role: str,
        search_calls: int,
        low_signal_calls: int,
        summaries: list[dict],
        action: str,
    ) -> None:
        observations.append((researcher_id, search_calls, low_signal_calls, action))

    def trace_emitter(researcher_id: str, role: str, phase: str, **payload):
        traces.append((phase, payload))

    result = route_continue_research_loop(
        researcher_id="r-loop",
        role="technical",
        topic_summary="储能",
        tool_outputs=tool_outputs,
        accumulated_raw_notes=["note-a"],
        update_repair_state=update_repair_state,
        search_tool_calls_this_round=1,
        low_signal_search_calls_this_round=0,
        search_observation_summaries=[{"tool": "web_search"}],
        current_iteration=6,
        tool_call_count=2,
        observation_emitter=observation_emitter,
        trace_emitter=trace_emitter,
    )

    assert result.goto == "researcher"
    assert result.update == {
        "researcher_messages": tool_outputs,
        "raw_notes": ["note-a"],
        "researcher_retry_count": 0,
        "repair_tool_calls_used": 3,
        "in_repair_mode": True,
        "low_signal_search_streak": 0,
    }
    assert observations == [("r-loop", 1, 0, "continue")]
    assert traces == [
        (
            "loop_continue",
            {"tool_call_iterations": 6, "tool_call_count": 2},
        )
    ]


def test_route_review_disabled_routes_to_compression() -> None:
    result = route_review_disabled()

    assert result.goto == "compress_research"
    assert result.update is None


def test_route_review_attempts_exhausted_routes_to_compression() -> None:
    result = route_review_attempts_exhausted(review_count=2, max_attempts=2)

    assert result.goto == "compress_research"
    assert result.update == {
        "last_review_decision": "fail",
        "review_feedback": "已达到最大审查次数",
        "review_count": 3,
        "in_repair_mode": False,
    }


def test_route_review_passed_routes_to_compression() -> None:
    traces: list[tuple[str, dict]] = []

    def trace_emitter(researcher_id: str, role: str, phase: str, **payload):
        traces.append((phase, payload))

    result = route_review_passed(
        researcher_id="r-pass",
        role="market",
        confidence_score=0.86,
        review_count=2,
        trace_emitter=trace_emitter,
    )

    assert result.goto == "compress_research"
    assert result.update == {
        "last_review_decision": "pass",
        "review_count": 3,
        "in_repair_mode": False,
    }
    assert traces == [
        (
            "review_result",
            {"status": "pass", "confidence": 0.86, "review_count": 3},
        )
    ]


def test_route_review_soft_failed_routes_to_researcher_for_repair() -> None:
    traces: list[tuple[str, dict]] = []

    def trace_emitter(researcher_id: str, role: str, phase: str, **payload):
        traces.append((phase, payload))

    result = route_review_soft_failed(
        researcher_id="r-soft",
        role="market",
        feedback="总体通过，但建议补强。",
        confidence_score=0.79,
        soft_fail_issues=["独立来源不足（<2）", "分析维度覆盖不足（<4）"],
        review_count=1,
        soft_fail_rounds_used=0,
        soft_fail_round_cap=2,
        in_repair_mode=False,
        main_budget_exhausted=True,
        trace_emitter=trace_emitter,
    )

    assert result.goto == "researcher"
    guidance = result.update["researcher_messages"][0]
    assert isinstance(guidance, SystemMessage)
    assert "请继续补充研究以提升报告效果" in guidance.content
    assert "- 独立来源不足（<2）" in guidance.content
    assert "仅允许本轮补证" in guidance.content
    assert result.update["review_feedback"] == (
        "总体通过，但建议补强。\n\n质量增强建议：\n"
        "- 独立来源不足（<2）\n"
        "- 分析维度覆盖不足（<4）"
    )
    assert result.update["last_review_decision"] == "fail"
    assert result.update["review_count"] == 2
    assert result.update["in_repair_mode"] is True
    assert traces == [
        (
            "review_result",
            {"status": "soft_fail", "confidence": 0.79, "review_count": 2},
        )
    ]


def test_route_review_failed_delegates_to_failure_handler() -> None:
    traces: list[tuple[str, dict]] = []
    handler_calls: list[tuple[object, dict]] = []
    review_result = object()

    def trace_emitter(researcher_id: str, role: str, phase: str, **payload):
        traces.append((phase, payload))

    def failure_handler(result: object, **context):
        handler_calls.append((result, context))
        return "failure-command"

    result = route_review_failed(
        review_result=review_result,
        researcher_id="r-fail",
        role="market",
        feedback="证据不足",
        specific_issues=["来源不足", "缺少引用"],
        confidence_score=0.42,
        review_count=3,
        failure_context={"max_attempts": 5, "in_repair_mode": False},
        failure_handler=failure_handler,
        trace_emitter=trace_emitter,
    )

    assert result == "failure-command"
    assert handler_calls == [
        (
            review_result,
            {"max_attempts": 5, "in_repair_mode": False},
        )
    ]
    assert traces == [
        (
            "review_result",
            {"status": "fail", "confidence": 0.42, "review_count": 4},
        )
    ]


def test_route_review_fallback_passed_routes_to_compression() -> None:
    traces: list[tuple[str, dict]] = []

    def trace_emitter(researcher_id: str, role: str, phase: str, **payload):
        traces.append((phase, payload))

    result = route_review_fallback_passed(
        researcher_id="r-fallback-pass",
        role="market",
        confidence_score=0.75,
        review_count=1,
        trace_emitter=trace_emitter,
    )

    assert result.goto == "compress_research"
    assert result.update == {
        "last_review_decision": "pass",
        "review_count": 2,
        "in_repair_mode": False,
    }
    assert traces == [
        (
            "review_result",
            {"status": "pass_fallback", "confidence": 0.75, "review_count": 2},
        )
    ]


def test_route_review_fallback_failed_delegates_to_failure_handler() -> None:
    traces: list[tuple[str, dict]] = []
    handler_calls: list[tuple[object, dict]] = []
    review_result = object()

    def trace_emitter(researcher_id: str, role: str, phase: str, **payload):
        traces.append((phase, payload))

    def failure_handler(result: object, **context):
        handler_calls.append((result, context))
        return "fallback-failure-command"

    result = route_review_fallback_failed(
        review_result=review_result,
        researcher_id="r-fallback-fail",
        role="market",
        confidence_score=0.31,
        review_count=2,
        failure_context={"max_attempts": 3, "in_repair_mode": True},
        failure_handler=failure_handler,
        trace_emitter=trace_emitter,
    )

    assert result == "fallback-failure-command"
    assert handler_calls == [
        (
            review_result,
            {"max_attempts": 3, "in_repair_mode": True},
        )
    ]
    assert traces == [
        (
            "review_result",
            {"status": "fail_fallback", "confidence": 0.31, "review_count": 3},
        )
    ]


def test_route_review_error_compression_routes_to_compression() -> None:
    traces: list[tuple[str, dict]] = []

    def trace_emitter(researcher_id: str, role: str, phase: str, **payload):
        traces.append((phase, payload))

    result = route_review_error_compression(
        researcher_id="r-error",
        role="technical",
        review_count=4,
        trace_emitter=trace_emitter,
    )

    assert result.goto == "compress_research"
    assert result.update == {
        "last_review_decision": "fail",
        "review_feedback": "审查失败，进入压缩阶段",
        "review_count": 5,
        "in_repair_mode": False,
    }
    assert traces == [
        (
            "review_result",
            {"status": "error", "review_count": 5},
        )
    ]
