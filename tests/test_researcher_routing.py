"""Tests for researcher routing helpers."""

from __future__ import annotations

from langchain_core.messages import AIMessage, SystemMessage

from modules.researcher_routing import (
    route_completed_research_handoff,
    route_model_timeout_handoff,
    route_missing_tool_calls,
    route_repair_budget_exhausted,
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
