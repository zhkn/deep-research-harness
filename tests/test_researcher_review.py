"""Tests for researcher review prompt helpers."""

from __future__ import annotations

from langchain_core.messages import AIMessage, ToolMessage

from core.configuration import Configuration
from modules.researcher_review import (
    ResearchReviewDecision,
    build_review_failure_context,
    build_review_messages,
    build_review_model_config,
    build_structured_review_model,
    parse_review_decision_from_fallback_response,
)


class DummyRetryModel:
    def __init__(self, schema: type) -> None:
        self.schema = schema
        self.retry_attempts: int | None = None
        self.config: dict | None = None

    def with_retry(self, *, stop_after_attempt: int):
        self.retry_attempts = stop_after_attempt
        return self

    def with_config(self, config: dict):
        self.config = config
        return self


class DummyConfigurableModel:
    def __init__(self) -> None:
        self.structured_model: DummyRetryModel | None = None

    def with_structured_output(self, schema: type):
        self.structured_model = DummyRetryModel(schema)
        return self.structured_model


class DummyContentResponse:
    def __init__(self, content: str) -> None:
        self.content = content


def test_build_review_messages_sanitizes_context_and_adds_quality_metrics() -> None:
    messages = [
        ToolMessage(
            content="strategy only",
            name="think_tool",
            tool_call_id="think-1",
        ),
        ToolMessage(
            content="Official 2026 result from https://example.com/report functions.fake_call",
            name="web_search",
            tool_call_id="search-1",
        ),
        AIMessage(content="现状、驱动、风险、建议都有覆盖。"),
    ]

    review_messages, source_count, dimension_count = build_review_messages(
        researcher_messages=messages,
        research_topic="AI infrastructure market",
        researcher_id="r-1",
        review_count=1,
        max_attempts=3,
    )

    assert source_count == 1
    assert dimension_count >= 4
    assert "研究主题：AI infrastructure market" in review_messages[0].content
    assert "strategy only" not in review_messages[1].content
    assert "[TOOL_CALL]" in review_messages[1].content
    assert "independent_sources_count: 1" in review_messages[1].content
    assert "estimated_dimension_coverage:" in review_messages[1].content


def test_build_structured_review_model_uses_review_schema_and_runtime_config(
    monkeypatch,
) -> None:
    monkeypatch.setenv("GET_API_KEYS_FROM_CONFIG", "true")
    configurable = Configuration(
        research_model="openai:gpt-test",
        research_model_max_tokens=321,
        max_structured_output_retries=4,
    )
    config = {"configurable": {"apiKeys": {"OPENAI_API_KEY": "test-key"}}}
    base_model = DummyConfigurableModel()

    review_model = build_structured_review_model(
        configurable_model=base_model,
        configurable=configurable,
        config=config,
    )

    assert review_model.schema is ResearchReviewDecision
    assert review_model.retry_attempts == 4
    assert review_model.config == {
        "model": "openai:gpt-test",
        "max_tokens": 321,
        "api_key": "test-key",
        "tags": ["langsmith:nostream"],
        "streaming": False,
        "temperature": 0.1,
    }
    assert build_review_model_config(configurable, config)["api_key"] == "test-key"


def test_build_review_failure_context_preserves_routing_inputs() -> None:
    configurable = Configuration(preserve_failed_research=True)

    context = build_review_failure_context(
        review_count=2,
        max_attempts=5,
        in_repair_mode=True,
        main_budget_exhausted=False,
        repair_tool_calls_used=1,
        max_repair_tool_calls=3,
        configurable=configurable,
        researcher_id="r-7",
    )

    assert context == {
        "review_count": 2,
        "max_attempts": 5,
        "in_repair_mode": True,
        "main_budget_exhausted": False,
        "repair_tool_calls_used": 1,
        "max_repair_tool_calls": 3,
        "preserve_failed_research": True,
        "researcher_id": "r-7",
    }


def test_parse_review_decision_from_fallback_response_accepts_string_json() -> None:
    result = parse_review_decision_from_fallback_response(
        'prefix {"passes_quality_check": false, "has_hallucination": true, '
        '"is_sufficient": false, "confidence_score": 0.32, '
        '"feedback": "needs more evidence", "specific_issues": ["weak sourcing"]}'
    )

    assert result == ResearchReviewDecision(
        passes_quality_check=False,
        has_hallucination=True,
        is_sufficient=False,
        confidence_score=0.32,
        feedback="needs more evidence",
        specific_issues=["weak sourcing"],
    )


def test_parse_review_decision_from_fallback_response_accepts_content_attribute() -> None:
    result = parse_review_decision_from_fallback_response(
        DummyContentResponse(
            '{"passes_quality_check": true, "confidence_score": 0.86, '
            '"feedback": "ok", "specific_issues": []}'
        )
    )

    assert result == ResearchReviewDecision(
        passes_quality_check=True,
        has_hallucination=False,
        is_sufficient=True,
        confidence_score=0.86,
        feedback="ok",
        specific_issues=[],
    )


def test_parse_review_decision_from_fallback_response_returns_none_without_json() -> None:
    assert parse_review_decision_from_fallback_response("not json") is None
