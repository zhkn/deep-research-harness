"""Tests for researcher prompt and model assembly helpers."""

from __future__ import annotations

from langchain_core.messages import AIMessage

from core.configuration import Configuration
from modules.researcher_prompting import (
    build_research_model,
    build_research_model_config,
    build_researcher_initial_messages,
    build_researcher_prompt,
    build_role_completion_guidance,
)


class DummyTool:
    def __init__(self, name: str, description: str = "") -> None:
        self.name = name
        self.description = description


class DummyBoundModel:
    def __init__(self, tools: list[DummyTool], parallel_tool_calls: bool, tool_choice: str):
        self.tools = tools
        self.parallel_tool_calls = parallel_tool_calls
        self.tool_choice = tool_choice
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
        self.bound_model: DummyBoundModel | None = None

    def bind_tools(
        self,
        tools: list[DummyTool],
        *,
        parallel_tool_calls: bool,
        tool_choice: str,
    ) -> DummyBoundModel:
        self.bound_model = DummyBoundModel(tools, parallel_tool_calls, tool_choice)
        return self.bound_model


def test_build_researcher_prompt_adds_planning_and_quality_constraints() -> None:
    configurable = Configuration(mcp_prompt="MCP extra guidance")
    prompt = build_researcher_prompt(
        configurable=configurable,
        tools=[DummyTool("web_search", "Search the web")],
        research_topic="固态电池产业链机会",
        role="market",
        current_year=2026,
    )

    assert "MCP extra guidance" in prompt
    assert "web_search" in prompt
    assert "固态电池产业链机会" in prompt
    assert "今天的日期" in prompt
    assert "<Quality Constraints>" in prompt
    assert "至少4个关键分析维度" in prompt


def test_build_researcher_initial_messages_prepends_system_guidance() -> None:
    existing_message = AIMessage(content="previous result")

    messages = build_researcher_initial_messages(
        researcher_prompt="research prompt",
        role_completion_guidance=build_role_completion_guidance(),
        researcher_messages=[existing_message],
    )

    assert len(messages) == 3
    assert messages[0].content == "research prompt"
    assert "ResearchComplete" in messages[1].content
    assert messages[2] is existing_message


def test_build_research_model_uses_runtime_config_and_binds_tools(monkeypatch) -> None:
    monkeypatch.setenv("GET_API_KEYS_FROM_CONFIG", "true")
    configurable = Configuration(
        research_model="openai:gpt-test",
        research_model_max_tokens=777,
        max_structured_output_retries=3,
    )
    config = {"configurable": {"apiKeys": {"OPENAI_API_KEY": "test-key"}}}
    tools = [DummyTool("web_search")]
    base_model = DummyConfigurableModel()

    research_model = build_research_model(
        configurable_model=base_model,
        tools=tools,
        configurable=configurable,
        config=config,
    )

    assert research_model is base_model.bound_model
    assert research_model.tools == tools
    assert research_model.parallel_tool_calls is True
    assert research_model.tool_choice == "any"
    assert research_model.retry_attempts == 3
    assert research_model.config == {
        "model": "openai:gpt-test",
        "max_tokens": 777,
        "api_key": "test-key",
        "tags": ["langsmith:nostream"],
        "streaming": False,
        "temperature": 0.1,
        "top_p": 1,
    }
    assert build_research_model_config(configurable, config)["api_key"] == "test-key"
