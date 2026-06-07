"""Tests for researcher model response repair helpers."""

from __future__ import annotations

from langchain_core.messages import AIMessage

from modules.researcher_response import (
    allowed_tool_names,
    ensure_researcher_tool_calls,
)


class DummyTool:
    def __init__(self, name: str) -> None:
        self.name = name


def test_allowed_tool_names_supports_objects_and_dicts() -> None:
    assert allowed_tool_names([DummyTool("web_search"), {"name": "think_tool"}]) == {
        "web_search",
        "think_tool",
    }


async def _unused_extractor(**kwargs):
    raise AssertionError("extractor should not be called")


async def test_ensure_researcher_tool_calls_parses_text_tool_call() -> None:
    response = AIMessage(
        content='functions.web_search(query="solid state battery")',
    )

    repaired = await ensure_researcher_tool_calls(
        response=response,
        tools=[DummyTool("web_search")],
        model_name="openai:gpt-test",
        api_key="test-key",
        max_retries=1,
        timeout_seconds=10,
        extractor=_unused_extractor,
    )

    assert repaired.tool_calls
    assert repaired.tool_calls[0]["name"] == "web_search"
    assert repaired.tool_calls[0]["args"]["query"] == "solid state battery"


async def test_ensure_researcher_tool_calls_uses_llm_extractor_when_text_parse_fails() -> None:
    async def fake_extractor(**kwargs):
        assert kwargs["allowed_tools"] == {"web_search"}
        return [
            {
                "name": "web_search",
                "args": {"query": "AI infra"},
                "id": "llm-1",
                "type": "tool_call",
            },
            {
                "name": "unknown_tool",
                "args": {},
                "id": "llm-2",
                "type": "tool_call",
            },
        ]

    response = AIMessage(content="请搜索 AI infra")

    repaired = await ensure_researcher_tool_calls(
        response=response,
        tools=[DummyTool("web_search")],
        model_name="openai:gpt-test",
        api_key="test-key",
        max_retries=1,
        timeout_seconds=10,
        extractor=fake_extractor,
    )

    assert [call["name"] for call in repaired.tool_calls] == ["web_search"]


async def test_ensure_researcher_tool_calls_recovers_invalid_tool_calls() -> None:
    async def empty_extractor(**kwargs):
        return []

    response = AIMessage(content="bad tool call")
    response.invalid_tool_calls = [
        {
            "name": "functions.web_search",
            "args": '{"query": "battery"',
            "id": "invalid-1",
        },
        {
            "name": "unknown_tool",
            "args": "{}",
            "id": "invalid-2",
        },
    ]

    repaired = await ensure_researcher_tool_calls(
        response=response,
        tools=[DummyTool("web_search")],
        model_name="openai:gpt-test",
        api_key="test-key",
        max_retries=1,
        timeout_seconds=10,
        extractor=empty_extractor,
    )

    assert len(repaired.tool_calls) == 1
    assert repaired.tool_calls[0]["name"] == "web_search"
    assert repaired.tool_calls[0]["args"]["query"] == "battery"
