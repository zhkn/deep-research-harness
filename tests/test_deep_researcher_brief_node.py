"""Tests for the write_research_brief node fallback path."""

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from deep_researcher import write_research_brief


class _FakeBriefModel:
    def with_retry(self, **kwargs):
        return self

    async def ainvoke(self, messages):
        return AIMessage(
            content='{"research_brief":"请研究 agent harness 的定义、核心组成、搭建步骤与官方起步资料。"}'
        )


@pytest.mark.asyncio
async def test_write_research_brief_uses_plain_model_output_without_structured_output(
    monkeypatch,
) -> None:
    monkeypatch.setattr("deep_researcher.init_chat_model", lambda **kwargs: _FakeBriefModel())

    state = {"messages": [HumanMessage(content="agent harness是什么，怎么开始搭建")]}
    config = {
        "configurable": {
            "research_model": "openai:demo-model",
            "research_model_max_tokens": 512,
            "llm_request_timeout_seconds": 5,
            "llm_request_timeout_retries": 0,
            "max_structured_output_retries": 1,
            "max_concurrent_research_units": 3,
            "max_researcher_iterations": 2,
        }
    }

    result = await write_research_brief(state, config)

    assert result.goto == "research_supervisor"
    assert "agent harness" in result.update["research_brief"].lower()
    assert result.update["supervisor_messages"][1].content == result.update["research_brief"]
