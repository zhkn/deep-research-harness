"""Tests for tool registry assembly."""

from __future__ import annotations

import pytest

from core.configuration import SearchAPI


class NamedTool:
    def __init__(self, name: str) -> None:
        self.name = name


@pytest.mark.asyncio
async def test_get_all_tools_combines_core_search_and_mcp_tools(monkeypatch) -> None:
    from core import tool_registry

    captured_existing_tool_names: set[str] | None = None

    async def fake_get_search_tool(search_api: SearchAPI):
        assert search_api == SearchAPI.NONE
        return [NamedTool("web_search")]

    async def fake_load_mcp_tools(config, existing_tool_names):
        nonlocal captured_existing_tool_names
        captured_existing_tool_names = set(existing_tool_names)
        return [NamedTool("mcp_tool")]

    monkeypatch.setattr(tool_registry, "get_search_tool", fake_get_search_tool)
    monkeypatch.setattr(tool_registry, "load_mcp_tools", fake_load_mcp_tools)

    tools = await tool_registry.get_all_tools(
        {"configurable": {"search_api": SearchAPI.NONE.value}}
    )

    tool_names = [getattr(item, "name", None) for item in tools]
    assert "ResearchComplete" in tool_names
    assert "think_tool" in tool_names
    assert "web_search" in tool_names
    assert "mcp_tool" in tool_names
    assert captured_existing_tool_names is not None
    assert {"ResearchComplete", "think_tool", "web_search"}.issubset(
        captured_existing_tool_names
    )
