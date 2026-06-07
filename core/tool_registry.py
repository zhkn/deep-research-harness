"""Tool registry assembly for research agents."""

import logging
from typing import Any

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from core.configuration import Configuration, SearchAPI
from core.mcp_clients import load_mcp_tools
from core.search_clients import get_search_tool
from core.shared_utils import get_config_value
from core.state import ResearchComplete
from core.tool_protocol import think_tool

logger = logging.getLogger("DeepResearch")


async def get_all_tools(config: RunnableConfig) -> list[Any]:
    """Assemble complete toolkit including research, search, and MCP tools.

    Args:
        config: Runtime configuration specifying search API and MCP settings.

    Returns:
        List of all configured and available tools for research operations.
    """
    tools: list[Any] = [tool(ResearchComplete), think_tool]

    configurable = Configuration.from_runnable_config(config)
    search_api = SearchAPI(get_config_value(configurable.search_api))
    search_tools = await get_search_tool(search_api)
    tools.extend(search_tools)
    logger.info("🔍 [Tools] Added search tools, count=%s", len(search_tools))

    existing_tool_names = {
        item.name if hasattr(item, "name") else item.get("name", "web_search")
        for item in tools
    }

    mcp_tools = await load_mcp_tools(config, existing_tool_names)
    tools.extend(mcp_tools)

    return tools


__all__ = ["get_all_tools"]
