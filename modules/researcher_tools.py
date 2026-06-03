"""Researcher tool selection and safe execution helpers."""

import asyncio
import logging
from typing import Any

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool

from core.configuration import Configuration
from core.model_clients import invoke_with_timeout_and_retries
from core.tool_protocol import normalize_search_tool_args

logger = logging.getLogger("DeepResearch")


def _tool_display_name(tool: Any) -> str:
    """获取工具的名称。

    Get the tool name from tool objects or dicts.
    """
    if hasattr(tool, "name"):
        return getattr(tool, "name", "")
    if isinstance(tool, dict):
        name = tool.get("name", "")
        if name:
            return name
        return tool.get("type", "")
    return ""


def _is_search_tool(tool: Any) -> bool:
    """判断工具是否为搜索工具（统一白名单口径）。"""
    name = _tool_display_name(tool)
    if name in {
        "enhanced_search",
        "tavily_search",
        "web_search",
        "web_search_preview",
        "web_search_20250305",
    }:
        return True
    metadata = getattr(tool, "metadata", {}) or {}
    return metadata.get("type") == "search"


def filter_tools_for_role(
    tools: list[Any],
    role: str,
) -> list[Any]:
    """根据研究员角色过滤可用工具（统一白名单）。

    Filter available tools based on researcher role with a unified whitelist.
    """
    allowed_names = {"think_tool", "ResearchComplete"}
    search_names = {
        _tool_display_name(tool)
        for tool in tools
        if _is_search_tool(tool) and _tool_display_name(tool)
    }
    allowed_names.update(search_names)
    return [tool for tool in tools if _tool_display_name(tool) in allowed_names]


def build_available_tools_block(
    tools: list[Any],
) -> str:
    """构建研究员提示中的可用工具描述。

    Build the available tools block for the researcher prompt.
    """
    descriptions = {
        "tavily_search": "网络搜索工具，用于获取公开资料与证据。",
        "web_search": "网络搜索工具，用于获取公开资料与证据。",
        "web_search_preview": "网络搜索工具，用于获取公开资料与证据。",
        "web_search_20250305": "网络搜索工具，用于获取公开资料与证据。",
        "think_tool": "研究反思与策略规划工具，仅在需要调整检索策略或决定降级时调用。",
        "ResearchComplete": "研究完成信号，用于结束当前研究任务。",
    }
    lines = [
        "你当前可用工具如下（仅可调用此列表中的工具）：",
    ]
    for tool in tools:
        name = _tool_display_name(tool)
        if not name:
            continue
        description = descriptions.get(name, "MCP/自定义工具，用于补充专业信息。")
        lines.append(f"- **{name}**：{description}")

    return "\n".join(lines)


async def execute_tool_safely(
    tool: BaseTool, args: dict, config: RunnableConfig
) -> Any:
    """安全执行工具，包含超时与重试。

    Safe tool execution with timeout and retry handling.
    """
    configurable = Configuration.from_runnable_config(config)
    tool_name = getattr(tool, "name", "tool")
    tool_metadata = getattr(tool, "metadata", {}) or {}
    if tool_name == "tavily_search":
        args = normalize_search_tool_args(args)
    timeout_seconds = configurable.tool_call_timeout_seconds
    if tool_metadata.get("type") == "search" or tool_name in {
        "tavily_search",
        "web_search",
    }:
        timeout_seconds = configurable.search_tool_timeout_seconds

    try:
        logger.debug(f"执行工具 {tool_name}，参数: {str(args)}...")
        return await invoke_with_timeout_and_retries(
            lambda: tool.ainvoke(args, config),
            timeout_seconds=timeout_seconds,
            max_retries=configurable.tool_call_timeout_retries,
            log_label=f"工具 {tool_name}",
        )
    except asyncio.TimeoutError:
        error_msg = (
            f"工具 {tool_name} 调用超时（{timeout_seconds}秒），"
            "已超过最大重试次数"
        )
        logger.error(error_msg)
        return error_msg
    except Exception as e:
        logger.error(f"工具 {tool_name} 执行失败: {e}")
        return f"工具 {tool_name} 执行失败: {e}"


__all__ = [
    "_tool_display_name",
    "build_available_tools_block",
    "execute_tool_safely",
    "filter_tools_for_role",
]
