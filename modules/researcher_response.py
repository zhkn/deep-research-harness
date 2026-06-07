"""Researcher model response repair helpers."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.messages import AIMessage

from core.tool_protocol import (
    extract_tool_calls_with_llm,
    parse_tool_calls_from_content,
    recover_tool_calls_from_invalid,
)

logger = logging.getLogger("DeepResearch")
ToolCallExtractor = Callable[..., Awaitable[list[dict[str, Any]]]]


def allowed_tool_names(tools: list[Any]) -> set[str]:
    """Return the names of tools allowed for the researcher.

    返回研究员当前允许调用的工具名集合。
    """

    names: set[str] = set()
    for tool in tools:
        if hasattr(tool, "name"):
            name = str(getattr(tool, "name") or "").strip()
        elif isinstance(tool, dict):
            name = str(tool.get("name") or "").strip()
        else:
            name = ""
        if name:
            names.add(name)
    return names


def _filter_allowed_tool_calls(
    tool_calls: list[dict[str, Any]],
    allowed_names: set[str],
) -> list[dict[str, Any]]:
    return [call for call in tool_calls if call.get("name") in allowed_names]


def _with_tool_calls(response: AIMessage, tool_calls: list[dict[str, Any]]) -> AIMessage:
    return AIMessage(
        content=response.content,
        tool_calls=tool_calls,
        additional_kwargs=response.additional_kwargs,
        response_metadata=response.response_metadata,
        id=response.id,
    )


async def ensure_researcher_tool_calls(
    *,
    response: AIMessage,
    tools: list[Any],
    model_name: str,
    api_key: str | None,
    max_retries: int,
    timeout_seconds: int,
    extractor: ToolCallExtractor = extract_tool_calls_with_llm,
    researcher_id: str = "N/A",
    response_logger: logging.Logger | None = None,
) -> AIMessage:
    """Repair degraded researcher model output into native tool calls when possible.

    在模型未返回原生 tool_calls 时，尝试从文本或 invalid_tool_calls 中恢复工具调用。
    """

    if response.tool_calls:
        return response

    active_logger = response_logger or logger
    allowed_names = allowed_tool_names(tools)
    if isinstance(response.content, str):
        parsed_tool_calls = _filter_allowed_tool_calls(
            parse_tool_calls_from_content(response.content),
            allowed_names,
        )
        if not parsed_tool_calls:
            parsed_tool_calls = _filter_allowed_tool_calls(
                await extractor(
                    content=response.content,
                    allowed_tools=allowed_names,
                    model_name=model_name,
                    api_key=api_key,
                    max_retries=max_retries,
                    timeout_seconds=timeout_seconds,
                ),
                allowed_names,
            )

        if parsed_tool_calls:
            active_logger.warning(
                "researcher[%s] 未返回 tool_calls，已从文本抽取到 %d 个工具调用",
                researcher_id,
                len(parsed_tool_calls),
            )
            return _with_tool_calls(response, parsed_tool_calls)

    invalid_tool_calls = getattr(response, "invalid_tool_calls", None)
    if invalid_tool_calls:
        recovered_calls = _filter_allowed_tool_calls(
            recover_tool_calls_from_invalid(invalid_tool_calls),
            allowed_names,
        )
        if recovered_calls:
            active_logger.warning(
                "researcher[%s] 从 invalid_tool_calls 中恢复了 %d 个工具调用",
                researcher_id,
                len(recovered_calls),
            )
            return _with_tool_calls(response, recovered_calls)

    return response
