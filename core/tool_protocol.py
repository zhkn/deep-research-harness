"""Tool-call parsing and model tool protocol helpers."""

import asyncio
import json
import logging
import re
from typing import Any, Dict, List, Optional

from langchain.chat_models import init_chat_model
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    MessageLikeRepresentation,
    filter_messages,
)
from langchain_core.tools import tool
from langchain_core.utils.json import parse_partial_json
from pydantic import BaseModel, Field

from core.model_clients import invoke_with_timeout_and_retries
from core.shared_utils import _extract_json_object_from_index

logger = logging.getLogger("DeepResearch")


def _normalize_tool_name(raw_name: str) -> str:
    """规范化工具名称，去除可能的前缀。

    Normalize tool name by removing known prefixes.
    """
    if not raw_name:
        return raw_name
    for prefix in ("functions.", "系统."):
        if raw_name.startswith(prefix):
            return raw_name[len(prefix) :]
    return raw_name


def parse_tool_calls_from_content(content: str) -> list[dict]:
    """从文本中解析工具调用，兼容多种退化格式。

    Parse tool calls from text content when native tool_calls are missing.
    """
    if not content or not isinstance(content, str):
        return []

    tool_calls: list[dict] = []

    marker = "<|tool_call_argument_begin|>"
    end_marker = "<|tool_call_end|>"
    idx = 0
    while True:
        start = content.find(marker, idx)
        if start == -1:
            break

        window_start = max(0, start - 80)
        window = content[window_start:start]
        name_match = re.search(r"([A-Za-z0-9_.]+)(?::(\d+))?\s*$", window)
        tool_name = _normalize_tool_name(
            name_match.group(1) if name_match else "unknown_tool"
        )

        json_start = start + len(marker)
        json_str, json_end = _extract_json_object_from_index(content, json_start)
        if not json_str:
            idx = start + len(marker)
            continue
        try:
            args = json.loads(json_str)
        except json.JSONDecodeError:
            idx = json_end or (start + len(marker))
            continue

        tool_calls.append(
            {
                "name": tool_name,
                "args": args,
                "id": f"parsed_{len(tool_calls) + 1}",
                "type": "tool_call",
            }
        )

        end_pos = content.find(end_marker, json_end or start)
        if end_pos == -1:
            idx = json_end or (start + len(marker))
        else:
            idx = end_pos + len(end_marker)

    if tool_calls:
        return tool_calls

    pattern = re.compile(
        r"(?P<name>(?:functions\.|系统\.)?[A-Za-z0-9_.]+)(?::\d+)?\s*\{",
        re.DOTALL,
    )
    for match in pattern.finditer(content):
        tool_name = _normalize_tool_name(match.group("name"))
        json_str, _ = _extract_json_object_from_index(content, match.start())
        if not json_str:
            continue
        try:
            args = json.loads(json_str)
        except json.JSONDecodeError:
            continue
        tool_calls.append(
            {
                "name": tool_name,
                "args": args,
                "id": f"parsed_{len(tool_calls) + 1}",
                "type": "tool_call",
            }
        )

    if tool_calls:
        return tool_calls

    def _extract_parenthesized_body(
        text: str, open_paren_idx: int
    ) -> tuple[Optional[str], Optional[int]]:
        depth = 0
        in_string = False
        string_char = ""
        escaped = False
        body_start = open_paren_idx + 1
        for index in range(open_paren_idx, len(text)):
            char = text[index]
            if escaped:
                escaped = False
                continue
            if in_string:
                if char == "\\":
                    escaped = True
                elif char == string_char:
                    in_string = False
                continue
            if char in {"'", '"'}:
                in_string = True
                string_char = char
                continue
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0:
                    return text[body_start:index], index + 1
        return None, None

    def _split_call_arguments(body: str) -> list[str]:
        parts: list[str] = []
        current: list[str] = []
        in_string = False
        string_char = ""
        escaped = False
        depth_round = 0
        depth_square = 0
        depth_curly = 0
        for char in body:
            if escaped:
                current.append(char)
                escaped = False
                continue
            if in_string:
                current.append(char)
                if char == "\\":
                    escaped = True
                elif char == string_char:
                    in_string = False
                continue
            if char in {"'", '"'}:
                current.append(char)
                in_string = True
                string_char = char
                continue
            if char == "(":
                depth_round += 1
            elif char == ")":
                depth_round = max(0, depth_round - 1)
            elif char == "[":
                depth_square += 1
            elif char == "]":
                depth_square = max(0, depth_square - 1)
            elif char == "{":
                depth_curly += 1
            elif char == "}":
                depth_curly = max(0, depth_curly - 1)
            if (
                char == ","
                and depth_round == 0
                and depth_square == 0
                and depth_curly == 0
            ):
                part = "".join(current).strip()
                if part:
                    parts.append(part)
                current = []
                continue
            current.append(char)
        tail = "".join(current).strip()
        if tail:
            parts.append(tail)
        return parts

    def _parse_scalar_arg(raw_value: str) -> Any:
        value = str(raw_value or "").strip()
        if not value:
            return ""
        if value[0] in {'"', "'"} and value[-1:] == value[0]:
            quote = value[0]
            inner = value[1:-1]
            try:
                return bytes(inner, "utf-8").decode("unicode_escape")
            except Exception:
                return inner.replace(f"\\{quote}", quote)
        lowered = value.lower()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
        if lowered == "null":
            return None
        try:
            if "." in value:
                return float(value)
            return int(value)
        except ValueError:
            return value

    fn_pattern = re.compile(r"(?P<name>(?:functions\.)?[A-Za-z_][A-Za-z0-9_]*)\s*\(")
    cursor = 0
    while True:
        match = fn_pattern.search(content, cursor)
        if not match:
            break
        tool_name = _normalize_tool_name(match.group("name"))
        body, end_idx = _extract_parenthesized_body(content, match.end() - 1)
        if body is None:
            cursor = match.end()
            continue
        args: dict[str, Any] = {}
        for item in _split_call_arguments(body):
            if "=" not in item:
                continue
            key, raw_value = item.split("=", 1)
            arg_key = str(key or "").strip()
            if not arg_key:
                continue
            args[arg_key] = _parse_scalar_arg(raw_value)
        tool_calls.append(
            {
                "name": tool_name,
                "args": args,
                "id": f"parsed_{len(tool_calls) + 1}",
                "type": "tool_call",
            }
        )
        cursor = end_idx or match.end()

    if tool_calls:
        return tool_calls

    xml_pattern = re.compile(
        r"<(?P<tool>[A-Za-z0-9_]+)>(?P<body>.*?)</(?P=tool)>",
        re.DOTALL,
    )
    for match in xml_pattern.finditer(content):
        tool_name = _normalize_tool_name(match.group("tool"))
        body = match.group("body")
        args: dict = {}
        for arg_match in re.finditer(
            r"<(?P<arg>[A-Za-z0-9_]+)>(?P<val>.*?)</(?P=arg)>",
            body,
            re.DOTALL,
        ):
            arg_name = arg_match.group("arg")
            arg_value = arg_match.group("val").strip()
            args[arg_name] = arg_value
        if args:
            tool_calls.append(
                {
                    "name": tool_name,
                    "args": args,
                    "id": f"parsed_{len(tool_calls) + 1}",
                    "type": "tool_call",
                }
            )

    return tool_calls


def normalize_search_tool_args(args: Any) -> Dict[str, Any]:
    """Normalize degraded search tool arguments into the expected queries list."""
    if args is None:
        return {"queries": []}
    if isinstance(args, str):
        return {"queries": [args]}
    if not isinstance(args, dict):
        return {"queries": [str(args)]}

    normalized = dict(args)
    raw_queries = normalized.get("queries")
    if raw_queries is None:
        for key in ("query", "input", "text", "content", "prompt"):
            value = normalized.get(key)
            if value is not None:
                raw_queries = value
                break

    if raw_queries is None:
        normalized["queries"] = []
        return normalized

    if isinstance(raw_queries, str):
        raw_queries = [raw_queries]
    elif not isinstance(raw_queries, list):
        raw_queries = [raw_queries]

    cleaned_queries: list[str] = []
    for item in raw_queries:
        value = str(item or "").strip()
        if not value:
            continue
        cleaned_queries.append(value)
        if len(cleaned_queries) >= 5:
            break

    normalized["queries"] = cleaned_queries
    normalized.pop("query", None)
    return normalized


def recover_tool_calls_from_invalid(invalid_tool_calls: list[Any]) -> list[dict]:
    """从 invalid_tool_calls 中恢复工具调用。

    Recover tool calls from invalid_tool_calls by repairing malformed JSON args.
    """
    if not invalid_tool_calls:
        return []

    recovered: list[dict] = []
    for idx, call in enumerate(invalid_tool_calls, start=1):
        if isinstance(call, dict):
            raw_name = call.get("name") or ""
            raw_args = call.get("args") or call.get("arguments")
            raw_id = call.get("id")
        else:
            raw_name = getattr(call, "name", "") or ""
            raw_args = getattr(call, "args", None)
            raw_id = getattr(call, "id", None)

        tool_name = _normalize_tool_name(raw_name)
        args: dict[str, Any]
        if isinstance(raw_args, dict):
            args = raw_args
        elif raw_args is None:
            args = {}
        elif isinstance(raw_args, str):
            try:
                parsed = parse_partial_json(raw_args, strict=False)
            except Exception:
                parsed = None
            if isinstance(parsed, dict):
                args = parsed
            elif parsed is None:
                args = {"input": raw_args}
            else:
                args = {"input": parsed}
        else:
            args = {"input": raw_args}

        recovered.append(
            {
                "name": tool_name,
                "args": args,
                "id": raw_id or f"recovered_{idx}",
                "type": "tool_call",
            }
        )

    return recovered


class ExtractedToolCall(BaseModel):
    """模型抽取的工具调用项。

    Tool call item extracted by LLM.
    """

    name: str = Field(description="Tool name")
    args: Dict[str, Any] = Field(default_factory=dict, description="Tool arguments")


class ExtractedToolCalls(BaseModel):
    """模型抽取的工具调用集合。

    Tool call collection extracted by LLM.
    """

    tool_calls: List[ExtractedToolCall] = Field(default_factory=list)


def _coerce_tool_args(args: Any) -> Dict[str, Any]:
    if isinstance(args, dict):
        return args
    if args is None:
        return {}
    if isinstance(args, str):
        try:
            parsed = json.loads(args)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return {"input": args}
    return {"input": str(args)}


async def extract_tool_calls_with_llm(
    content: str,
    allowed_tools: set[str],
    model_name: str,
    api_key: str,
    max_retries: int,
    timeout_seconds: int,
) -> list[dict]:
    """使用 LLM 从文本中抽取工具调用。

    Extract tool calls from free-form content using an LLM.
    """
    if not content or not allowed_tools:
        return []

    allowed_list = ", ".join(sorted(allowed_tools))
    extraction_prompt = f"""你将获得一段模型输出文本，里面可能包含工具调用的文本格式（非真正的 tool_calls）。
你的任务是抽取其中的工具调用，转换为 JSON，并严格遵循工具白名单。

允许的工具名：
{allowed_list}

输出必须是一个 JSON 对象，格式如下：
{{
  "tool_calls": [
    {{"name": "ToolName", "args": {{...}}}}
  ]
}}

规则：
1. 只输出 JSON，不要添加任何说明文字或代码块。
2. 如果无法抽取任何有效工具调用，返回 {{"tool_calls": []}}。
3. 工具名必须来自白名单，否则忽略该调用。

<Content>
{content}
</Content>
"""

    extract_model = (
        init_chat_model(
            model=model_name,
            max_tokens=512,
            api_key=api_key,
            tags=["langsmith:nostream"],
            streaming=False,
        )
        .with_structured_output(ExtractedToolCalls)
        .with_retry(stop_after_attempt=max_retries)
    )

    try:
        result = await invoke_with_timeout_and_retries(
            lambda: extract_model.ainvoke([HumanMessage(content=extraction_prompt)]),
            timeout_seconds=timeout_seconds,
            max_retries=0,
            log_label="工具调用抽取模型",
        )
    except asyncio.TimeoutError:
        logger.warning("工具调用抽取模型超时，放弃抽取")
        return []
    except Exception as e:
        logger.warning(f"工具调用抽取模型失败: {e}")
        return []

    extracted_calls: list[dict] = []
    for item in result.tool_calls:
        tool_name = _normalize_tool_name(item.name)
        if tool_name not in allowed_tools:
            continue
        extracted_calls.append(
            {
                "name": tool_name,
                "args": _coerce_tool_args(item.args),
                "id": f"llm_extracted_{len(extracted_calls) + 1}",
                "type": "tool_call",
            }
        )

    return extracted_calls


@tool(description="Strategic reflection tool for research planning")
def think_tool(reflection: str) -> str:
    """Tool for strategic reflection on research progress and decision-making.

    Use this tool after each search to analyze results and plan next steps systematically.
    This creates a deliberate pause in the research workflow for quality decision-making.

    When to use:
    - After receiving search results: What key information did I find?
    - Before deciding next steps: Do I have enough to answer comprehensively?
    - When assessing research gaps: What specific information am I still missing?
    - Before concluding research: Can I provide a complete answer now?

    Reflection should address:
    1. Analysis of current findings - What concrete information have I gathered?
    2. Gap assessment - What crucial information is still missing?
    3. Quality evaluation - Do I have sufficient evidence/examples for a good answer?
    4. Strategic decision - Should I continue searching or provide my answer?

    Args:
        reflection: Your detailed reflection on research progress, findings, gaps, and next steps

    Returns:
        Confirmation that reflection was recorded for decision-making
    """
    return f"Reflection recorded: {reflection}"


def normalize_think_tool_args(args: Any) -> Dict[str, str]:
    """规范 think_tool 参数，确保包含 reflection 字段。

    Normalize think_tool arguments to ensure the reflection field is present.
    """
    if args is None:
        return {"reflection": ""}
    if isinstance(args, dict):
        if args.get("reflection") is not None:
            return {"reflection": str(args.get("reflection"))}
        for key in ("thought", "input", "content", "text"):
            if args.get(key) is not None:
                return {"reflection": str(args.get(key))}
        if args:
            first_value = next(iter(args.values()))
            return {"reflection": str(first_value)}
        return {"reflection": ""}
    return {"reflection": str(args)}


def get_notes_from_tool_calls(messages: list[MessageLikeRepresentation]):
    """Extract notes from tool call messages."""
    return [
        tool_msg.content for tool_msg in filter_messages(messages, include_types="tool")
    ]


##########################
# Model Provider Native Websearch Utils
##########################


def anthropic_websearch_called(response):
    """Detect if Anthropic's native web search was used in the response.

    Args:
        response: The response object from Anthropic's API

    Returns:
        True if web search was called, False otherwise
    """
    try:
        # Navigate through the response metadata structure
        usage = response.response_metadata.get("usage")
        if not usage:
            return False

        # Check for server-side tool usage information
        server_tool_use = usage.get("server_tool_use")
        if not server_tool_use:
            return False

        # Look for web search request count
        web_search_requests = server_tool_use.get("web_search_requests")
        if web_search_requests is None:
            return False

        # Return True if any web search requests were made
        return web_search_requests > 0

    except (AttributeError, TypeError):
        # Handle cases where response structure is unexpected
        return False


def openai_websearch_called(response):
    """Detect if OpenAI's web search functionality was used in the response.

    Args:
        response: The response object from OpenAI's API

    Returns:
        True if web search was called, False otherwise
    """
    # Check for tool outputs in the response metadata
    tool_outputs = response.additional_kwargs.get("tool_outputs")
    if not tool_outputs:
        return False

    # Look for web search calls in the tool outputs
    for tool_output in tool_outputs:
        if tool_output.get("type") == "web_search_call":
            return True

    return False


def remove_up_to_last_ai_message(
    messages: list[MessageLikeRepresentation],
) -> list[MessageLikeRepresentation]:
    """Truncate message history by removing up to the last AI message.

    This is useful for handling token limit exceeded errors by removing recent context.

    Args:
        messages: List of message objects to truncate

    Returns:
        Truncated message list up to (but not including) the last AI message
    """
    # Search backwards through messages to find the last AI message
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], AIMessage):
            # Return everything up to (but not including) the last AI message
            return messages[:i]

    # No AI messages found, return original list
    return messages


__all__ = [
    "_normalize_tool_name",
    "anthropic_websearch_called",
    "extract_tool_calls_with_llm",
    "get_notes_from_tool_calls",
    "normalize_search_tool_args",
    "normalize_think_tool_args",
    "openai_websearch_called",
    "parse_tool_calls_from_content",
    "recover_tool_calls_from_invalid",
    "remove_up_to_last_ai_message",
    "think_tool",
]
