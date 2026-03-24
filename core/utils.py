"""Utility functions and helpers for the Deep Research agent."""

import asyncio
import json
import logging
import os
import re
import unicodedata
import warnings
from itertools import count
from threading import Lock
from datetime import datetime, timedelta, timezone
from typing import Annotated, Any, Awaitable, Callable, Dict, List, Literal, Optional, TypeVar, Union
import logging
import sys
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from autobots_client import AutoBotsClientConfig, run_workflow_and_wait
except ImportError:
    @dataclass
    class AutoBotsClientConfig:  # type: ignore[override]
        """Fallback placeholder when autobots_client is not installed."""

        base_url: str
        agent_id: str
        token: str
        timeout: int = 300
        poll_interval: float = 0.2

    async def run_workflow_and_wait(*args, **kwargs):  # type: ignore[override]
        raise RuntimeError(
            "autobots_client is not installed. Install the dependency before using AutoBots upload."
        )
import tiktoken
from pydantic import BaseModel, Field

logger = logging.getLogger("DeepResearch")
logger.setLevel(logging.DEBUG)
logger.propagate = False

if logger.hasHandlers():
    logger.handlers.clear()

log_dir = os.getenv(
    "LOG_DIR", os.path.join(os.path.dirname(os.path.dirname(__file__)), "logs")
)
os.makedirs(log_dir, exist_ok=True)

file_handler = logging.FileHandler(
    os.path.join(log_dir, "deep_research_debug.log"), encoding="utf-8", mode="a"
)
file_handler.setFormatter(
    logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
)
logger.addHandler(file_handler)

console_handler = logging.StreamHandler(sys.stdout)
console_handler.setFormatter(
    logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
)
logger.addHandler(console_handler)


import aiohttp
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    MessageLikeRepresentation,
    filter_messages,
)
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import (
    BaseTool,
    StructuredTool,
    ToolException,
    tool,
)
from langchain_core.utils.json import parse_partial_json

# MCP support - optional imports (requires Python >= 3.10)
try:
    from langchain_mcp_adapters.client import MultiServerMCPClient
except ImportError:
    MultiServerMCPClient = None
from langgraph.config import get_store

# MCP support - optional import (requires Python >= 3.10)
try:
    from mcp import McpError
except ImportError:
    # Define fallback McpError if mcp package is not installed
    McpError = None
from tavily import AsyncTavilyClient

from core.configuration import Configuration, SearchAPI
from core.state import ResearchComplete, Summary
from prompts.templates import summarize_webpage_prompt
from tools.search import jdcloud_search_async, is_jdcloud_search_api


T = TypeVar("T")
_TAVILY_KEY_ROTATION_COUNTER = count()
_TAVILY_KEY_ROTATION_LOCK = Lock()


def safe_ratio(numerator: Union[float, int], denominator: Union[float, int]) -> float:
    """Return a defensive ratio without raising on empty/invalid denominators."""
    try:
        denominator_value = float(denominator)
        if denominator_value == 0:
            return 0.0
        return float(numerator) / denominator_value
    except Exception:
        return 0.0


def normalize_mode_name(value: Any) -> str:
    """Normalize delivery/report mode names into stable lowercase tokens."""
    text = str(value or "").strip().lower()
    aliases = {
        "standard": "standard_report",
        "standardreport": "standard_report",
        "bounded": "bounded_report",
        "boundedreport": "bounded_report",
        "evidence_gap": "bounded_report",
        "gap": "bounded_report",
    }
    return aliases.get(text.replace(" ", "").replace("-", "_"), text)


def coerce_optional_dict(value: Any) -> dict[str, Any]:
    """Return the input when it is a dict, otherwise a safe empty dict."""
    return value if isinstance(value, dict) else {}


def _summarize_exception_message(error: Exception, max_length: int = 240) -> str:
    """Build a compact single-line error summary for logs."""
    message = str(error or "").strip().replace("\n", " ")
    if len(message) <= max_length:
        return message
    return message[: max_length - 3] + "..."


def describe_exception_for_logs(error: Exception, max_length: int = 500) -> str:
    """Build a richer log message including provider HTTP metadata when available."""
    parts = [f"{type(error).__name__}: {_summarize_exception_message(error, max_length=max_length)}"]

    status_code = getattr(error, "status_code", None)
    if status_code:
        parts.append(f"status={status_code}")

    request = getattr(error, "request", None)
    method = getattr(request, "method", None)
    url = getattr(request, "url", None)
    if method or url:
        parts.append(f"request={method or 'UNKNOWN'} {url}")

    response = getattr(error, "response", None)
    response_url = getattr(response, "url", None)
    if response_url and str(response_url) != str(url):
        parts.append(f"response_url={response_url}")

    body = getattr(error, "body", None)
    if body:
        body_text = str(body).replace("\n", " ")
        if len(body_text) > 160:
            body_text = body_text[:157] + "..."
        parts.append(f"body={body_text}")

    return " | ".join(parts)


def is_transient_model_error(error: Exception) -> bool:
    """Detect provider-side transient failures that merit a retry."""
    message = _summarize_exception_message(error, max_length=500).lower()
    markers = (
        "decode server is overloaded",
        "server is overloaded",
        "temporarily unavailable",
        "upstream request timeout",
        "try again later",
        "failed_response",
        "模型服务返回异常信息，无法处理",
    )
    return any(marker in message for marker in markers)


def is_output_length_error(error: Exception) -> bool:
    """Detect structured-output truncation caused by completion limits."""
    message = _summarize_exception_message(error, max_length=500).lower()
    markers = (
        "length limit was reached",
        "maximum context length",
        "max tokens",
        "token limit",
    )
    return any(marker in message for marker in markers)


async def invoke_with_timeout_and_retries(
    call_factory: Callable[[], Awaitable[T]],
    timeout_seconds: int,
    max_retries: int,
    log_label: str,
) -> T:
    """带超时与重试的异步调用包装。

    Async invocation wrapper with timeout and retry support.
    """
    attempt = 0
    while True:
        try:
            if timeout_seconds and timeout_seconds > 0:
                return await asyncio.wait_for(
                    call_factory(), timeout=timeout_seconds
                )
            return await call_factory()
        except asyncio.TimeoutError:
            attempt += 1
            if attempt > max_retries:
                logger.error(f"{log_label} 调用超时，已达最大重试次数")
                raise
            logger.warning(
                f"{log_label} 调用超时，准备重试 ({attempt}/{max_retries})"
            )
        except Exception as error:
            if not is_transient_model_error(error):
                raise
            attempt += 1
            if attempt > max_retries:
                logger.error(
                    f"{log_label} 临时模型错误，已达最大重试次数: "
                    f"{_summarize_exception_message(error)}"
                )
                raise
            backoff_seconds = min(8, 2 ** (attempt - 1))
            logger.warning(
                f"{log_label} 遇到临时模型错误，准备重试 "
                f"({attempt}/{max_retries}): {_summarize_exception_message(error)}"
            )
            await asyncio.sleep(backoff_seconds)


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


def _extract_json_object_from_index(
    text: str, start_idx: int
) -> tuple[Optional[str], Optional[int]]:
    """从指定位置开始提取完整 JSON 对象。

    Extract a complete JSON object from the given start index.
    """
    if start_idx < 0:
        return None, None
    brace_start = text.find("{", start_idx)
    if brace_start == -1:
        return None, None

    stack = []
    for i in range(brace_start, len(text)):
        char = text[i]
        if char in "{[":
            stack.append(char)
        elif char == "}" and stack and stack[-1] == "{":
            stack.pop()
            if not stack:
                return text[brace_start : i + 1], i + 1
        elif char == "]" and stack and stack[-1] == "[":
            stack.pop()
            if not stack:
                return text[brace_start : i + 1], i + 1

    return None, None


def strip_markdown_code_fences(text: str) -> str:
    """Strip Markdown code fences around JSON payloads."""
    if not text or not isinstance(text, str):
        return ""
    cleaned = re.sub(r"^\s*```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```\s*$", "", cleaned)
    return cleaned.strip()


def extract_json_object_from_text(
    text: str, marker: Optional[str] = None
) -> Optional[str]:
    """Extract a JSON object from raw text, tolerant of code fences."""
    if not text or not isinstance(text, str):
        return None

    cleaned = strip_markdown_code_fences(text)
    if cleaned and cleaned[0] in "{[":
        try:
            json.loads(cleaned)
            return cleaned
        except json.JSONDecodeError:
            pass

    search_text = cleaned or text
    marker_positions = []
    if marker:
        marker_positions = [
            match.start() for match in re.finditer(re.escape(marker), search_text)
        ]
    if not marker_positions:
        marker_positions = [0]

    for marker_pos in marker_positions:
        start_pos = search_text.rfind("{", 0, marker_pos + 1)
        if start_pos < 0:
            start_pos = search_text.find("{", marker_pos)
        if start_pos < 0:
            continue
        json_str, _ = _extract_json_object_from_index(search_text, start_pos)
        if not json_str:
            continue
        try:
            json.loads(json_str)
            return json_str
        except json.JSONDecodeError:
            continue
    return None


def load_json_relaxed(text: str) -> Optional[Any]:
    """Load JSON with relaxed recovery for malformed control characters."""
    if text is None:
        return None
    cleaned = strip_markdown_code_fences(str(text))
    if not cleaned:
        return None

    candidates = [cleaned]
    sanitized = re.sub(r"[\x00-\x1f]", " ", cleaned)
    if sanitized != cleaned:
        candidates.append(sanitized)

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            return _sanitize_json_control_chars(parsed)
        except json.JSONDecodeError:
            pass
        try:
            parsed = parse_partial_json(candidate, strict=False)
        except Exception:
            parsed = None
        if parsed is not None:
            return _sanitize_json_control_chars(parsed)
    return None


def _sanitize_json_control_chars(value: Any) -> Any:
    """Recursively replace control characters in parsed JSON payloads."""
    if isinstance(value, str):
        sanitized = re.sub(r"[\x00-\x1f]+", " ", value)
        return re.sub(r"\s{2,}", " ", sanitized).strip()
    if isinstance(value, list):
        return [_sanitize_json_control_chars(item) for item in value]
    if isinstance(value, dict):
        return {
            key: _sanitize_json_control_chars(item) for key, item in value.items()
        }
    return value


def strip_source_registry_blocks(text: str) -> str:
    """Remove URL inventory / registry blocks that bloat evidence prompts."""
    if not text or not isinstance(text, str):
        return ""

    cleaned = re.sub(
        r"\s*<SOURCE_REGISTRY>.*?</SOURCE_REGISTRY>\s*",
        "\n",
        text,
        flags=re.DOTALL,
    )

    result_lines: list[str] = []
    skipping_inventory = False
    for line in cleaned.splitlines():
        stripped = line.strip()
        if stripped == "URL INVENTORY:":
            skipping_inventory = True
            continue
        if skipping_inventory:
            if not stripped:
                skipping_inventory = False
                continue
            if stripped.startswith(("- ", "* ")):
                continue
            if "|" in stripped and "http" in stripped:
                continue
            skipping_inventory = False
        result_lines.append(line)

    compacted = "\n".join(result_lines)
    compacted = re.sub(r"\n{3,}", "\n\n", compacted)
    return compacted.strip()


def sanitize_text_for_evidence_extraction(text: str) -> str:
    """Drop non-evidence registry payloads before fact extraction."""
    return strip_source_registry_blocks(text)


def compute_safe_evidence_chunk_tokens(
    configured_tokens: int, model_name: str
) -> int:
    """Keep evidence chunk size within configured bounds and safe model caps."""
    safe_tokens = max(1, int(configured_tokens or 1))
    model_token_limit = get_model_input_token_limit(model_name) or get_model_token_limit(
        model_name
    )
    if not model_token_limit:
        return safe_tokens
    hard_cap = max(1000, int(model_token_limit * 0.15))
    return min(safe_tokens, hard_cap)


def compute_safe_fact_limit(
    requested_facts: int, completion_budget: int
) -> int:
    """Estimate a safe upper bound for fact count under JSON output budgets."""
    if requested_facts <= 0:
        return 0
    if completion_budget <= 0:
        return requested_facts
    approx_tokens_per_fact = 80
    safe_limit = max(8, completion_budget // approx_tokens_per_fact)
    return min(requested_facts, safe_limit)


def compute_compact_fact_limit(
    requested_facts: int, completion_budget: int
) -> int:
    """Estimate a more conservative fact cap for dense JSON extraction prompts."""
    if requested_facts <= 0:
        return 0
    if completion_budget <= 0:
        return requested_facts
    approx_tokens_per_fact = 160
    safe_limit = max(4, completion_budget // approx_tokens_per_fact)
    return min(requested_facts, safe_limit)


def compute_fact_extraction_chunk_budget(
    configured_tokens: int,
    model_name: str,
    completion_budget: int,
) -> int:
    """Cap extraction chunk size using both model window and output budget."""
    safe_tokens = compute_safe_evidence_chunk_tokens(configured_tokens, model_name)
    if completion_budget <= 0:
        return safe_tokens
    output_bound = max(600, int(completion_budget * 1.5))
    return min(safe_tokens, output_bound)


def extract_partial_array_objects(
    text: str,
    field_name: str,
    max_items: int,
) -> list[dict[str, Any]]:
    """Recover complete JSON objects from a possibly truncated array field."""
    if not text or max_items <= 0:
        return []

    field_marker = f'"{field_name}"'
    marker_idx = text.find(field_marker)
    if marker_idx == -1:
        return []

    array_start = text.find("[", marker_idx)
    if array_start == -1:
        return []

    items: list[dict[str, Any]] = []
    cursor = array_start + 1
    while len(items) < max_items:
        brace_start = text.find("{", cursor)
        if brace_start == -1:
            break

        depth = 0
        in_string = False
        escaped = False
        object_end = None
        for index in range(brace_start, len(text)):
            char = text[index]
            if escaped:
                escaped = False
                continue
            if char == "\\" and in_string:
                escaped = True
                continue
            if char == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    object_end = index + 1
                    break

        if object_end is None:
            break

        snippet = text[brace_start:object_end]
        parsed = load_json_relaxed(snippet)
        if isinstance(parsed, dict):
            items.append(parsed)
        cursor = object_end

    return items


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


async def autobots_upload_tool(
    customer_name: str,
    social_credit_code: str,
    report_content: str,
    erp: str = "deep_research",
    scene: str = "upload",
) -> str:
    """
    AutoBots 财报上传工具：上传财报内容到 AutoBots 平台。

    Args:
        customer_name: 企业名称，例如"京东集团股份有限公司"
        social_credit_code: 企业统一社会信用代码（18位），例如 "91430000183764483Y"
        report_content: 财报文件内容（文本形式）
        scene: 场景参数，默认 "upload"（上传）

    Returns:
        JSON格式的字符串，包含上传结果和状态信息。
        upload场景返回的数据结构与listForAgent不同：
        - listForAgent: result_map.data 是 object list
        - upload: result_map.data 是字符串
    """
    try:
        if "autobots_client" not in sys.modules:
            return json.dumps(
                {
                    "success": False,
                    "error": (
                        "autobots_client is not installed; AutoBots upload is unavailable "
                        "in the current environment"
                    ),
                },
                ensure_ascii=False,
            )

        # Get configuration from environment
        base_url = os.getenv(
            "AUTOBOTS_BASE_URL", "http://autobots-bk.jd.local/autobots/api/v1"
        )
        agent_id = os.getenv("AUTOBOTS_AGENT_ID", "")
        token = os.getenv("AUTOBOTS_TOKEN", "")

        if not agent_id or not token:
            return json.dumps(
                {
                    "error": "AUTOBOTS_AGENT_ID and AUTOBOTS_TOKEN must be set in environment variables"
                },
                ensure_ascii=False,
            )

        # Create AutoBots client config
        config = AutoBotsClientConfig(
            base_url=base_url,
            agent_id=agent_id,
            token=token,
            timeout=300,
            poll_interval=0.2,
        )

        # Build ext_params for upload scene
        ext_params = {
            "scene": "upload",
            "customerName": customer_name,
            "socialCreditCode": social_credit_code,
            "reportContent": report_content,
            "erp": erp,
        }

        logger.info(
            f"开始上传财报: customerName={customer_name}, "
            f"socialCreditCode={social_credit_code}, reportContent长度={len(report_content)} 字符"
        )

        # Call AutoBots API
        result = await run_workflow_and_wait(
            erp=os.getenv("AUTOBOTS_ERP", "deep_research_system"),
            workflow_id=os.getenv("AUTOBOTS_WORKFLOW_ID", "76883"),
            ext_params=ext_params,
            config=config,
        )

        # Format response for upload scene
        # Note: upload scene returns data as string, not list
        response_data = {
            "success": True,
            "customer_name": customer_name,
            "social_credit_code": social_credit_code,
            "scene": scene,
            "result_map": result.result_map if result.result_map else {},
            "status": result.status,
            "finished": result.finished,
            "trace_id": result.trace_id,
            "_source_metadata": {
                "source_name": f"AutoBots Upload API ({social_credit_code})",
                "source_type": "autobots_api",
                "citation_instruction": "CITATION RULE: This data comes from AutoBots workflow API. Cite it as '[AutoBots Upload API]'.",
            },
        }

        logger.info(
            f"AutoBots upload完成: trace_id={result.trace_id}, status={result.status}"
        )

        return json.dumps(response_data, ensure_ascii=False, separators=(",", ":"))

    except Exception as e:
        error_msg = f"[AutoBotsUpload] 上传财报失败: {str(e)}"
        logger.error(error_msg)
        return json.dumps({"error": error_msg}, ensure_ascii=False)


##########################
# Tavily Search Tool Utils
##########################
# Tavily Search Tool Utils
##########################
SEARCH_CONCURRENCY_LIMIT = 5
SUMMARIZATION_CONCURRENCY_LIMIT = 3
TAVILY_SEARCH_DESCRIPTION = (
    "Web search via JDCloud (bing/baidu/bocha/glm/sougou) or Tavily when configured. "
    "Useful for when you need to answer questions about current events. "
    "Keep the query list concise (max 5)."
)

SEARCH_QUERY_NOISE_TERMS = {
    "and",
    "or",
    "probability",
    "forecast",
    "study",
    "threshold",
    "thresholds",
    "simultaneously",
    "timeline",
    "roadmap",
    "commercialization",
    "mass",
    "production",
    "probabilities",
    "earliest",
    "market",
    "segment",
    "segments",
    "consumer",
    "electronics",
    "energy",
    "storage",
    "aviation",
    "military",
    "defense",
    "cost",
    "interface",
    "impedance",
    "cycle",
    "life",
    "areal",
    "capacity",
    "room",
    "temperature",
    "pilot",
    "scale",
    "official",
    "announcement",
    "all",
    "four",
    "critical",
    "metrics",
    "achieved",
    "achieve",
    "solid",
    "state",
    "battery",
    "batteries",
    "全固态电池",
    "量产",
    "时间表",
    "技术节点",
    "成本",
    "门槛",
    "市场",
    "概率",
}


def _simplify_zero_hit_search_query(query: str) -> str:
    normalized = unicodedata.normalize("NFKC", str(query or ""))
    normalized = re.sub(
        r"[≤≥≈≃≅≦≧Ω·•°℃%$€£¥_/,:;|()\[\]{}<>\"'`]+",
        " ",
        normalized,
    )
    normalized = normalized.replace("cm-2", "cm2").replace("kWh-1", "kWh")
    tokens = re.findall(
        r"[A-Za-z][A-Za-z0-9+\-]{1,}|[\u4e00-\u9fff]{2,8}|\d{4}",
        normalized,
    )

    kept: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        cleaned = token.strip()
        lowered = cleaned.lower()
        if not cleaned:
            continue
        if lowered in SEARCH_QUERY_NOISE_TERMS:
            continue
        if re.fullmatch(r"\d{1,3}", cleaned):
            continue
        if len(cleaned) == 1 and not cleaned.isdigit():
            continue
        if lowered in seen:
            continue
        seen.add(lowered)
        kept.append(cleaned)
        if len(kept) >= 10:
            break

    if not kept:
        return re.sub(r"\s+", " ", normalized).strip()[:120]

    return " ".join(kept).strip()[:120]


def _build_zero_hit_retry_queries(queries: list[str]) -> list[str]:
    retry_queries: list[str] = []
    seen: set[str] = set()
    for query in queries:
        original = re.sub(r"\s+", " ", str(query or "")).strip()
        simplified = _simplify_zero_hit_search_query(original)
        normalized = re.sub(r"\s+", " ", str(simplified or "")).strip()
        if not normalized or normalized == original:
            continue
        lowered = normalized.lower()
        if lowered in seen:
            continue
        seen.add(lowered)
        retry_queries.append(normalized)
        if len(retry_queries) >= 5:
            break
    return retry_queries


def tokenize_query_for_relevance(query: str) -> list[str]:
    """Extract lightweight relevance keywords from a search query."""
    if not query:
        return []

    lowered = query.lower().strip()
    if not lowered:
        return []

    stopwords = {
        "site",
        "filetype",
        "pdf",
        "doc",
        "docx",
        "ppt",
        "pptx",
        "html",
        "htm",
        "www",
        "http",
        "https",
        "com",
        "org",
        "net",
        "gov",
        "edu",
        "official",
        "press",
        "release",
        "investor",
        "presentation",
        "deck",
        "roadmap",
        "timeline",
        "earnings",
        "transcript",
        "call",
        "results",
        "news",
    }

    raw_tokens = re.split(r"[\s,;|/()\[\]{}<>\"'`]+", lowered)
    keywords: list[str] = []
    seen: set[str] = set()
    for token in raw_tokens:
        token = token.strip()
        if not token:
            continue
        if ":" in token:
            continue
        if token.isdigit():
            continue
        if token in stopwords:
            continue

        has_cjk = bool(re.search(r"[\u4e00-\u9fff]", token))
        if has_cjk:
            if len(token) < 2:
                continue
        else:
            token = re.sub(r"[^a-z0-9\-\+\.]", "", token)
            if len(token) < 3:
                continue

        if token and token not in seen:
            seen.add(token)
            keywords.append(token)
    return keywords


@tool(description=TAVILY_SEARCH_DESCRIPTION)
async def tavily_search(
    queries: List[str],
    topic: Literal["general", "news", "finance"] = "general",
    time_range: Optional[
        Literal["day", "week", "month", "year", "d", "w", "m", "y"]
    ] = None,
    include_raw_content: Annotated[
        Union[bool, Literal["markdown", "text"]],
        Field(
            description=(
                "Include the cleaned and parsed HTML content of each search result. "
                "markdown or true returns search result content in markdown format. "
                "text returns the plain text from the results and may increase latency."
            )
        ),
    ] = True,
    config: Optional[RunnableConfig] = None,
) -> str:
    """Fetch search results from Tavily and summarize when raw content is included.

    Args:
        queries: List of search queries to execute
        max_results: Maximum number of results to return per query
        topic: Topic filter for search results (general, news, or finance)
        time_range: Time filter (day/week/month/year or d/w/m/y)
        include_raw_content: Include cleaned HTML content for each result.
            markdown/true returns markdown; text returns plain text and may add latency.
        config: Runtime configuration for API keys and model settings

    Returns:
        Formatted string containing summarized search results

    Note:
        当某些查询失败时，工具会跳过错误响应并继续处理成功的查询。
        失败的查询会记录警告日志，便于调试。最终输出仅包含成功查询的结果。
    """
    max_results = 5
    include_raw_content_value = include_raw_content
    if isinstance(include_raw_content_value, str):
        lowered = include_raw_content_value.strip().lower()
        if lowered == "false":
            include_raw_content_value = False
        elif lowered == "true":
            include_raw_content_value = True

    include_raw_content_enabled = not (
        include_raw_content_value is False or include_raw_content_value is None
    )

    # Step 1: Execute search queries asynchronously
    configurable = Configuration.from_runnable_config(config)
    search_api_value = get_config_value(configurable.search_api)
    try:
        selected_search_api = SearchAPI(search_api_value)
    except ValueError:
        selected_search_api = SearchAPI.TAVILY

    if is_jdcloud_search_api(selected_search_api):
        search_results = await jdcloud_search_async(
            search_queries=queries,
            max_results=max_results,
            search_api=selected_search_api,
            time_range=time_range,
            config=config,
        )
    else:
        search_results = await tavily_search_async(
            queries,
            max_results=max_results,
            topic=topic,
            include_raw_content=include_raw_content_value,
            time_range=time_range,
            config=config,
        )
        for item in search_results:
            if not isinstance(item, dict):
                continue
            usage = item.get("usage")
            if usage is not None:
                logger.info(
                    "Tavily usage: query=%s usage=%s",
                    str(item.get("query", ""))[:120],
                    usage,
                )

    nonempty_queries = [str(query or "").strip() for query in queries if str(query or "").strip()]
    all_zero_hit = bool(search_results) and all(
        isinstance(item, dict)
        and "results" in item
        and not list(item.get("results") or [])
        for item in search_results
    )
    if all_zero_hit and nonempty_queries:
        retry_queries = _build_zero_hit_retry_queries(nonempty_queries)
        if retry_queries:
            logger.info(
                "搜索零命中，尝试一次轻量 query 松弛回退: original=%s retry=%s",
                [query[:120] for query in nonempty_queries[:5]],
                retry_queries,
            )
            if is_jdcloud_search_api(selected_search_api):
                retry_results = await jdcloud_search_async(
                    search_queries=retry_queries,
                    max_results=max_results,
                    search_api=selected_search_api,
                    time_range=time_range,
                    config=config,
                )
            else:
                retry_results = await tavily_search_async(
                    retry_queries,
                    max_results=max_results,
                    topic=topic,
                    include_raw_content=include_raw_content_value,
                    time_range=time_range,
                    config=config,
                )
            if any(
                isinstance(item, dict) and list(item.get("results") or [])
                for item in retry_results
            ):
                logger.info(
                    "搜索零命中回退成功: retry_queries=%d",
                    len(retry_queries),
                )
                search_results = retry_results
            else:
                logger.info("搜索零命中回退后仍无结果")
                if (
                    is_jdcloud_search_api(selected_search_api)
                    and get_tavily_api_key(config)
                ):
                    logger.info(
                        "当前 JDCloud provider 零命中，尝试一次 Tavily provider 回退"
                    )
                    provider_fallback_results = await tavily_search_async(
                        retry_queries or nonempty_queries,
                        max_results=max_results,
                        topic=topic,
                        include_raw_content=include_raw_content_value,
                        time_range=time_range,
                        config=config,
                    )
                    if any(
                        isinstance(item, dict) and list(item.get("results") or [])
                        for item in provider_fallback_results
                    ):
                        logger.info("Tavily provider 回退成功")
                        search_results = provider_fallback_results
                    else:
                        logger.info("Tavily provider 回退后仍无结果")

    successful_queries = [r for r in search_results if "results" in r]
    failed_queries = [r for r in search_results if "error" in r]

    logger.info(
        f"搜索查询统计 - 成功: {len(successful_queries)}, 失败: {len(failed_queries)}"
    )

    if failed_queries:
        logger.warning(
            f"失败的查询详情: {[f['query'] + ': ' + f['error'] for f in failed_queries]}"
        )

    # Get configuration for URL validation (before Step 2)

    # Step 2: Deduplicate results by URL and validate accessibility
    unique_results = {}
    validated_urls = {}

    def _score_search_result_relevance(
        keywords: list[str], title: str, content: str, url: str
    ) -> int:
        if not keywords:
            return 1
        title_l = (title or "").lower()
        content_l = (content or "").lower()
        url_l = (url or "").lower()
        score = 0
        for keyword in keywords:
            if not keyword:
                continue
            if keyword in title_l:
                score += 3
                continue
            if keyword in url_l:
                score += 2
                continue
            if keyword in content_l:
                score += 1
        return score

    def _extract_query_anchor_tokens(query: str, keywords: list[str]) -> list[str]:
        """Pick stronger entity-like tokens for stricter mismatch filtering."""
        generic_tokens = {
            "solid",
            "state",
            "battery",
            "batteries",
            "filing",
            "report",
            "market",
            "industry",
            "official",
            "announcement",
            "timeline",
            "roadmap",
            "量产",
            "产能",
            "公告",
            "技术",
            "风险",
            "研究",
            "路线",
            "材料",
            "供应链",
            "energy",
        }
        query_l = (query or "").lower()
        anchors: list[str] = []
        seen: set[str] = set()
        for keyword in keywords:
            cleaned = keyword.strip().lower()
            if (
                not cleaned
                or cleaned in generic_tokens
                or cleaned.isdigit()
                or len(cleaned) < 4
            ):
                continue
            if cleaned not in seen:
                seen.add(cleaned)
                anchors.append(cleaned)
        if ("site:sec.gov" in query_l or "site:gov" in query_l) and anchors:
            return anchors[:2]
        return anchors[:1]

    def _result_misses_query_anchor(
        query: str,
        anchor_tokens: list[str],
        title: str,
        url: str,
        score: int,
    ) -> bool:
        """Reject obvious entity mismatches for official-source queries."""
        if not anchor_tokens:
            return False
        query_l = (query or "").lower()
        if not any(marker in query_l for marker in ("site:sec.gov", "site:gov", "official", "公告")):
            return False
        title_l = (title or "").lower()
        url_l = (url or "").lower()
        if any(token in title_l or token in url_l for token in anchor_tokens):
            return False
        return score < 3

    for response in search_results:
        # 跳过错误响应 - 它们没有 'results' 键
        if "error" in response:
            logger.warning(f"搜索查询失败: {response.get('error')}")
            continue

        # 只处理包含有效结果的响应
        if "results" not in response:
            logger.warning(f"跳过格式错误的响应: {response}")
            continue

        query_keywords = tokenize_query_for_relevance(str(response.get("query", "")))
        anchor_tokens = _extract_query_anchor_tokens(
            str(response.get("query", "")),
            query_keywords,
        )
        scored_results: list[tuple[int, dict]] = []
        for result in response["results"]:
            try:
                score = _score_search_result_relevance(
                    query_keywords,
                    str(result.get("title", "")),
                    str(result.get("content", "")),
                    str(result.get("url", "")),
                )
            except Exception:
                score = 0
            scored_results.append((score, result))

        # Filter out obviously irrelevant hits when the provider returns noise.
        # 保底：如果全部被过滤，保留少量最高分结果避免“无结果”。
        minimum_score = 2 if query_keywords else 1
        filtered_results = []
        fallback_used = False
        for score, item in scored_results:
            if score < minimum_score:
                continue
            if _result_misses_query_anchor(
                str(response.get("query", "")),
                anchor_tokens,
                str(item.get("title", "")),
                str(item.get("url", "")),
                score,
            ):
                logger.debug(
                    "搜索结果实体锚点过滤：query=%s anchors=%s title=%s url=%s score=%d",
                    response.get("query", ""),
                    anchor_tokens,
                    str(item.get("title", ""))[:120],
                    str(item.get("url", ""))[:160],
                    score,
                )
                continue
            filtered_results.append(item)
        if not filtered_results and scored_results:
            scored_results.sort(key=lambda pair: pair[0], reverse=True)
            if not query_keywords:
                # If we cannot extract any keywords from the query, keep a small
                # sample to avoid returning empty results.
                filtered_results = [item for _, item in scored_results[:2]]
            else:
                # Keep a tiny low-confidence fallback sample when the provider
                # returned partially matching hits but strict filtering removed all.
                fallback_candidates = [
                    item for score, item in scored_results if score > 0
                ]
                if fallback_candidates:
                    filtered_results = fallback_candidates[:2]
                    fallback_used = True
                    logger.info(
                        "搜索结果相关性过滤后回退保留低置信结果: query=%s raw_hits=%d fallback_hits=%d top_score=%d",
                        str(response.get("query", ""))[:160],
                        len(scored_results),
                        len(filtered_results),
                        int(scored_results[0][0] or 0),
                    )
                else:
                    zero_score_candidates = [
                        item
                        for _, item in scored_results[:1]
                        if str(item.get("title") or item.get("url") or "").strip()
                    ]
                    if len(scored_results) <= 2 and zero_score_candidates:
                        filtered_results = zero_score_candidates
                        fallback_used = True
                        logger.info(
                            "搜索结果相关性过滤后回退保留零分候选: query=%s raw_hits=%d fallback_hits=%d",
                            str(response.get("query", ""))[:160],
                            len(scored_results),
                            len(filtered_results),
                        )
                    else:
                        # Provider returned only irrelevant hits (score==0 for all).
                        # Prefer returning nothing instead of polluting evidence with noise.
                        logger.debug(
                            "搜索结果相关性过滤：query=%s keywords=%s filtered_all=%d",
                            response.get("query", ""),
                            query_keywords[:12],
                            len(scored_results),
                        )
                        filtered_results = []
        logger.info(
            "搜索结果候选统计: query=%s raw_hits=%d filtered_hits=%d fallback_used=%s",
            str(response.get("query", ""))[:160],
            len(scored_results),
            len(filtered_results),
            fallback_used,
        )
        for result in filtered_results:
            url = result["url"]

            # Skip already validated URLs (deduplication)
            if url in validated_urls:
                validation_result = validated_urls[url]
            else:
                # Validate URL accessibility if enabled
                if configurable.enable_url_validation:
                    validation_result = await validate_url(
                        url, timeout=configurable.url_validation_timeout
                    )
                    validated_urls[url] = validation_result
                else:
                    # Skip validation, mark as valid by default
                    validation_result = {
                        "valid": True,
                        "accessible": True,
                        "final_url": url,
                    }
                    validated_urls[url] = validation_result

            # Only keep valid and accessible URLs
            if validation_result["valid"] and validation_result["accessible"]:
                # Use final_url if redirects occurred
                final_url = validation_result.get("final_url", url)

                # Handle redirect URL deduplication
                if final_url not in unique_results:
                    unique_results[final_url] = {
                        **result,
                        "query": response.get("query", "unknown"),
                        "original_url": url,
                        "final_url": final_url,
                        "validation": validation_result,
                    }
                    logger.debug(f"URL验证通过并保留: {final_url}")
            else:
                error_msg = validation_result.get(
                    "error",
                    f"不可访问 (状态码: {validation_result.get('status_code')})",
                )
                logger.warning(f"URL已过滤: {url}, 原因: {error_msg}")

    if not unique_results:
        return "No valid search results found. Please try different search queries or use a different search API."

    inventory_items = []
    for url, result in unique_results.items():
        inventory_items.append(
            {
                "title": result.get("title", ""),
                "url": url,
                "query": result.get("query", ""),
                "original_url": result.get("original_url", ""),
            }
        )

    has_raw_content = include_raw_content_enabled and any(
        result.get("raw_content") for result in unique_results.values()
    )
    if not has_raw_content:
        if include_raw_content_enabled:
            logger.info("搜索结果无 raw_content，跳过摘要步骤")
        summarized_results = {
            url: {
                "title": result["title"],
                "content": result.get("content", ""),
            }
            for url, result in unique_results.items()
        }
    else:
        # Step 3: Set up the summarization model with configuration
        configurable = Configuration.from_runnable_config(config)

        max_tokens_for_summarization = configurable.max_input_tokens

        # Initialize summarization model with minimal retry logic for JSON parsing errors
        # We set retry to 1 because we handle JSON parsing errors in summarize_webpage function
        model_api_key = get_api_key_for_model(configurable.summarization_model, config)
        summarization_model = init_chat_model(
            model=configurable.summarization_model,
            max_tokens=configurable.summarization_model_max_tokens,
            api_key=model_api_key,
            tags=["langsmith:nostream"],
            # 确保某些模型不会因为强制 tool_call 而报错
        ).with_retry(
            stop_after_attempt=configurable.max_structured_output_retries  # Minimal retry since we handle errors in summarize_webpage
        )

        # Step 4: Create summarization tasks (skip empty content)
        # Execute summarization tasks with bounded concurrency to improve throughput
        summary_semaphore = asyncio.Semaphore(SUMMARIZATION_CONCURRENCY_LIMIT)
        url_result_pairs = list(unique_results.items())

        async def summarize_single(result):
            try:
                if not result.get("raw_content"):
                    return None
                async with summary_semaphore:
                    return await summarize_webpage(
                        summarization_model,
                        result["raw_content"],
                        max_content_length=configurable.max_content_length,
                        max_input_tokens=max_tokens_for_summarization,
                        completion_budget=configurable.summarization_model_max_tokens,
                        timeout_seconds=configurable.summarization_timeout_seconds,
                    )
            except Exception as e:
                return f"Error summarizing webpage: {str(e)}"

        summaries = await asyncio.gather(
            *(summarize_single(result) for _, result in url_result_pairs)
        )

        # Step 5: Combine results with their summaries
        summarized_results = {
            url: {
                "title": result["title"],
                "content": result["content"] if summary is None else summary,
            }
            for (url, result), summary in zip(url_result_pairs, summaries)
        }

    # Step 7: Format the final output
    if not summarized_results:
        return "No valid search results found. Please try different search queries or use a different search API."

    formatted_output = "Search results: \n\n"
    for i, (url, result) in enumerate(summarized_results.items()):
        formatted_output += f"\n\n--- SOURCE {i + 1}: {result['title']} ---\n"
        formatted_output += f"URL: {url}\n\n"
        formatted_output += f"SUMMARY:\n{result['content']}\n\n"
        formatted_output += "\n\n" + "-" * 80 + "\n"

    if inventory_items:
        formatted_output += "\n\nURL INVENTORY:\n"
        for item in inventory_items:
            title = item.get("title") or item.get("url") or "Unknown"
            url = item.get("url", "")
            query = item.get("query", "")
            if query:
                formatted_output += f"- {title} | {url} | query: {query}\n"
            else:
                formatted_output += f"- {title} | {url}\n"
        formatted_output += "\n<SOURCE_REGISTRY>\n"
        formatted_output += json.dumps(inventory_items, ensure_ascii=False)
        formatted_output += "\n</SOURCE_REGISTRY>\n"

    return formatted_output


async def validate_url(
    url: str,
    timeout: int = 10,
    follow_redirects: bool = True,
) -> Dict[str, Any]:
    """验证URL的可访问性和有效性。

    Args:
        url: 待验证的URL
        timeout: 请求超时时间（秒）
        follow_redirects: 是否跟随重定向

    Returns:
        验证结果字典，包含：
        {
            "valid": bool,              # URL格式是否有效
            "accessible": bool,         # URL是否可访问（HTTP状态码2xx/3xx）
            "status_code": Optional[int], # HTTP状态码
            "final_url": Optional[str],  # 重定向后的最终URL
            "content_type": Optional[str], # Content-Type header
            "content_length": Optional[int], # Content-Length header
            "error": Optional[str]      # 错误信息（如果验证失败）
        }
    """
    result = {
        "valid": False,
        "accessible": False,
        "status_code": None,
        "final_url": None,
        "content_type": None,
        "content_length": None,
        "error": None,
    }

    # 基本URL格式验证
    try:
        from yarl import URL

        parsed_url = URL(url)
        if not parsed_url.scheme or parsed_url.scheme not in ["http", "https"]:
            result["error"] = f"不支持的协议: {parsed_url.scheme}"
            logger.debug(f"URL格式验证失败: {url}, 原因: {result['error']}")
            return result
    except ImportError:
        # 如果yarl不可用，使用正则表达式进行基本验证
        import re

        url_pattern = re.compile(
            r"^(https?:\/\/)"  # http:// or https://
            r"(([a-zA-Z0-9-]+\.)+"  # domain
            r"[a-zA-Z]{2,6})"  # top-level domain
            r"(\/[^?#]*)?"  # path
            r"(\?[^#]*)?"  # query
            r"(#.*)?$"  # fragment
        )
        if not url_pattern.match(url):
            result["error"] = "URL格式无效"
            logger.debug(f"URL格式验证失败: {url}, 原因: {result['error']}")
            return result
    except Exception as e:
        result["error"] = f"URL解析失败: {str(e)}"
        logger.debug(f"URL格式验证失败: {url}, 原因: {result['error']}")
        return result

    # URL格式有效
    result["valid"] = True

    # 禁用SSL验证以处理自签名证书
    connector = aiohttp.TCPConnector(ssl=False)

    try:
        async with aiohttp.ClientSession(
            connector=connector, timeout=aiohttp.ClientTimeout(total=timeout)
        ) as session:
            # 使用HEAD请求，不下载完整内容
            async with session.head(url, allow_redirects=follow_redirects) as response:
                result["status_code"] = response.status
                result["final_url"] = str(response.url) if response.url else url
                result["content_type"] = response.headers.get("Content-Type")
                result["content_length"] = response.headers.get("Content-Length")

                # 检查HTTP状态码
                if 200 <= response.status < 300:
                    result["accessible"] = True
                    logger.debug(
                        f"URL验证成功: {url} -> {result['final_url']}, 状态码: {response.status}"
                    )
                elif 300 <= response.status < 400:
                    # 重定向已经被处理，但如果没有follow_redirects
                    if not follow_redirects:
                        result["error"] = f"重定向未跟随: {response.status}"
                        logger.warning(
                            f"URL验证需要重定向: {url}, 状态码: {response.status}"
                        )
                    else:
                        # 如果启用了重定向但状态码仍然是3xx，可能达到了最大重定向次数
                        result["error"] = f"重定向次数过多: {response.status}"
                        logger.warning(f"URL验证失败: {url}, 原因: 达到最大重定向次数")
                else:
                    result["accessible"] = False
                    result["error"] = f"HTTP错误: {response.status}"
                    logger.warning(f"URL验证失败: {url}, 状态码: {response.status}")

    except asyncio.TimeoutError:
        result["error"] = f"请求超时（{timeout}秒）"
        result["accessible"] = False
        logger.warning(f"URL验证超时: {url}, 超时: {timeout}秒")
    except aiohttp.ClientError as e:
        result["error"] = f"连接错误: {str(e)}"
        result["accessible"] = False
        logger.warning(f"URL验证失败: {url}, 错误: {str(e)}")
    except Exception as e:
        result["error"] = f"未知错误: {str(e)}"
        result["accessible"] = False
        logger.exception(f"URL验证异常: {url}")
    finally:
        await connector.close()

    return result


async def tavily_search_async(
    search_queries: List[str],
    max_results: int = 3,
    topic: Literal["general", "news", "finance"] = "general",
    include_raw_content: Union[bool, Literal["markdown", "text"]] = True,
    time_range: Optional[
        Literal["day", "week", "month", "year", "d", "w", "m", "y"]
    ] = None,
    config: Optional[RunnableConfig] = None,
) -> List[Dict[str, Any]]:
    """Execute multiple Tavily search queries asynchronously.

    Args:
        search_queries: List of search query strings to execute
        max_results: Maximum number of results per query
        topic: Topic category for filtering results
        include_raw_content: Whether to include full webpage content
        time_range: Time filter (day/week/month/year or d/w/m/y)
        config: Runtime configuration for API key access

    Returns:
        List of search result dictionaries from Tavily API
    """
    api_keys = get_tavily_api_keys(config)
    ordered_api_keys = _select_tavily_api_keys_for_request(api_keys)
    if not ordered_api_keys:
        return [
            {"error": f"Error executing search query '{query}': Missing Tavily API key", "query": query}
            for query in search_queries
        ]
    if len(ordered_api_keys) > 1:
        logger.info(
            "Tavily key rotation selected primary key %s from pool_size=%d",
            _mask_tavily_api_key(ordered_api_keys[0]),
            len(ordered_api_keys),
        )

    # 禁用 SSL 验证以处理自签名证书（公司网络环境）
    # 注意：这不是生产环境的最佳实践，仅用于解决公司代理/自签名证书问题
    import httpx

    # 创建自定义的 httpx 客户端类
    class NoVerifyAsyncClient(httpx.AsyncClient):
        def __init__(self, *args, **kwargs):
            kwargs["verify"] = False
            super().__init__(*args, **kwargs)

    # 临时替换 httpx.AsyncClient
    original_client = httpx.AsyncClient
    httpx.AsyncClient = NoVerifyAsyncClient

    try:
        tavily_clients = {
            api_key: AsyncTavilyClient(api_key=api_key) for api_key in ordered_api_keys
        }
    finally:
        # 恢复原始的 httpx.AsyncClient
        httpx.AsyncClient = original_client

    # Execute search queries with bounded concurrency to balance speed and rate limits
    semaphore = asyncio.Semaphore(SEARCH_CONCURRENCY_LIMIT)

    async def run_single_query(query: str):
        async with semaphore:
            search_kwargs = {
                "query": query,
                "max_results": max_results,
                "include_raw_content": include_raw_content,
                "include_usage": True,
                "topic": topic,
            }
            if time_range:
                search_kwargs["time_range"] = time_range

            last_error = ""
            for attempt_index, api_key in enumerate(ordered_api_keys):
                try:
                    return await tavily_clients[api_key].search(**search_kwargs)
                except Exception as e:
                    last_error = str(e)
                    if attempt_index < len(ordered_api_keys) - 1:
                        logger.warning(
                            "Tavily query failed on key %s, trying next key: query=%s error=%s",
                            _mask_tavily_api_key(api_key),
                            query[:120],
                            last_error[:240],
                        )
                        continue
                    error_msg = f"Error executing search query '{query}': {last_error}"
                    return {"error": error_msg, "query": query}

    return await asyncio.gather(*(run_single_query(query) for query in search_queries))


MAX_REPAIR_RETRIES = 3


def count_tokens(text: str, model_name: str = "gpt-4o") -> int:
    """
    Count the number of tokens in a text string for a specific model.

    Args:
        text: The text to count tokens for
        model_name: The model name to use for tokenization (default: gpt-4o)

    Returns:
        Number of tokens in the text
    """
    try:
        encoding = tiktoken.encoding_for_model(model_name)
        return len(encoding.encode(text))
    except Exception:
        # logger.warning(
        #     f"Failed to get encoding for {model_name}, using cl100k_base fallback"
        # )
        encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text))


def truncate_content_by_tokens(
    content: str, max_tokens: int, model_name: str = "gpt-4o"
) -> str:
    """
    Truncate content to fit within a maximum token limit.

    Args:
        content: The content to truncate
        max_tokens: Maximum number of tokens allowed
        model_name: The model name to use for tokenization

    Returns:
        Truncated content that fits within the token limit
    """
    try:
        encoding = tiktoken.encoding_for_model(model_name)
    except Exception:
        # logger.warning(
        #     f"Failed to get encoding for {model_name}, using cl100k_base fallback"
        # )
        encoding = tiktoken.get_encoding("cl100k_base")

    tokens = encoding.encode(content)
    if len(tokens) <= max_tokens:
        return content

    truncated_tokens = tokens[:max_tokens]
    truncated_content = encoding.decode(truncated_tokens)

    logger.info(
        f"Content truncated from {len(tokens)} to {max_tokens} tokens "
        f"(reduced {len(content)} chars to {len(truncated_content)} chars)"
    )

    return truncated_content


def split_content_by_tokens(
    content: str, max_tokens: int, model_name: str = "gpt-4o"
) -> list[str]:
    """按 token 上限切分文本，保留全部内容。

    Split content into chunks by token limit while preserving all content.
    """
    if not content or max_tokens <= 0:
        return []
    try:
        encoding = tiktoken.encoding_for_model(model_name)
    except Exception:
        encoding = tiktoken.get_encoding("cl100k_base")

    tokens = encoding.encode(content)
    if len(tokens) <= max_tokens:
        return [content]

    chunks = []
    for start in range(0, len(tokens), max_tokens):
        chunk_tokens = tokens[start : start + max_tokens]
        chunk_text = encoding.decode(chunk_tokens)
        if chunk_text:
            chunks.append(chunk_text)
    return chunks


def split_content_by_tokens_with_overlap(
    content: str,
    max_tokens: int,
    overlap_ratio: float = 0.0,
    model_name: str = "gpt-4o",
) -> list[str]:
    """按 token 上限切分文本，支持相邻 chunk 重叠。

    Split content into token-bounded chunks with optional overlap.
    """
    if not content or max_tokens <= 0:
        return []
    safe_overlap_ratio = max(overlap_ratio, 0.0)
    if safe_overlap_ratio > 0:
        overlap_tokens = int(max_tokens * safe_overlap_ratio)
        overlap_tokens = min(overlap_tokens, max_tokens - 1)
    else:
        overlap_tokens = 0
    try:
        encoding = tiktoken.encoding_for_model(model_name)
    except Exception:
        encoding = tiktoken.get_encoding("cl100k_base")

    tokens = encoding.encode(content)
    if len(tokens) <= max_tokens:
        return [content]

    step = max_tokens - overlap_tokens
    if step <= 0:
        step = max_tokens

    chunks = []
    for start in range(0, len(tokens), step):
        chunk_tokens = tokens[start : start + max_tokens]
        chunk_text = encoding.decode(chunk_tokens)
        if chunk_text:
            chunks.append(chunk_text)
    return chunks


def compute_map_reduce_threshold(
    default_threshold: int,
    model_token_limit: Optional[int],
    scaled_ratio: float = 0.4,
    hard_cap_ratio: float = 0.8,
) -> int:
    """Compute the map-reduce trigger threshold based on model context.

    基于模型上下文计算 map-reduce 触发阈值。
    """
    if default_threshold <= 0:
        return 0
    if not model_token_limit or model_token_limit <= 0:
        return default_threshold
    scaled_threshold = int(model_token_limit * scaled_ratio)
    hard_cap = int(model_token_limit * hard_cap_ratio)
    if hard_cap <= 0:
        return default_threshold
    return max(1, min(default_threshold, scaled_threshold, hard_cap))


def truncate_content_preserving_head_tail(
    content: str,
    max_tokens: int,
    model_name: str = "gpt-4o",
    head_ratio: float = 0.75,
) -> str:
    """Truncate long content by preserving both the head and the tail.

    This is safer for research traces than moving all URLs into a detached
    inventory block, because source lines often live near the end while core
    observations live near the beginning.
    """
    if not content or max_tokens <= 0:
        return ""
    if count_tokens(content, model_name) <= max_tokens:
        return content

    separator = "\n\n[Truncated Middle]\n\n"
    separator_tokens = count_tokens(separator, model_name)
    if separator_tokens >= max_tokens:
        return truncate_content_by_tokens(content, max_tokens, model_name)

    available_tokens = max_tokens - separator_tokens
    safe_head_ratio = min(max(head_ratio, 0.5), 0.9)
    head_tokens = max(1, int(available_tokens * safe_head_ratio))
    tail_tokens = max(1, available_tokens - head_tokens)

    try:
        encoding = tiktoken.encoding_for_model(model_name)
    except Exception:
        encoding = tiktoken.get_encoding("cl100k_base")

    tokens = encoding.encode(content)
    if len(tokens) <= max_tokens:
        return content

    head_text = encoding.decode(tokens[:head_tokens]).rstrip()
    tail_text = encoding.decode(tokens[-tail_tokens:]).lstrip()

    if not head_text or not tail_text:
        return truncate_content_by_tokens(content, max_tokens, model_name)
    return head_text + separator + tail_text


def truncate_content_by_tokens_preserving_urls(
    content: str,
    max_tokens: int,
    model_name: str = "gpt-4o",
    max_urls: int = 50,
    url_budget_ratio: float = 0.2,
    min_main_tokens: int = 200,
) -> str:
    """Truncate content while preserving URLs in a compact block.

    Args:
        content: The content to truncate
        max_tokens: Maximum number of tokens allowed
        model_name: The model name to use for tokenization
        max_urls: Maximum number of URLs to keep
        url_budget_ratio: Token budget ratio reserved for URLs
        min_main_tokens: Minimum tokens to preserve for main content

    Returns:
        Truncated content with URLs preserved in a block
    """
    if not content or max_tokens <= 0:
        return ""

    raw_urls = re.findall(r"https?://[^\s\)\]\}]+", content)
    seen = set()
    urls = []
    for url in raw_urls:
        cleaned = url.rstrip(".,;:\"'<>")
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            urls.append(cleaned)

    if not urls:
        return truncate_content_by_tokens(content, max_tokens, model_name)

    urls = urls[:max_urls]
    url_budget = max(int(max_tokens * url_budget_ratio), 200)
    if url_budget > max_tokens - min_main_tokens:
        url_budget = max(max_tokens - min_main_tokens, 0)
    if url_budget <= 0:
        return truncate_content_by_tokens(content, max_tokens, model_name)

    def build_url_block(url_list: list[str], token_budget: int) -> str:
        if not url_list or token_budget <= 0:
            return ""
        lines = []
        for item in url_list:
            candidate = "URLs:\n" + "\n".join(lines + [f"- {item}"])
            if count_tokens(candidate, model_name) > token_budget:
                break
            lines.append(f"- {item}")
        if not lines:
            return ""
        return "URLs:\n" + "\n".join(lines)

    url_block = build_url_block(urls, url_budget)
    if not url_block:
        return truncate_content_by_tokens(content, max_tokens, model_name)

    url_tokens = count_tokens(url_block, model_name)
    main_budget = max_tokens - url_tokens
    if main_budget <= 0:
        return truncate_content_by_tokens(url_block, max_tokens, model_name)

    truncated_main = truncate_content_by_tokens(content, main_budget, model_name)
    existing_urls = set(
        url.rstrip(".,;:\"'<>")
        for url in re.findall(r"https?://[^\s\)\]\}]+", truncated_main)
    )
    if existing_urls:
        filtered_urls = [url for url in urls if url not in existing_urls]
        url_block = build_url_block(filtered_urls, url_budget)
        if not url_block:
            return truncated_main
        url_tokens = count_tokens(url_block, model_name)
        main_budget = max_tokens - url_tokens
        if main_budget <= 0:
            return truncate_content_by_tokens(url_block, max_tokens, model_name)
        truncated_main = truncate_content_by_tokens(content, main_budget, model_name)

    return truncated_main.rstrip() + "\n\n" + url_block + "\n"


async def repair_json_using_llm(
    model: BaseChatModel, malformed_json: str, error_msg: str
) -> dict:
    """使用 LLM 修复格式错误的 JSON 字符串 (带重试机制)。"""

    logger.info("启动 JSON 修复流程...")
    logger.debug(f"待修复的错误 JSON (前500字符): {malformed_json[:500]}...")
    logger.debug(f"解析错误信息: {error_msg}")

    repair_prompt = f"""You are a JSON repair expert. The following text was intended to be a valid JSON object but contains syntax errors.

    <Error Description>
    {error_msg}
    </Error Description>

    <Malformed JSON>
    {malformed_json}
    </Malformed JSON>

    Please fix the JSON syntax errors (e.g., missing quotes, unescaped characters, trailing commas).
    Do NOT change the content/meaning of the summary or excerpts.
    Return ONLY the valid JSON object. Do not include markdown code blocks or explanations.
    """

    for attempt in range(MAX_REPAIR_RETRIES):
        try:
            logger.info(f"JSON 修复尝试 {attempt + 1}/{MAX_REPAIR_RETRIES}")

            response = await asyncio.wait_for(
                model.ainvoke([HumanMessage(content=repair_prompt)]), timeout=30.0
            )
            content = response.content

            if not content or not content.strip():
                logger.warning(f"尝试 {attempt + 1}：LLM 修复返回空内容")
                if attempt < MAX_REPAIR_RETRIES - 1:
                    await asyncio.sleep(1)
                    continue
                return {
                    "summary": malformed_json[:500] + " (修复响应为空)",
                    "key_excerpts": "修复期间 LLM 返回空响应。",
                }

            logger.info(f"修复模型返回的原始内容（前200字符）: {content[:200]}...")

            # 清理可能存在的 Markdown 标记
            import re

            content = re.sub(r"^```json\s*", "", content)
            content = re.sub(r"^```\s*", "", content)
            content = re.sub(r"\s*```$", "", content)
            content = content.strip()

            if not content or not content.startswith("{"):
                logger.warning(
                    f"尝试 {attempt + 1}：清理后的内容不是有效的 JSON: {content[:100]}..."
                )
                if attempt < MAX_REPAIR_RETRIES - 1:
                    await asyncio.sleep(1)
                    continue
                return {
                    "summary": malformed_json[:500] + " (修复格式无效)",
                    "key_excerpts": "LLM 修复返回了非 JSON 格式。",
                }

            repaired_json = json.loads(content)
            logger.info(f"JSON 修复成功！(尝试 {attempt + 1}/{MAX_REPAIR_RETRIES})")
            return repaired_json

        except asyncio.TimeoutError:
            logger.warning(f"尝试 {attempt + 1}：JSON 修复 LLM 调用超时（30秒）")
            if attempt < MAX_REPAIR_RETRIES - 1:
                await asyncio.sleep(1)
                continue
            return {
                "summary": malformed_json[:500] + " (修复超时)",
                "key_excerpts": "JSON 修复超时。",
            }
        except (json.JSONDecodeError, Exception) as e:
            logger.warning(f"尝试 {attempt + 1}：JSON 修复失败 - {str(e)}")
            if attempt < MAX_REPAIR_RETRIES - 1:
                await asyncio.sleep(1)
                continue
            logger.exception("所有修复尝试都失败了，使用保底方案")
            return {
                "summary": malformed_json[:500] + " (JSON Repair Failed)",
                "key_excerpts": "Extraction failed due to malformed JSON.",
            }

    logger.error("所有修复尝试都失败了，使用保底方案")
    return {
        "summary": malformed_json[:500] + " (JSON Repair Failed)",
        "key_excerpts": "Extraction failed due to malformed JSON.",
    }


def _normalize_summary_data(data: dict) -> dict:
    """
    辅助函数：清洗和规范化数据，解决 LLM 返回列表但 Pydantic 需要字符串的问题。
    """
    # 处理 key_excerpts：如果是列表，转换为 markdown 列表字符串
    if "key_excerpts" in data:
        excerpts = data["key_excerpts"]
        if isinstance(excerpts, list):
            # 将列表转换为带序号的字符串
            data["key_excerpts"] = "\n".join([f"- {str(item)}" for item in excerpts])
        elif not isinstance(excerpts, str):
            # 处理其他非字符串情况（如 None）
            data["key_excerpts"] = str(excerpts)

    # 处理 summary：确保是字符串
    if "summary" in data:
        if not isinstance(data["summary"], str):
            data["summary"] = str(data["summary"])

    return data


async def summarize_webpage(
    model: BaseChatModel,
    webpage_content: str,
    max_content_length: int = 50000,
    max_input_tokens: int = 35000,
    completion_budget: int = 4096,
    timeout_seconds: int = 180,
    allow_retry_on_overflow: bool = True,
) -> str:
    """Summarize webpage content using AI model with timeout protection and JSON repair."""

    original_length = len(webpage_content)

    if max_content_length and original_length > max_content_length:
        logger.info(
            f"原始网页内容长度 {original_length} 超过上限 {max_content_length}，执行截断"
        )
        webpage_content = webpage_content[:max_content_length]

    logger.info(
        f"开始总结网页，内容长度: {len(webpage_content)} (原始长度: {original_length})"
    )

    model_name = getattr(model, "model_name", "gpt-4o")
    if isinstance(model_name, str) and ":" in model_name:
        model_name = model_name.split(":")[-1]

    prompt_template = summarize_webpage_prompt.format(
        webpage_content="{content}", date=get_today_str()
    )
    template_tokens = count_tokens(prompt_template.replace("{content}", ""), model_name)

    # Reserve budget for completion to avoid hitting model context limits
    completion_budget = max(completion_budget, 1024)
    prompt_budget = max_input_tokens - completion_budget

    content_max_tokens = prompt_budget - template_tokens - 500

    if content_max_tokens < 1000:
        logger.warning(
            f"Token budget too low after template/completion deduction: {content_max_tokens} tokens. "
            f"Increasing to 1000 tokens minimum."
        )
        content_max_tokens = 1000

    content_tokens = count_tokens(webpage_content, model_name)
    logger.info(
        f"Token analysis: Template={template_tokens}, Content={content_tokens}, "
        f"Max allowed for content={content_max_tokens}, Total limit={max_input_tokens}"
    )

    if content_tokens > content_max_tokens:
        webpage_content = truncate_content_by_tokens_preserving_urls(
            webpage_content, content_max_tokens, model_name
        )

    def build_prompt(content: str) -> tuple[str, int]:
        prompt_content_local = summarize_webpage_prompt.format(
            webpage_content=content, date=get_today_str()
        )
        return prompt_content_local, count_tokens(prompt_content_local, model_name)

    prompt_content, final_tokens = build_prompt(webpage_content)
    logger.info(
        f"Final prompt token count: {final_tokens} / {prompt_budget} (input budget), completion budget={completion_budget}"
    )

    allowed_prompt_tokens = max(prompt_budget - 200, 1000)
    if final_tokens > allowed_prompt_tokens:
        # Truncate again based on the remaining budget minus template
        adjusted_content_max = max(allowed_prompt_tokens - template_tokens - 200, 500)
        logger.warning(
            f"Prompt tokens {final_tokens} exceed allowed {allowed_prompt_tokens}, truncating content to ~{adjusted_content_max} tokens"
        )
        webpage_content = truncate_content_by_tokens_preserving_urls(
            webpage_content, adjusted_content_max, model_name
        )
        prompt_content, final_tokens = build_prompt(webpage_content)
        logger.info(
            f"Recomputed prompt token count after truncation: {final_tokens} / {allowed_prompt_tokens}"
        )

    raw_content = ""

    try:
        # 1. 直接调用模型获取文本响应
        logger.info("正在调用 LLM 进行总结...")
        summary_response = await asyncio.wait_for(
            model.ainvoke([HumanMessage(content=prompt_content)]),
            timeout=timeout_seconds,
        )

        raw_content = summary_response.content
        logger.info("LLM 总结响应生成完毕")
        # logger.debug(f"LLM 原始响应内容 (Raw Output):\n{raw_content}")

        summary_obj = None

        # 2. 尝试解析 JSON
        import re
        import json

        # 清理 Markdown
        clean_content = re.sub(r"^```json\s*", "", raw_content)
        clean_content = re.sub(r"^```\s*", "", clean_content)
        clean_content = re.sub(r"\s*```$", "", clean_content)
        clean_content = clean_content.strip()

        try:
            data = json.loads(clean_content)

            # === 关键修复：在校验前规范化数据类型 ===
            # data = _normalize_summary_data(data)
            # ====================================

            summary_obj = Summary(**data)
            logger.debug("JSON 解析及类型转换成功")

        except (json.JSONDecodeError, TypeError, Exception) as json_err:
            # 捕获所有解析错误（包括 Pydantic 的 ValidationError）
            # 3. 解析失败，调用 LLM 进行修复
            logger.warning(f"初次处理失败: {json_err}。正在尝试调用 LLM 修复...")

            repaired_data = await repair_json_using_llm(
                model, raw_content, str(json_err)
            )

            # === 关键修复：修复后的数据也要规范化 ===
            # repaired_data = _normalize_summary_data(repaired_data)
            # ====================================

            summary_text = repaired_data.get("summary", "Summary generation failed.")
            excerpts_text = repaired_data.get("key_excerpts", ["No excerpts."])

            summary_obj = Summary(summary=summary_text, key_excerpts=excerpts_text)

        # 4. 格式化输出
        # 处理 key_excerpts 是列表的情况
        excerpts_content = summary_obj.key_excerpts
        if isinstance(excerpts_content, list):
            # 将列表转换为带编号的字符串，或者用换行符连接
            excerpts_str = "\n".join([f"- {item}" for item in excerpts_content])
        else:
            excerpts_str = str(excerpts_content)
        formatted_summary = (
            f"<summary>\n{summary_obj.summary}\n</summary>\n\n"
            f"<key_excerpts>\n{summary_obj.key_excerpts}\n</key_excerpts>"
        )

        logger.info("网页总结流程成功完成")
        return formatted_summary

    except asyncio.TimeoutError:
        logger.warning(f"总结任务超时 ({timeout_seconds}s)")
        return webpage_content[:1000] + "... (Timed out)"

    except Exception as e:
        error_text = str(e)
        context_overflow = "maximum context length" in error_text or "token count exceeds" in error_text

        if allow_retry_on_overflow and context_overflow:
            safe_prompt_budget = max(max_input_tokens - completion_budget, 1000)
            conservative_content_tokens = max(
                int((safe_prompt_budget - template_tokens) * 0.6), 500
            )

            logger.warning(
                f"Detected context/token overflow, retrying summarization with ~{conservative_content_tokens} content tokens"
            )

            truncated_content = truncate_content_by_tokens_preserving_urls(
                webpage_content, conservative_content_tokens, model_name
            )

            return await summarize_webpage(
                model,
                truncated_content,
                max_content_length=max_content_length,
                max_input_tokens=max_input_tokens,
                completion_budget=completion_budget,
                timeout_seconds=timeout_seconds,
                allow_retry_on_overflow=False,
            )

        logger.error(f"Summarization failed completely: {str(e)}")
        logger.exception("完整错误堆栈如下:")

        # 保底处理
        fallback_text = raw_content if raw_content else webpage_content[:1000]
        # 简单清理一下 JSON 符号，让它看起来像文本
        fallback_text = (
            fallback_text.replace("{", "")
            .replace("}", "")
            .replace('"summary":', "")
            .replace('"key_excerpts":', "\nKey Excerpts:")
        )
        return f"Summary (Fallback): {fallback_text[:2000]}..."


##########################
# Reflection Tool Utils
##########################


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


##########################
# MCP Utils
##########################


async def get_mcp_access_token(
    supabase_token: str,
    base_mcp_url: str,
) -> Optional[Dict[str, Any]]:
    """Exchange Supabase token for MCP access token using OAuth token exchange.

    Args:
        supabase_token: Valid Supabase authentication token
        base_mcp_url: Base URL of the MCP server

    Returns:
        Token data dictionary if successful, None if failed
    """
    try:
        # Prepare OAuth token exchange request data
        form_data = {
            "client_id": "mcp_default",
            "subject_token": supabase_token,
            "grant_type": "urn:ietf:params:oauth:grant-type:token-exchange",
            "resource": base_mcp_url.rstrip("/") + "/mcp",
            "subject_token_type": "urn:ietf:params:oauth:token-type:access_token",
        }

        # Execute token exchange request
        async with aiohttp.ClientSession() as session:
            token_url = base_mcp_url.rstrip("/") + "/oauth/token"
            headers = {"Content-Type": "application/x-www-form-urlencoded"}

            async with session.post(
                token_url, headers=headers, data=form_data
            ) as response:
                if response.status == 200:
                    # Successfully obtained token
                    token_data = await response.json()
                    return token_data
                else:
                    # Log error details for debugging
                    response_text = await response.text()
                    logger.error(f"Token exchange failed: {response_text}")

    except Exception as e:
        logger.error(f"Error during token exchange: {e}")

    return None


async def get_tokens(config: RunnableConfig):
    """Retrieve stored authentication tokens with expiration validation.

    Args:
        config: Runtime configuration containing thread and user identifiers

    Returns:
        Token dictionary if valid and not expired, None otherwise
    """
    store = get_store()

    # Extract required identifiers from config
    thread_id = config.get("configurable", {}).get("thread_id")
    if not thread_id:
        return None

    user_id = config.get("metadata", {}).get("owner")
    if not user_id:
        return None

    # Retrieve stored tokens
    tokens = await store.aget((user_id, "tokens"), "data")
    if not tokens:
        return None

    # Check token expiration
    expires_in = tokens.value.get("expires_in")  # seconds until expiration
    created_at = tokens.created_at  # datetime of token creation
    current_time = datetime.now(timezone.utc)
    expiration_time = created_at + timedelta(seconds=expires_in)

    if current_time > expiration_time:
        # Token expired, clean up and return None
        await store.adelete((user_id, "tokens"), "data")
        return None

    return tokens.value


async def set_tokens(config: RunnableConfig, tokens: dict[str, Any]):
    """Store authentication tokens in the configuration store.

    Args:
        config: Runtime configuration containing thread and user identifiers
        tokens: Token dictionary to store
    """
    store = get_store()

    # Extract required identifiers from config
    thread_id = config.get("configurable", {}).get("thread_id")
    if not thread_id:
        return

    user_id = config.get("metadata", {}).get("owner")
    if not user_id:
        return

    # Store the tokens
    await store.aput((user_id, "tokens"), "data", tokens)


async def fetch_tokens(config: RunnableConfig) -> dict[str, Any]:
    """Fetch and refresh MCP tokens, obtaining new ones if needed.

    Args:
        config: Runtime configuration with authentication details

    Returns:
        Valid token dictionary, or None if unable to obtain tokens
    """
    # Try to get existing valid tokens first
    current_tokens = await get_tokens(config)
    if current_tokens:
        return current_tokens

    # Extract Supabase token for new token exchange
    supabase_token = config.get("configurable", {}).get("x-supabase-access-token")
    if not supabase_token:
        return None

    # Extract MCP configuration
    mcp_config = config.get("configurable", {}).get("mcp_config")
    if not mcp_config or not mcp_config.get("url"):
        return None

    # Exchange Supabase token for MCP tokens
    mcp_tokens = await get_mcp_access_token(supabase_token, mcp_config.get("url"))
    if not mcp_tokens:
        return None

    # Store the new tokens and return them
    await set_tokens(config, mcp_tokens)
    return mcp_tokens


def wrap_mcp_authenticate_tool(tool: StructuredTool) -> StructuredTool:
    """Wrap MCP tool with comprehensive authentication and error handling.

    Args:
        tool: The MCP structured tool to wrap

    Returns:
        Enhanced tool with authentication error handling
    """
    original_coroutine = tool.coroutine

    async def authentication_wrapper(**kwargs):
        """Enhanced coroutine with MCP error handling and user-friendly messages."""

        def _find_mcp_error_in_exception_chain(
            exc: BaseException,
        ) -> Optional["McpError"]:
            """Recursively search for MCP errors in exception chains."""
            if isinstance(exc, McpError):
                return exc

            # Handle ExceptionGroup (Python 3.11+) by checking attributes
            if hasattr(exc, "exceptions"):
                for sub_exception in exc.exceptions:
                    if found_error := _find_mcp_error_in_exception_chain(sub_exception):
                        return found_error
            return None

        try:
            # Execute the original tool functionality
            return await original_coroutine(**kwargs)

        except BaseException as original_error:
            # Search for MCP-specific errors in the exception chain
            # MCP support check
            if McpError is None:
                raise original_error
            mcp_error = _find_mcp_error_in_exception_chain(original_error)
            if not mcp_error:
                # Not an MCP error, re-raise the original exception
                raise original_error

            # Handle MCP-specific error cases
            error_details = mcp_error.error
            error_code = getattr(error_details, "code", None)
            error_data = getattr(error_details, "data", None) or {}

            # Check for authentication/interaction required error
            if error_code == -32003:  # Interaction required error code
                message_payload = error_data.get("message", {})
                error_message = "Required interaction"

                # Extract user-friendly message if available
                if isinstance(message_payload, dict):
                    error_message = message_payload.get("text") or error_message

                # Append URL if provided for user reference
                if url := error_data.get("url"):
                    error_message = f"{error_message} {url}"

                raise ToolException(error_message) from original_error

            # For other MCP errors, re-raise the original
            raise original_error

    # Replace the tool's coroutine with our enhanced version
    tool.coroutine = authentication_wrapper
    return tool


async def load_mcp_tools(
    config: RunnableConfig,
    existing_tool_names: set[str],
) -> list[BaseTool]:
    """Load and configure MCP (Model Context Protocol) tools with authentication.

    Args:
        config: Runtime configuration containing MCP server details
        existing_tool_names: Set of tool names already in use to avoid conflicts

    Returns:
        List of configured MCP tools ready for use
    """
    configurable = Configuration.from_runnable_config(config)

    # Step 1: Handle authentication if required
    if configurable.mcp_config and configurable.mcp_config.auth_required:
        mcp_tokens = await fetch_tokens(config)
    else:
        mcp_tokens = None

    # Step 2: Validate configuration requirements
    config_valid = (
        configurable.mcp_config
        and configurable.mcp_config.url
        and configurable.mcp_config.tools
        and (mcp_tokens or not configurable.mcp_config.auth_required)
    )

    if not config_valid:
        return []

    # Step 3: Set up MCP server connection
    server_url = configurable.mcp_config.url.rstrip("/") + "/mcp"

    # Configure authentication headers if tokens are available
    auth_headers = None
    if mcp_tokens:
        auth_headers = {"Authorization": f"Bearer {mcp_tokens['access_token']}"}

    mcp_server_config = {
        "server_1": {
            "url": server_url,
            "headers": auth_headers,
            "transport": "streamable_http",
        }
    }
    # TODO: When Multi-MCP Server support is merged in OAP, update this code

    # Step 4: Load tools from MCP server
    try:
        if MultiServerMCPClient is None:
            # MCP adapters not installed
            return []
        client = MultiServerMCPClient(mcp_server_config)
        available_mcp_tools = await client.get_tools()
    except Exception:
        # If MCP server connection fails, return empty list
        return []

    # Step 5: Filter and configure tools
    configured_tools = []
    for mcp_tool in available_mcp_tools:
        # Skip tools with conflicting names
        if mcp_tool.name in existing_tool_names:
            warnings.warn(
                f"MCP tool '{mcp_tool.name}' conflicts with existing tool name - skipping"
            )
            continue

        # Only include tools specified in configuration
        if mcp_tool.name not in set(configurable.mcp_config.tools):
            continue

        # Wrap tool with authentication handling and add to list
        enhanced_tool = wrap_mcp_authenticate_tool(mcp_tool)
        configured_tools.append(enhanced_tool)

    return configured_tools


##########################
# Topic Truncation Utils
##########################


def truncate_topic_for_logging(topic: str, max_chars: int = 10) -> str:
    """将研究主题截断为日志友好的简短形式。

    Args:
        topic: 原始研究主题
        max_chars: 最大字符数（默认10）

    Returns:
        截断后的主题，超过长度时添加省略号
    """
    # 移除多余空白
    cleaned = topic.strip()

    # 如果长度符合要求，直接返回
    if len(cleaned) <= max_chars:
        return cleaned

    # 截断并添加省略号
    return cleaned[: max_chars - 3] + "..."


##########################
# Tool Utils
##########################


async def get_search_tool(search_api: SearchAPI):
    """Configure and return search tools based on the specified API provider.

    Args:
        search_api: The search API provider to use (Anthropic, OpenAI, Tavily, or None)

    Returns:
        List of configured search tool objects for the specified provider
    """
    if search_api == SearchAPI.ANTHROPIC:
        # Anthropic's native web search with usage limits
        return [{"type": "web_search_20250305", "name": "web_search", "max_uses": 5}]

    elif search_api == SearchAPI.OPENAI:
        # OpenAI's web search preview functionality
        return [{"type": "web_search_preview"}]

    elif search_api == SearchAPI.TAVILY or is_jdcloud_search_api(search_api):
        # Configure Tavily search tool with metadata
        search_tool = tavily_search
        search_tool.metadata = {
            **(search_tool.metadata or {}),
            "type": "search",
            "name": "web_search",
            "provider": search_api.value,
        }
        return [search_tool]

    elif search_api == SearchAPI.NONE:
        # No search functionality configured
        return []

    # Default fallback for unknown search API types
    return []


async def get_all_tools(config: RunnableConfig):
    """Assemble complete toolkit including research, search, and MCP tools.

    Args:
        config: Runtime configuration specifying search API and MCP settings

    Returns:
        List of all configured and available tools for research operations
    """
    # Start with core research tools
    tools = [tool(ResearchComplete), think_tool]

    # Add configured search tools
    configurable = Configuration.from_runnable_config(config)

    # Select search tool based on configuration
    search_api = SearchAPI(get_config_value(configurable.search_api))
    search_tools = await get_search_tool(search_api)
    tools.extend(search_tools)
    logger.info(f"🔍 [Tools] Added search tools, count={len(search_tools)}")

    # Track existing tool names to prevent conflicts
    existing_tool_names = {
        tool.name if hasattr(tool, "name") else tool.get("name", "web_search")
        for tool in tools
    }

    # Add MCP tools if configured
    mcp_tools = await load_mcp_tools(config, existing_tool_names)
    tools.extend(mcp_tools)

    return tools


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


##########################
# Token Limit Exceeded Utils
##########################


def is_token_limit_exceeded(exception: Exception, model_name: str = None) -> bool:
    """Determine if an exception indicates a token/context limit was exceeded.

    Args:
        exception: The exception to analyze
        model_name: Optional model name to optimize provider detection

    Returns:
        True if the exception indicates a token limit was exceeded, False otherwise
    """
    error_str = str(exception).lower()

    # Step 1: Determine provider from model name if available
    provider = None
    if model_name:
        model_str = str(model_name).lower()
        if model_str.startswith("openai:"):
            provider = "openai"
        elif model_str.startswith("anthropic:"):
            provider = "anthropic"
        elif model_str.startswith("gemini:") or model_str.startswith("google:"):
            provider = "gemini"

    # Step 2: Check provider-specific token limit patterns
    if provider == "openai":
        return _check_openai_token_limit(exception, error_str)
    elif provider == "anthropic":
        return _check_anthropic_token_limit(exception, error_str)
    elif provider == "gemini":
        return _check_gemini_token_limit(exception, error_str)

    # Step 3: If provider unknown, check all providers
    return (
        _check_openai_token_limit(exception, error_str)
        or _check_anthropic_token_limit(exception, error_str)
        or _check_gemini_token_limit(exception, error_str)
    )


def _check_openai_token_limit(exception: Exception, error_str: str) -> bool:
    """Check if exception indicates OpenAI token limit exceeded."""
    # Analyze exception metadata
    exception_type = str(type(exception))
    class_name = exception.__class__.__name__
    module_name = getattr(exception.__class__, "__module__", "")

    # Check if this is an OpenAI exception
    is_openai_exception = (
        "openai" in exception_type.lower() or "openai" in module_name.lower()
    )

    # Check for typical OpenAI token limit error types
    is_request_error = class_name in ["BadRequestError", "InvalidRequestError"]

    if is_openai_exception and is_request_error:
        # Look for token-related keywords in error message
        token_keywords = ["token", "context", "length", "maximum context", "reduce"]
        if any(keyword in error_str for keyword in token_keywords):
            return True

    # Check for specific OpenAI error codes
    if hasattr(exception, "code") and hasattr(exception, "type"):
        error_code = getattr(exception, "code", "")
        error_type = getattr(exception, "type", "")

        if (
            error_code == "context_length_exceeded"
            or error_type == "invalid_request_error"
        ):
            return True

    return False


def _check_anthropic_token_limit(exception: Exception, error_str: str) -> bool:
    """Check if exception indicates Anthropic token limit exceeded."""
    # Analyze exception metadata
    exception_type = str(type(exception))
    class_name = exception.__class__.__name__
    module_name = getattr(exception.__class__, "__module__", "")

    # Check if this is an Anthropic exception
    is_anthropic_exception = (
        "anthropic" in exception_type.lower() or "anthropic" in module_name.lower()
    )

    # Check for Anthropic-specific error patterns
    is_bad_request = class_name == "BadRequestError"

    if is_anthropic_exception and is_bad_request:
        # Anthropic uses specific error messages for token limits
        if "prompt is too long" in error_str:
            return True

    return False


def _check_gemini_token_limit(exception: Exception, error_str: str) -> bool:
    """Check if exception indicates Google/Gemini token limit exceeded."""
    # Analyze exception metadata
    exception_type = str(type(exception))
    class_name = exception.__class__.__name__
    module_name = getattr(exception.__class__, "__module__", "")

    # Check if this is a Google/Gemini exception
    is_google_exception = (
        "google" in exception_type.lower() or "google" in module_name.lower()
    )

    # Check for Google-specific resource exhaustion errors
    is_resource_exhausted = class_name in [
        "ResourceExhausted",
        "GoogleGenerativeAIFetchError",
    ]

    if is_google_exception and is_resource_exhausted:
        return True

    # Check for specific Google API resource exhaustion patterns
    if "google.api_core.exceptions.resourceexhausted" in exception_type.lower():
        return True

    return False


# NOTE: This may be out of date or not applicable to your models. Please update this as needed.
MODEL_TOKEN_LIMITS = {
    "openai:gpt-4.1-mini": 1047576,
    "openai:gpt-4.1-nano": 1047576,
    "openai:gpt-4.1": 1047576,
    "openai:gpt-4o-mini": 128000,
    "openai:gpt-4o": 128000,
    "openai:o4-mini": 200000,
    "openai:o3-mini": 200000,
    "openai:o3": 200000,
    "openai:o3-pro": 200000,
    "openai:o1": 200000,
    "openai:o1-pro": 200000,
    "openai:Kimi-K2-0905-jcloud": 262144,
    "openai:Kimi-K2-0905": 262144,
    "openai:Qwen3-235B-A22B": 65536,
    "openai:DeepSeek-V3.2": 65536,
    "anthropic:claude-opus-4": 200000,
    "anthropic:claude-sonnet-4": 200000,
    "anthropic:claude-3-7-sonnet": 200000,
    "anthropic:claude-3-5-sonnet": 200000,
    "anthropic:claude-3-5-haiku": 200000,
    "google:gemini-1.5-pro": 2097152,
    "google:gemini-1.5-flash": 1048576,
    "google:gemini-pro": 32768,
    "cohere:command-r-plus": 128000,
    "cohere:command-r": 128000,
    "cohere:command-light": 4096,
    "cohere:command": 4096,
    "mistral:mistral-large": 32768,
    "mistral:mistral-medium": 32768,
    "mistral:mistral-small": 32768,
    "mistral:mistral-7b-instruct": 32768,
    "ollama:codellama": 16384,
    "ollama:llama2:70b": 4096,
    "ollama:llama2:13b": 4096,
    "ollama:llama2": 4096,
    "ollama:mistral": 32768,
    "bedrock:us.amazon.nova-premier-v1:0": 1000000,
    "bedrock:us.amazon.nova-pro-v1:0": 300000,
    "bedrock:us.amazon.nova-lite-v1:0": 300000,
    "bedrock:us.amazon.nova-micro-v1:0": 128000,
    "bedrock:us.anthropic.claude-3-7-sonnet-20250219-v1:0": 200000,
    "bedrock:us.anthropic.claude-sonnet-4-20250514-v1:0": 200000,
    "bedrock:us.anthropic.claude-opus-4-20250514-v1:0": 200000,
    "anthropic.claude-opus-4-1-20250805-v1:0": 200000,
}

MODEL_INPUT_TOKEN_LIMITS = {
    "openai:gpt-5": 272000,
}


def get_model_token_limit(model_string):
    """Look up the token limit for a specific model.

    Args:
        model_string: The model identifier string to look up

    Returns:
        Token limit as integer if found, None if model not in lookup table
    """
    # Search through known model token limits
    for model_key, token_limit in MODEL_TOKEN_LIMITS.items():
        if model_key in model_string:
            return token_limit

    # Model not found in lookup table
    return None


def get_model_input_token_limit(model_string):
    """Look up the input token limit for a specific model, if known.

    Args:
        model_string: The model identifier string to look up

    Returns:
        Input token limit as integer if found, None otherwise
    """
    for model_key, token_limit in MODEL_INPUT_TOKEN_LIMITS.items():
        if model_key in model_string:
            return token_limit
    return None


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


##########################
# Misc Utils
##########################


def get_today_str() -> str:
    """Get current date formatted for display in prompts and outputs.

    Returns:
        Human-readable date string in format like 'Mon Jan 15, 2024'
    """
    now = datetime.now()
    return f"{now:%a} {now:%b} {now.day}, {now:%Y}"


def get_config_value(value):
    """Extract value from configuration, handling enums and None values."""
    if value is None:
        return None
    if isinstance(value, str):
        return value
    elif isinstance(value, dict):
        return value
    else:
        return value.value


def get_api_key_for_model(model_name: str, config: RunnableConfig):
    """Get API key for a specific model from environment or config."""
    should_get_from_config = os.getenv("GET_API_KEYS_FROM_CONFIG", "false")
    model_name = model_name.lower()
    if should_get_from_config.lower() == "true":
        api_keys = config.get("configurable", {}).get("apiKeys", {})
        if not api_keys:
            return None
        if model_name.startswith("openai:"):
            return api_keys.get("OPENAI_API_KEY")
        elif model_name.startswith("anthropic:"):
            return api_keys.get("ANTHROPIC_API_KEY")
        elif model_name.startswith("google"):
            return api_keys.get("GOOGLE_API_KEY")
        return None
    else:
        if model_name.startswith("openai:"):
            return os.getenv("OPENAI_API_KEY")
        elif model_name.startswith("anthropic:"):
            return os.getenv("ANTHROPIC_API_KEY")
        elif model_name.startswith("google"):
            return os.getenv("GOOGLE_API_KEY")
        return None


def _parse_tavily_api_keys(value: Any) -> list[str]:
    """Normalize Tavily key collections from env/config into a deduplicated list."""
    if value is None:
        return []

    raw_values: list[str] = []
    if isinstance(value, str):
        raw_values = re.split(r"[\s,;]+", value)
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            raw_values.extend(_parse_tavily_api_keys(item))
    else:
        raw_values = [str(value)]

    keys: list[str] = []
    seen: set[str] = set()
    for raw in raw_values:
        key = str(raw or "").strip()
        if not key or key in seen:
            continue
        seen.add(key)
        keys.append(key)
    return keys


def get_tavily_api_keys(config: Optional[RunnableConfig] = None) -> list[str]:
    """Get one or more Tavily API keys from environment or config."""
    should_get_from_config = os.getenv("GET_API_KEYS_FROM_CONFIG", "false")
    if should_get_from_config.lower() == "true":
        api_keys = (config or {}).get("configurable", {}).get("apiKeys", {})
        if not api_keys:
            return []
        return _parse_tavily_api_keys(
            api_keys.get("TAVILY_API_KEYS") or api_keys.get("TAVILY_API_KEY")
        )

    return _parse_tavily_api_keys(
        os.getenv("TAVILY_API_KEYS") or os.getenv("TAVILY_API_KEY")
    )


def _select_tavily_api_keys_for_request(api_keys: list[str]) -> list[str]:
    """Rotate Tavily keys in round-robin order for the next request."""
    if not api_keys:
        return []
    if len(api_keys) == 1:
        return list(api_keys)

    with _TAVILY_KEY_ROTATION_LOCK:
        start_index = next(_TAVILY_KEY_ROTATION_COUNTER) % len(api_keys)

    return api_keys[start_index:] + api_keys[:start_index]


def _mask_tavily_api_key(api_key: str) -> str:
    """Mask a Tavily API key for safe logs."""
    key = str(api_key or "").strip()
    if len(key) <= 10:
        return key[:3] + "..."
    return f"{key[:12]}...{key[-6:]}"


def get_tavily_api_key(config: RunnableConfig):
    """Get the next Tavily API key from the rotation pool."""
    keys = get_tavily_api_keys(config)
    ordered_keys = _select_tavily_api_keys_for_request(keys)
    return ordered_keys[0] if ordered_keys else None
