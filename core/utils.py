"""Utility functions and helpers for the Deep Research agent."""

import logging
import os
import re
from typing import Any
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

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

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from core.configuration import Configuration, SearchAPI
from core.token_utils import (
    compute_map_reduce_threshold,
    count_tokens,
    split_content_by_tokens,
    split_content_by_tokens_with_overlap,
    truncate_content_by_tokens,
    truncate_content_by_tokens_preserving_urls,
    truncate_content_preserving_head_tail,
)
from core.shared_utils import (
    _summarize_exception_message,
    coerce_optional_dict,
    describe_exception_for_logs,
    extract_json_object_from_text,
    get_config_value,
    get_today_str,
    load_json_relaxed,
    normalize_mode_name,
    safe_ratio,
    strip_markdown_code_fences,
)
from core.model_clients import (
    get_api_key_for_model,
    get_model_input_token_limit,
    get_model_token_limit,
    invoke_with_timeout_and_retries,
    is_output_length_error,
    is_token_limit_exceeded,
    is_transient_model_error,
    repair_json_using_llm,
)
from core.search_clients import (
    SEARCH_CONCURRENCY_LIMIT,
    SEARCH_QUERY_NOISE_TERMS,
    SUMMARIZATION_CONCURRENCY_LIMIT,
    TAVILY_SEARCH_DESCRIPTION,
    _build_zero_hit_retry_queries,
    _mask_tavily_api_key,
    _normalize_summary_data,
    _select_tavily_api_keys_for_request,
    _simplify_zero_hit_search_query,
    get_search_tool,
    get_tavily_api_key,
    get_tavily_api_keys,
    summarize_webpage,
    tavily_search,
    tavily_search_async,
    tokenize_query_for_relevance,
    validate_url,
)
from core.mcp_clients import (
    fetch_tokens,
    get_mcp_access_token,
    get_tokens,
    load_mcp_tools,
    set_tokens,
    wrap_mcp_authenticate_tool,
)
from core.tool_protocol import (
    _normalize_tool_name,
    anthropic_websearch_called,
    extract_tool_calls_with_llm,
    get_notes_from_tool_calls,
    normalize_search_tool_args,
    normalize_think_tool_args,
    openai_websearch_called,
    parse_tool_calls_from_content,
    recover_tool_calls_from_invalid,
    remove_up_to_last_ai_message,
    think_tool,
)
from core.state import ResearchComplete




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




##########################
# Tavily Search Tool Utils
##########################
# Tavily Search Tool Utils
##########################


##########################
# Reflection Tool Utils
##########################




##########################
# MCP Utils
##########################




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
