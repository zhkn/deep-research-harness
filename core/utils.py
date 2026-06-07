"""Utility functions and helpers for the Deep Research agent."""

import logging
import os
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
from core.tool_registry import get_all_tools
from evidence.extraction_guards import (
    compute_compact_fact_limit,
    compute_fact_extraction_chunk_budget,
    compute_safe_evidence_chunk_tokens,
    compute_safe_fact_limit,
    extract_partial_array_objects,
    sanitize_text_for_evidence_extraction,
    strip_source_registry_blocks,
)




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
