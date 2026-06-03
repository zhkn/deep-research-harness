"""Researcher main-loop helper functions.

研究员主循环 helper。
"""

from __future__ import annotations

from typing import Any

from core.token_utils import count_tokens, truncate_content_preserving_head_tail
from researcher_loop_utils import (
    looks_like_planning_only_response,
    merge_raw_note_fragments,
)
from modules.researcher_trace import emit_researcher_trace


def truncate_tool_observation(
    content: str,
    model_name: str,
    hard_limit_tokens: int = 6000,
) -> str:
    """Keep source links while truncating oversized tool outputs.

    截断工具原始输出，避免研究循环上下文膨胀导致模型超长。
    """
    text = str(content or "")
    if not text.strip():
        return text
    if count_tokens(text, model_name) <= hard_limit_tokens:
        return text
    truncated = truncate_content_preserving_head_tail(
        text, hard_limit_tokens, model_name
    )
    return (
        truncated.rstrip()
        + "\n\n[Truncated] 工具输出过长，已截断以防止上下文超限；请基于保留证据继续分析。"
    )


def extend_researcher_raw_notes(
    existing_raw_notes: list[str] | None,
    messages: list[Any] | None,
) -> list[str]:
    """Preserve researcher evidence across loop iterations.

    跨研究循环迭代保留 raw notes，同时避免 prompt 膨胀。
    """
    return merge_raw_note_fragments(existing_raw_notes, messages, max_fragments=80)


def should_retry_missing_tool_calls(
    retry_count: int,
    max_retries: int,
    tool_call_iterations: int,
    in_repair_mode: bool,
    response_content: str,
) -> bool:
    """Decide whether to ask the model once more when no tool call is emitted.

    决定无 tool call 时是否值得再追问一次模型。
    """
    if max_retries <= 0 or retry_count >= max_retries:
        return False
    if in_repair_mode or tool_call_iterations > 0:
        return False
    content = str(response_content or "").strip()
    if looks_like_planning_only_response(content):
        return True
    if content and len(content) >= 24:
        return False
    return True


def compute_context_input_budget(
    input_limit: int,
    output_buffer: int,
) -> int:
    """Cap usable context budget to keep researcher calls responsive.

    计算研究员可用输入上下文预算。
    """
    remaining_budget = max(24000, input_limit - output_buffer - 4000)
    hard_cap = max(32000, int(input_limit * 0.35))
    return min(remaining_budget, hard_cap)


def emit_search_observation_assessment(
    researcher_id: str,
    role: str,
    search_tool_calls: int,
    low_signal_search_calls: int,
    search_observation_summaries: list[dict[str, Any]],
    next_action: str,
) -> None:
    """Emit a summarized trace event for search observation quality.

    输出本轮搜索观察质量的汇总 trace。
    """
    if search_tool_calls <= 0:
        return
    total_urls = 0
    total_sources = 0
    domains = []
    titles = []
    seen_domains = set()
    seen_titles = set()
    for item in search_observation_summaries:
        if not isinstance(item, dict):
            continue
        total_urls += int(item.get("url_count", 0) or 0)
        total_sources += int(item.get("source_count", 0) or 0)
        for domain in item.get("domains", []) or []:
            domain = str(domain or "").strip()
            if not domain or domain in seen_domains:
                continue
            seen_domains.add(domain)
            domains.append(domain)
            if len(domains) >= 6:
                break
        for title in item.get("titles_preview", []) or []:
            title = str(title or "").strip()
            if not title or title in seen_titles:
                continue
            seen_titles.add(title)
            titles.append(title)
            if len(titles) >= 4:
                break
    emit_researcher_trace(
        researcher_id,
        role,
        "search_observation_assessment",
        search_tool_calls=search_tool_calls,
        low_signal_calls=low_signal_search_calls,
        url_count=total_urls,
        source_count=total_sources,
        top_domains=domains,
        source_titles=titles,
        next_action=next_action,
    )
