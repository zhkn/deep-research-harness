"""Token counting and truncation helpers."""

import logging
import re
from typing import Optional

import tiktoken

logger = logging.getLogger("DeepResearch")


def count_tokens(text: str, model_name: str = "gpt-4o") -> int:
    """Count the number of tokens in a text string for a specific model."""

    try:
        encoding = tiktoken.encoding_for_model(model_name)
        return len(encoding.encode(text))
    except Exception:
        encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text))


def truncate_content_by_tokens(
    content: str,
    max_tokens: int,
    model_name: str = "gpt-4o",
) -> str:
    """Truncate content to fit within a maximum token limit."""

    try:
        encoding = tiktoken.encoding_for_model(model_name)
    except Exception:
        encoding = tiktoken.get_encoding("cl100k_base")

    tokens = encoding.encode(content)
    if len(tokens) <= max_tokens:
        return content

    truncated_tokens = tokens[:max_tokens]
    truncated_content = encoding.decode(truncated_tokens)

    logger.info(
        "Content truncated from %s to %s tokens (reduced %s chars to %s chars)",
        len(tokens),
        max_tokens,
        len(content),
        len(truncated_content),
    )

    return truncated_content


def split_content_by_tokens(
    content: str,
    max_tokens: int,
    model_name: str = "gpt-4o",
) -> list[str]:
    """按 token 上限切分文本，保留全部内容。"""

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
    """按 token 上限切分文本，支持相邻 chunk 重叠。"""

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
    """Compute the map-reduce trigger threshold based on model context."""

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
    """Truncate long content by preserving both the head and the tail."""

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
    """Truncate content while preserving URLs in a compact block."""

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


__all__ = [
    "compute_map_reduce_threshold",
    "count_tokens",
    "split_content_by_tokens",
    "split_content_by_tokens_with_overlap",
    "truncate_content_by_tokens",
    "truncate_content_by_tokens_preserving_urls",
    "truncate_content_preserving_head_tail",
]
