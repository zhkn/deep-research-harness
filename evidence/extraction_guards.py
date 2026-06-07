"""Evidence extraction guardrail helpers.

证据事实抽取的预算、清洗和截断 JSON 恢复辅助函数。
"""

from __future__ import annotations

import re
from typing import Any

from core.model_clients import get_model_input_token_limit, get_model_token_limit
from core.shared_utils import load_json_relaxed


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
    """Estimate a conservative fact cap for dense JSON extraction prompts."""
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


__all__ = [
    "compute_compact_fact_limit",
    "compute_fact_extraction_chunk_budget",
    "compute_safe_evidence_chunk_tokens",
    "compute_safe_fact_limit",
    "extract_partial_array_objects",
    "sanitize_text_for_evidence_extraction",
    "strip_source_registry_blocks",
]
