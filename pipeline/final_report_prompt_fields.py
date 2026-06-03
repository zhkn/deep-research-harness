"""Prompt field truncation and budget helpers for final report generation.

最终报告 prompt 字段裁剪和预算压缩 helper。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from core.token_utils import (
    count_tokens,
    truncate_content_by_tokens,
    truncate_content_by_tokens_preserving_urls,
    truncate_content_preserving_head_tail,
)


def truncate_prompt_field(
    text: str,
    token_limit: int,
    strategy: str,
    model_name: str,
) -> str:
    """Truncate one prompt field with the requested strategy.

    按指定策略裁剪单个 prompt 字段。
    """
    if token_limit <= 0:
        return ""
    if strategy == "preserve_urls":
        return truncate_content_by_tokens_preserving_urls(
            text, token_limit, model_name
        )
    if strategy == "head_tail":
        return truncate_content_preserving_head_tail(
            text, token_limit, model_name
        )
    return truncate_content_by_tokens(
        text, token_limit, model_name
    )


def apply_prompt_field_caps(
    prompt_fields: dict[str, dict[str, Any]],
    prompt_budget: int | None,
    model_name: str,
) -> None:
    """Apply per-field soft caps to prompt field text in place.

    原地应用 prompt 字段软上限。
    """
    if not prompt_budget:
        return
    for field in prompt_fields.values():
        text = field["text"]
        if not text:
            continue
        cap_limit = int(prompt_budget * field["cap_ratio"])
        cap_limit = max(field["cap_min"], min(field["cap_max"], cap_limit))
        if count_tokens(text, model_name) > cap_limit:
            field["text"] = truncate_prompt_field(
                text,
                cap_limit,
                field["strategy"],
                model_name,
            )


def compact_prompt_fields_to_budget(
    prompt_fields: dict[str, dict[str, Any]],
    prompt_budget: int | None,
    model_name: str,
    build_base_prompt: Callable[[str], str],
) -> int | None:
    """Compact prompt fields until the base prompt fits the budget.

    压缩 prompt 字段，直到基础 prompt 进入预算。
    """
    if not prompt_budget:
        return None

    apply_prompt_field_caps(prompt_fields, prompt_budget, model_name)
    reserved_findings_tokens = max(1500, int(prompt_budget * 0.2))
    target_base_tokens = max(2000, prompt_budget - reserved_findings_tokens)
    base_prompt_tokens = None
    for _ in range(12):
        base_prompt = build_base_prompt("")
        base_prompt_tokens = count_tokens(base_prompt, model_name)
        if base_prompt_tokens <= target_base_tokens:
            return base_prompt_tokens

        candidate_name = None
        candidate_tokens = 0
        for name, field in prompt_fields.items():
            text = field["text"]
            if not text:
                continue
            current_tokens = count_tokens(text, model_name)
            if current_tokens <= field["min_tokens"]:
                continue
            if current_tokens > candidate_tokens:
                candidate_name = name
                candidate_tokens = current_tokens

        if not candidate_name:
            return base_prompt_tokens

        field = prompt_fields[candidate_name]
        next_limit = max(field["min_tokens"], int(candidate_tokens * 0.8))
        if next_limit >= candidate_tokens:
            return base_prompt_tokens
        field["text"] = truncate_prompt_field(
            field["text"],
            next_limit,
            field["strategy"],
            model_name,
        )
    return base_prompt_tokens
