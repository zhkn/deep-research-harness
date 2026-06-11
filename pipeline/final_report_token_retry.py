"""Token-limit retry orchestration for final report generation.

最终报告 token 超限重试编排 helper。
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from core.token_utils import count_tokens

from pipeline.final_report_budget import compute_prompt_budget, extract_token_limits
from pipeline.final_report_prompt_fields import compact_prompt_fields_to_budget
from pipeline.final_report_prompting import truncate_findings_preserving_sources
from pipeline.final_report_state import build_failure_report_update

logger = logging.getLogger("DeepResearch")


def handle_token_limit_retry(
    *,
    error: Exception,
    model_name: str,
    current_retry: int,
    input_token_limit: int | None,
    context_token_limit: int | None,
    findings_token_limit: int,
    prompt_budget: int | None,
    max_output_tokens: int,
    prompt_fields: dict[str, dict[str, Any]],
    findings: str,
    build_base_prompt: Callable[[str], str],
    cleared_state: dict[str, Any],
    report_plan: dict[str, Any] | None,
    limit_extractor: Callable[[str], tuple[int | None, int | None, str | None]]
    | None = None,
    prompt_field_compactor: Callable[..., int | None] | None = None,
    token_counter: Callable[[str, str], int] | None = None,
    prompt_budget_computer: Callable[[int | None, int | None, int], int | None]
    | None = None,
    findings_truncator: Callable[[str, int, str], str] | None = None,
    failure_update_builder: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Prepare the next retry after a token-limit error.

    处理 token 超限后的下一轮重试状态；无法识别限制时返回失败状态。
    """

    active_limit_extractor = limit_extractor or extract_token_limits
    active_prompt_field_compactor = (
        prompt_field_compactor or compact_prompt_fields_to_budget
    )
    active_token_counter = token_counter or count_tokens
    active_prompt_budget_computer = prompt_budget_computer or compute_prompt_budget
    active_findings_truncator = findings_truncator or truncate_findings_preserving_sources
    active_failure_update_builder = failure_update_builder or build_failure_report_update

    next_retry = current_retry + 1
    next_input_token_limit = input_token_limit
    next_context_token_limit = context_token_limit
    next_findings_token_limit = findings_token_limit

    if next_retry == 1:
        if not next_input_token_limit and not next_context_token_limit:
            _, extracted_limit, limit_scope = active_limit_extractor(str(error))
            if limit_scope == "input":
                next_input_token_limit = extracted_limit
            elif limit_scope == "context":
                next_context_token_limit = extracted_limit
        if not next_input_token_limit and not next_context_token_limit:
            return {
                "should_continue": False,
                "current_retry": next_retry,
                "input_token_limit": next_input_token_limit,
                "context_token_limit": next_context_token_limit,
                "findings_token_limit": next_findings_token_limit,
                "prompt_budget": prompt_budget,
                "findings": findings,
                "failure_update": active_failure_update_builder(
                    final_report_content=(
                        "Error generating final report: Token limit exceeded, "
                        "however, we could not determine the model's maximum "
                        "context length. Please update the model map in core/utils.py "
                        f"with this information. {error}"
                    ),
                    message_content="Report generation failed due to token limits",
                    cleared_state=cleared_state,
                    report_plan=report_plan,
                ),
            }
    else:
        next_findings_token_limit = int(next_findings_token_limit * 0.9)

    base_prompt_tokens = active_prompt_field_compactor(
        prompt_fields,
        prompt_budget,
        model_name,
        build_base_prompt,
    )
    base_prompt = build_base_prompt("")
    if base_prompt_tokens is None:
        base_prompt_tokens = active_token_counter(base_prompt, model_name)

    next_prompt_budget = active_prompt_budget_computer(
        next_input_token_limit,
        next_context_token_limit,
        max_output_tokens,
    )
    next_findings_token_limit = min(
        next_findings_token_limit,
        max(1000, (next_prompt_budget or 0) - base_prompt_tokens),
    )
    if next_findings_token_limit < 1000:
        fallback_limit = next_input_token_limit or next_context_token_limit or 4000
        next_findings_token_limit = max(1000, fallback_limit // 4)

    next_findings = active_findings_truncator(
        findings,
        next_findings_token_limit,
        model_name,
    )
    return {
        "should_continue": True,
        "current_retry": next_retry,
        "input_token_limit": next_input_token_limit,
        "context_token_limit": next_context_token_limit,
        "findings_token_limit": next_findings_token_limit,
        "prompt_budget": next_prompt_budget,
        "findings": next_findings,
        "failure_update": None,
    }
