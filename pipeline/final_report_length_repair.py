"""Length repair orchestration for final reports.

最终报告长度修复编排 helper。
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Any

from report.rendering import extract_report_sections
from report.sections import identify_underfilled_report_sections

from pipeline.final_report_repair import (
    run_incremental_expansion,
    run_section_budget_repair,
)
from pipeline.final_report_text import split_sources_section

logger = logging.getLogger("DeepResearch")


async def apply_length_repairs(
    *,
    final_report_content: str,
    target_min_chars: int,
    expand_rounds: int,
    used_deterministic_report: bool,
    report_contract: dict[str, Any] | None,
    section_evidence_packs_text: str,
    structured_findings_guardrails: str,
    reference_list: str,
    model_name: str,
    configurable_model: Any,
    writer_model_config: dict[str, Any],
    reference_lines: list[str],
    underfilled_section_finder: Callable[..., list[dict[str, Any]]] | None = None,
    section_repair_runner: Callable[..., Awaitable[dict[str, Any]]] | None = None,
    expansion_runner: Callable[..., Awaitable[dict[str, Any]]] | None = None,
    repair_logger: logging.Logger | None = None,
) -> str:
    """Apply section-budget repair and incremental expansion when needed.

    按需执行章节预算补写和增量扩写。
    """

    active_logger = repair_logger or logger
    active_underfilled_finder = (
        underfilled_section_finder or identify_underfilled_report_sections
    )
    active_section_repair_runner = section_repair_runner or run_section_budget_repair
    active_expansion_runner = expansion_runner or run_incremental_expansion

    if target_min_chars <= 0 or used_deterministic_report:
        return final_report_content

    if report_contract is not None:
        underfilled_sections = active_underfilled_finder(
            final_report_content,
            report_contract,
            minimum_fill_ratio=0.68,
            minimum_shortfall_chars=450,
        )
        if underfilled_sections:
            current_body, _ = split_sources_section(final_report_content)
            active_logger.info(
                "最终报告章节预算不足，启用章节级补写: sections=%d current_chars=%d target_chars=%d",
                len(underfilled_sections),
                len(current_body),
                target_min_chars,
            )
            current_sections = extract_report_sections(final_report_content)
            try:
                repair_result = await active_section_repair_runner(
                    current_body=current_body,
                    underfilled_sections=underfilled_sections,
                    rendered_sections=current_sections,
                    section_evidence_packs_text=section_evidence_packs_text,
                    structured_findings_guardrails=structured_findings_guardrails,
                    reference_list=reference_list,
                    model_name=model_name,
                    configurable_model=configurable_model,
                    writer_model_config=writer_model_config,
                    reference_lines=reference_lines,
                )
                if repair_result["changed"]:
                    final_report_content = str(repair_result["report_content"])
                else:
                    active_logger.warning("最终报告章节预算修复未解析到有效补写内容")
            except Exception as section_repair_error:
                active_logger.warning(
                    "最终报告章节预算修复失败，保留当前版本: %s",
                    section_repair_error,
                )

    if expand_rounds <= 0:
        return final_report_content

    current_body, _ = split_sources_section(final_report_content)
    if len(current_body) < target_min_chars:
        active_logger.info(
            "最终报告正文偏短，启用扩写: current_chars=%d target_chars=%d rounds=%d",
            len(current_body),
            target_min_chars,
            expand_rounds,
        )
    try:
        expansion_result = await active_expansion_runner(
            final_report_content=final_report_content,
            target_min_chars=target_min_chars,
            expand_rounds=expand_rounds,
            section_evidence_packs_text=section_evidence_packs_text,
            structured_findings_guardrails=structured_findings_guardrails,
            reference_list=reference_list,
            model_name=model_name,
            configurable_model=configurable_model,
            writer_model_config=writer_model_config,
            reference_lines=reference_lines,
        )
        if expansion_result["changed"]:
            final_report_content = str(expansion_result["report_content"])
        elif expansion_result["stopped_reason"] == "empty_response":
            active_logger.warning("最终报告扩写返回空内容，停止扩写")
        elif expansion_result["stopped_reason"] == "no_valid_supplements":
            active_logger.warning("最终报告增量扩写未解析到有效补充内容，停止扩写")
    except Exception as expand_error:
        active_logger.warning(
            "最终报告扩写失败，保留原始版本: %s",
            expand_error,
        )
    return final_report_content
