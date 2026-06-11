"""Report contract generation orchestration.

最终报告契约生成编排 helper。
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Any

from report.contract import (
    parse_report_contract_payload,
    report_contract_looks_misaligned,
)

logger = logging.getLogger("DeepResearch")


async def generate_report_contract_with_plan(
    *,
    research_brief: str,
    section_evidence_packs: dict[str, Any],
    precomputed_report_contract: dict[str, Any],
    parallel_sections_enabled: bool,
    min_chars: int,
    final_report_section_timeout_seconds: int,
    structured_findings_excerpt: str,
    structured_findings_guardrails: str,
    evidence_summary_excerpt: str,
    section_overview_excerpt: str,
    reference_list_text: str,
    report_blueprint: str,
    delivery_mode: str,
    coverage_ratio: float,
    fact_source_count: int,
    reference_count: int,
    hard_evidence_gap: bool,
    fallback_contract_builder: Callable[[str, list[str], int], dict[str, Any]],
    report_plan_builder: Callable[..., dict[str, Any]],
    contract_prompt_template: str,
    date_provider: Callable[[], str],
    report_writer: Callable[..., Awaitable[str]] | Callable[..., str],
    contract_parser: Callable[[str, list[str], int], dict[str, Any] | None]
    | None = None,
    misalignment_checker: Callable[[str, dict[str, Any]], bool] | None = None,
    contract_logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Generate a report contract and its matching report plan.

    生成最终报告契约，并同步构造对应 report_plan。
    """

    active_logger = contract_logger or logger
    active_contract_parser = contract_parser or parse_report_contract_payload
    active_misalignment_checker = (
        misalignment_checker or report_contract_looks_misaligned
    )
    available_keys = list(section_evidence_packs.keys())
    fallback_contract = fallback_contract_builder(
        research_brief,
        available_keys,
        min_chars,
    )

    def build_plan(contract: dict[str, Any]) -> dict[str, Any]:
        return report_plan_builder(
            contract,
            delivery_mode=delivery_mode,
            section_evidence_packs=section_evidence_packs,
            coverage_ratio=coverage_ratio,
            fact_source_count=fact_source_count,
            reference_count=reference_count,
            hard_evidence_gap=hard_evidence_gap,
        )

    if precomputed_report_contract.get("sections"):
        contract = dict(precomputed_report_contract)
        if active_misalignment_checker(research_brief, contract):
            active_logger.warning("预生成报告契约与用户请求不匹配，回退到本地短答契约")
            contract = fallback_contract
        return {
            "contract": contract,
            "report_plan": build_plan(contract),
        }

    if not parallel_sections_enabled:
        return {
            "contract": fallback_contract,
            "report_plan": build_plan(fallback_contract),
        }

    contract_prompt = contract_prompt_template.format(
        research_brief=research_brief,
        structured_findings=structured_findings_excerpt,
        structured_findings_guardrails=structured_findings_guardrails,
        evidence_summary=evidence_summary_excerpt,
        section_evidence_overview=section_overview_excerpt,
        reference_list=reference_list_text,
        report_blueprint=report_blueprint,
        date=date_provider(),
    )
    try:
        raw_contract_result = report_writer(
            prompt=contract_prompt,
            log_label="最终报告契约生成",
            timeout_seconds=min(final_report_section_timeout_seconds, 180),
        )
        if hasattr(raw_contract_result, "__await__"):
            raw_contract_result = await raw_contract_result
        parsed_contract = active_contract_parser(
            str(raw_contract_result),
            available_keys,
            min_chars,
        )
        if parsed_contract:
            contract = parsed_contract
            if active_misalignment_checker(research_brief, contract):
                active_logger.warning("模型报告契约与用户请求不匹配，回退到本地短答契约")
                contract = fallback_contract
            else:
                active_logger.info(
                    "最终报告契约生成成功: sections=%d",
                    len(contract.get("sections") or []),
                )
            return {
                "contract": contract,
                "report_plan": build_plan(contract),
            }
        active_logger.warning("最终报告契约解析失败，使用默认契约")
    except Exception as contract_error:
        active_logger.warning("最终报告契约生成失败，使用默认契约: %s", contract_error)

    return {
        "contract": fallback_contract,
        "report_plan": build_plan(fallback_contract),
    }
