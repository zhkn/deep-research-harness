"""Verification helpers for final report generation.

最终报告生成的校验辅助函数。
"""

import logging
from collections.abc import Callable
from typing import Any

from pipeline.final_report_repair import (
    prepare_single_repair_output,
    run_global_length_repair,
)
from pipeline.final_report_text import split_sources_section
from report.sections import build_section_attempt_summary
from report.verification import build_report_verification_result

logger = logging.getLogger("DeepResearch")


def effective_minimum_body_chars(
    contract: dict[str, Any],
    final_report_min_chars: int,
) -> int:
    """Compute mode-aware minimum body length.

    计算交付模式感知的正文最小长度。
    """
    if bool((contract or {}).get("compact_answer")):
        return max(0, int((contract or {}).get("target_min_chars") or 1200))
    return max(0, int(final_report_min_chars or 0))


def verify_report_output(
    report_text: str,
    report_contract: dict[str, Any],
    delivery_mode: str,
    final_report_min_chars: int,
    section_attempt_records: list[dict[str, Any]],
    rewrite_applied: bool = False,
) -> dict[str, Any]:
    """Build report verification payload with rewrite metadata.

    构建带 rewrite 元数据的报告校验结果。
    """
    verification = build_report_verification_result(
        report_text,
        report_contract,
        delivery_mode,
        minimum_body_chars=effective_minimum_body_chars(
            report_contract,
            final_report_min_chars,
        ),
        section_attempt_summary=build_section_attempt_summary(section_attempt_records),
    )
    verification["rewrite_applied"] = bool(rewrite_applied)
    return verification


def verify_current_report_output(
    report_text: str,
    report_contract: dict[str, Any],
    *,
    delivery_mode: str,
    final_report_min_chars: int,
    section_attempt_records: list[dict[str, Any]],
    rewrite_applied: bool = False,
) -> dict[str, Any]:
    """Verify a report using the current final-report generation context.

    使用当前最终报告生成上下文校验报告。
    """

    return verify_report_output(
        report_text,
        report_contract,
        delivery_mode,
        final_report_min_chars,
        section_attempt_records,
        rewrite_applied=rewrite_applied,
    )


async def run_report_verification_repairs(
    *,
    final_report_content: str,
    report_contract: dict[str, Any],
    current_report_verifier: Callable[..., dict[str, Any]],
    report_verifier_enabled: bool,
    final_report_allow_global_length_rewrite: bool,
    final_report_single_repair: bool,
    used_deterministic_report: bool,
    target_min_chars: int,
    section_evidence_packs_text: str,
    structured_findings_guardrails: str,
    reference_list: str,
    model_name: str,
    configurable_model: Any,
    writer_model_config: dict[str, Any],
    reference_lines: list[str],
    repair_logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Run post-verification repair passes and return the latest report state.

    执行报告校验后的长度修复和单次格式化修复，并返回最新报告与校验结果。
    """

    active_logger = repair_logger or logger
    current_report_content = final_report_content
    report_verification = current_report_verifier(
        current_report_content,
        report_contract,
        rewrite_applied=False,
    )
    current_body_after_verification, _ = split_sources_section(current_report_content)
    if (
        final_report_allow_global_length_rewrite
        and report_verifier_enabled
        and not used_deterministic_report
        and "report_body_below_min_chars"
        in (report_verification.get("reasons") or [])
    ):
        active_logger.warning(
            "最终报告正文仍低于目标长度，启用整稿长度修复: current_chars=%d target_chars=%d",
            len(current_body_after_verification),
            target_min_chars,
        )
        try:
            length_repair_result = await run_global_length_repair(
                final_report_content=current_report_content,
                target_min_chars=target_min_chars,
                section_evidence_packs_text=section_evidence_packs_text,
                structured_findings_guardrails=structured_findings_guardrails,
                reference_list=reference_list,
                model_name=model_name,
                configurable_model=configurable_model,
                writer_model_config=writer_model_config,
                reference_lines=reference_lines,
                current_body=current_body_after_verification,
            )
            if bool(length_repair_result["changed"]):
                current_report_content = str(length_repair_result["report_content"])
                report_verification = current_report_verifier(
                    current_report_content,
                    report_contract,
                    rewrite_applied=True,
                )
        except Exception as repair_error:
            active_logger.warning(
                "最终报告长度修复失败，保留当前版本: %s",
                repair_error,
            )
    if (
        not report_verification.get("passes", False)
        and report_verifier_enabled
        and final_report_single_repair
    ):
        single_repair_result = prepare_single_repair_output(
            final_report_content=current_report_content,
            reference_lines=reference_lines,
        )
        if bool(single_repair_result["changed"]):
            current_report_content = str(single_repair_result["report_content"])
            report_verification = current_report_verifier(
                current_report_content,
                report_contract,
                rewrite_applied=True,
            )
    return {
        "report_content": current_report_content,
        "report_verification": report_verification,
    }
