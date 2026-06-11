"""Finalization and verification handoff for final reports.

最终报告定稿与校验交接 helper。
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Any

from researcher_loop_utils import extract_urls_from_text

from pipeline.final_report_finalization import finalize_report_for_verification
from pipeline.final_report_verification import run_report_verification_repairs
from report.rendering import format_user_facing_report

logger = logging.getLogger("DeepResearch")


async def finalize_and_verify_report(
    *,
    final_report_content: str,
    reference_lines: list[str],
    allowed_report_context: str,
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
    finalizer: Callable[..., dict[str, Any]] | None = None,
    formatter: Callable[[str], str] | None = None,
    verification_repair_runner: Callable[..., Awaitable[dict[str, Any]]]
    | Callable[..., dict[str, Any]]
    | None = None,
    url_extractor: Callable[[str], list[str]] | None = None,
    handoff_logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Finalize, repair, verify, and return final report handoff state.

    完成定稿、修复、校验和 URL 统计，并返回最终报告交接状态。
    """

    active_logger = handoff_logger or logger
    active_finalizer = finalizer or finalize_report_for_verification
    active_formatter = formatter or format_user_facing_report
    active_verification_repair_runner = (
        verification_repair_runner or run_report_verification_repairs
    )
    active_url_extractor = url_extractor or extract_urls_from_text

    finalization_result = active_finalizer(
        final_report_content=final_report_content,
        reference_lines=reference_lines,
        allowed_report_context=allowed_report_context,
    )
    if int(finalization_result["removed_after_expansion"]) > 0:
        active_logger.warning(
            "最终报告在定稿阶段移除了疑似未锚定细节段落: removed=%d",
            int(finalization_result["removed_after_expansion"]),
        )
    if int(finalization_result["invalid_marker_count"]) > 0:
        active_logger.warning(
            "最终报告清除了未解析的伪引用标记: count=%d",
            int(finalization_result["invalid_marker_count"]),
        )
    if int(finalization_result["invalid_numeric_ref_count"]) > 0:
        active_logger.warning(
            "最终报告清除了无效数字引用: count=%d",
            int(finalization_result["invalid_numeric_ref_count"]),
        )

    current_report_content = str(finalization_result["report_content"])
    active_logger.info(
        "最终报告引用统计: body_reference_count=%d sources_section_lines=%d",
        int(finalization_result["final_reference_count"]),
        int(finalization_result["sources_section_line_count"]),
    )
    current_report_content = active_formatter(current_report_content)

    verification_repair_result = active_verification_repair_runner(
        final_report_content=current_report_content,
        report_contract=report_contract,
        current_report_verifier=current_report_verifier,
        report_verifier_enabled=report_verifier_enabled,
        final_report_allow_global_length_rewrite=final_report_allow_global_length_rewrite,
        final_report_single_repair=final_report_single_repair,
        used_deterministic_report=used_deterministic_report,
        target_min_chars=target_min_chars,
        section_evidence_packs_text=section_evidence_packs_text,
        structured_findings_guardrails=structured_findings_guardrails,
        reference_list=reference_list,
        model_name=model_name,
        configurable_model=configurable_model,
        writer_model_config=writer_model_config,
        reference_lines=reference_lines,
        repair_logger=active_logger,
    )
    if hasattr(verification_repair_result, "__await__"):
        verification_repair_result = await verification_repair_result

    verified_report_content = str(verification_repair_result["report_content"])
    report_verification = dict(verification_repair_result["report_verification"])
    report_urls_after = active_url_extractor(verified_report_content)
    if report_urls_after:
        active_logger.info(
            "最终报告URL补齐完成: report_urls=%d",
            len(report_urls_after),
        )

    return {
        "final_report_content": verified_report_content,
        "report_verification": report_verification,
        "report_urls_after": report_urls_after,
        "finalization_metrics": {
            "final_reference_count": int(finalization_result["final_reference_count"]),
            "sources_section_line_count": int(
                finalization_result["sources_section_line_count"]
            ),
            "removed_after_expansion": int(
                finalization_result["removed_after_expansion"]
            ),
            "invalid_marker_count": int(finalization_result["invalid_marker_count"]),
            "invalid_numeric_ref_count": int(
                finalization_result["invalid_numeric_ref_count"]
            ),
        },
    }
