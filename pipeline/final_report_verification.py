"""Verification helpers for final report generation.

最终报告生成的校验辅助函数。
"""

from typing import Any

from report.sections import build_section_attempt_summary
from report.verification import build_report_verification_result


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
