"""Final-report node state update helpers.

最终报告节点状态返回 helper。
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from langchain_core.messages import AIMessage

from core.state import ReportVerificationResult

logger = logging.getLogger("DeepResearch")


def build_success_report_update(
    *,
    final_report_content: str,
    report_verification: dict[str, Any],
    report_contract: dict[str, Any] | None,
    report_plan: dict[str, Any] | None,
    section_attempt_records: list[dict[str, Any]],
    section_attempt_summary_builder: Callable[[list[dict[str, Any]]], dict[str, Any]],
    state: dict[str, Any],
    output_directory: str,
    cleared_state: dict[str, Any],
    report_saver: Callable[[str, dict[str, Any], str, logging.Logger], None],
    update_logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Build the node update for successful final report generation.

    为成功生成的最终报告构造 final_report_generation 节点返回状态。
    """

    active_logger = update_logger or logger
    try:
        report_saver(final_report_content, state, output_directory, active_logger)
    except Exception as error:
        active_logger.error("保存本地文件失败: %s", error)

    return {
        "final_report": final_report_content,
        "report_verification": report_verification,
        "section_attempt_summary": section_attempt_summary_builder(
            section_attempt_records
        ),
        "report_contract": report_contract,
        "report_plan": report_plan,
        "messages": [AIMessage(content=final_report_content)],
        **cleared_state,
    }


def build_failure_report_update(
    *,
    final_report_content: str,
    message_content: str,
    cleared_state: dict[str, Any],
    report_contract: dict[str, Any] | None = None,
    report_plan: dict[str, Any] | None = None,
    report_plan_builder: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    verification_mode: str | None = None,
    verification_reasons: list[str] | None = None,
) -> dict[str, Any]:
    """Build the node update for failed final report generation.

    为最终报告失败场景构造 final_report_generation 节点返回状态。
    """

    update: dict[str, Any] = {
        "final_report": final_report_content,
        "messages": [AIMessage(content=message_content)],
        **cleared_state,
    }
    if verification_reasons is not None:
        update["report_verification"] = ReportVerificationResult(
            passes=False,
            mode=verification_mode or "",
            rewrite_applied=False,
            reasons=verification_reasons,
        ).model_dump()
    if report_contract is not None:
        update["report_contract"] = report_contract
    if report_plan is not None:
        update["report_plan"] = report_plan
    elif report_contract is not None and report_plan_builder is not None:
        update["report_plan"] = report_plan_builder(report_contract)
    return update
