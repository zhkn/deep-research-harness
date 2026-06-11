"""Coverage grounding and repair orchestration for final reports.

最终报告证据覆盖与修复编排 helper。
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Any

from pipeline.final_report_grounding import (
    apply_report_grounding,
    measure_report_grounding,
)
from pipeline.final_report_repair import run_monolithic_report_repair
from report.contract import should_run_monolithic_report_repair

logger = logging.getLogger("DeepResearch")


async def apply_grounding_and_maybe_repair(
    *,
    final_report_raw_content: str,
    report_with_appendix: str,
    findings: str,
    used_deterministic_report: bool,
    used_parallel_report: bool,
    hard_evidence_gap: bool,
    coverage_threshold: float,
    evidence_clusters: list[dict[str, Any]],
    citation_map: dict[Any, Any],
    reference_lines: list[str],
    coverage_matrix: dict[str, Any],
    fact_lookup: dict[Any, Any],
    active_contract_for_repair: dict[str, Any],
    source_fact_counts: dict[Any, Any],
    build_base_prompt: Callable[[str], str],
    configurable_model: Any,
    writer_model_config: dict[str, Any],
    grounding_measurer: Callable[..., tuple[float, list[Any], int, int, int, int]]
    | None = None,
    grounding_applier: Callable[..., tuple[str, float, list[Any], int, int, int]]
    | None = None,
    monolithic_repair_decider: Callable[..., bool] | None = None,
    monolithic_repair_runner: Callable[..., Awaitable[dict[str, Any]]] | None = None,
    repair_logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Apply grounding coverage and optionally replace with monolithic repair.

    应用证据锚定补齐，并在并行稿证据不足时尝试整稿修复。
    """

    active_logger = repair_logger or logger
    active_grounding_measurer = grounding_measurer or measure_report_grounding
    active_grounding_applier = grounding_applier or apply_report_grounding
    active_repair_decider = (
        monolithic_repair_decider or should_run_monolithic_report_repair
    )
    active_repair_runner = monolithic_repair_runner or run_monolithic_report_repair

    (
        coverage_ratio,
        uncovered_clusters,
        coverage_total,
        covered_count,
        body_reference_count,
        minimum_body_references,
    ) = active_grounding_measurer(
        final_report_raw_content,
        evidence_clusters=evidence_clusters,
        citation_map=citation_map,
        reference_lines=reference_lines,
    )
    active_logger.info(
        "最终报告证据覆盖率: ratio=%.2f covered=%d total=%d mode=%s body_reference_count=%d min_body_reference_count=%d",
        coverage_ratio,
        covered_count,
        coverage_total,
        "deterministic"
        if used_deterministic_report
        else ("parallel" if used_parallel_report else "monolithic"),
        body_reference_count,
        minimum_body_references,
    )
    (
        report_with_appendix,
        coverage_ratio,
        uncovered_clusters,
        coverage_total,
        covered_count,
        body_reference_count,
    ) = active_grounding_applier(
        report_with_appendix,
        coverage_threshold_value=coverage_threshold,
        evidence_clusters=evidence_clusters,
        citation_map=citation_map,
        reference_lines=reference_lines,
        coverage_matrix=coverage_matrix,
        fact_lookup=fact_lookup,
        enforce_reference_floor=used_parallel_report,
    )

    if active_repair_decider(
        report_contract=active_contract_for_repair,
        used_parallel_report=used_parallel_report,
        hard_evidence_gap=hard_evidence_gap,
        coverage_total=coverage_total,
        coverage_ratio=coverage_ratio,
        coverage_threshold=coverage_threshold,
        body_reference_count=body_reference_count,
        minimum_body_references=minimum_body_references,
        reference_line_count=len(reference_lines),
        fact_source_count=len(source_fact_counts),
    ):
        active_logger.warning(
            "分章并行报告证据锚定明显不足，尝试整稿修复: coverage_ratio=%.2f refs=%d/%d",
            coverage_ratio,
            body_reference_count,
            minimum_body_references,
        )
        try:
            monolithic_result = await active_repair_runner(
                final_report_prompt=build_base_prompt(findings),
                configurable_model=configurable_model,
                writer_model_config=writer_model_config,
                evidence_clusters=evidence_clusters,
                citation_map=citation_map,
                reference_lines=reference_lines,
                coverage_threshold=coverage_threshold,
                coverage_matrix=coverage_matrix,
                fact_lookup=fact_lookup,
                current_body_reference_count=body_reference_count,
                current_coverage_ratio=coverage_ratio,
            )
            if bool(monolithic_result["accepted"]):
                report_with_appendix = str(monolithic_result["report_with_appendix"])
                final_report_raw_content = str(monolithic_result["raw_content"])
                used_parallel_report = False
                coverage_ratio = float(monolithic_result["coverage_ratio"])
                uncovered_clusters = list(monolithic_result["uncovered_clusters"])
                coverage_total = int(monolithic_result["coverage_total"])
                covered_count = int(monolithic_result["covered_count"])
                body_reference_count = int(monolithic_result["body_reference_count"])
                active_logger.info(
                    "整稿修复优于并行稿，采用修复结果: ratio=%.2f covered=%d total=%d body_reference_count=%d",
                    coverage_ratio,
                    covered_count,
                    coverage_total,
                    body_reference_count,
                )
            else:
                active_logger.warning(
                    "整稿修复未优于并行稿，保留并行结果: parallel_ratio=%.2f monolithic_ratio=%.2f parallel_refs=%d monolithic_refs=%d",
                    coverage_ratio,
                    float(monolithic_result["coverage_ratio"]),
                    body_reference_count,
                    int(monolithic_result["body_reference_count"]),
                )
        except Exception as monolithic_error:
            active_logger.info(
                "整稿修复不可用，继续保留并行结果: %s",
                monolithic_error,
            )

    return {
        "final_report_raw_content": final_report_raw_content,
        "report_with_appendix": report_with_appendix,
        "used_parallel_report": used_parallel_report,
        "coverage_ratio": coverage_ratio,
        "uncovered_clusters": uncovered_clusters,
        "coverage_total": coverage_total,
        "covered_count": covered_count,
        "body_reference_count": body_reference_count,
        "minimum_body_references": minimum_body_references,
    }
