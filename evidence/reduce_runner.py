"""Reduce execution helpers for evidence synthesis.

证据综合 reduce 执行辅助函数。
"""

from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.messages import HumanMessage

from core.model_clients import invoke_with_timeout_and_retries
from evidence.fast_synthesis import run_fast_synthesis
from prompts.templates import evidence_reduce_prompt


def ensure_minimum_coverage_sections(
    coverage_matrix: dict[str, Any],
    fallback_dimension_sections: list[str],
    minimum_sections: int = 4,
) -> dict[str, Any]:
    """Ensure the coverage matrix has enough section keys.

    确保覆盖矩阵至少包含指定数量的章节维度。
    """

    normalized = dict(coverage_matrix or {})
    if len(normalized.keys()) >= minimum_sections:
        return normalized
    for section in fallback_dimension_sections:
        normalized.setdefault(section, [])
        if len(normalized.keys()) >= minimum_sections:
            break
    return normalized


async def run_reduce_or_fast_synthesis(
    *,
    facts_payload: list[dict[str, Any]],
    facts_batches: list[list[dict[str, Any]]],
    evidence_facts: list[dict[str, Any]],
    fallback_dimension_sections: list[str],
    registry_map: dict[str, str],
    research_brief: str,
    configurable: Any,
    reduce_model: Any,
    logger: logging.Logger | None = None,
) -> tuple[str, dict[str, Any], list[str], list[dict[str, Any]], bool]:
    """Run LLM reduce when cheap enough, otherwise use fast synthesis.

    当证据规模较小时使用 LLM reduce，否则使用启发式极速综合。
    """

    active_logger = logger or logging.getLogger("DeepResearch")
    total_batches = len(facts_batches)
    use_fast_evidence_mode = total_batches >= 2 or len(facts_payload) >= 28
    reduce_retry_budget = 0

    if use_fast_evidence_mode:
        active_logger.info(
            "证据综合启用极速模式: 跳过 LLM reduce，使用启发式聚类与覆盖"
        )
        evidence_summary, coverage_matrix, conflict_notes, evidence_clusters = (
            run_fast_synthesis(
                facts_payload,
                evidence_facts,
                fallback_dimension_sections,
                registry_map,
            )
        )
        return (
            evidence_summary,
            coverage_matrix,
            conflict_notes,
            evidence_clusters,
            True,
        )

    if total_batches == 1:
        facts_json = json.dumps(facts_payload, ensure_ascii=False)
        reduce_prompt = evidence_reduce_prompt.format(
            research_brief=research_brief,
            facts_json=facts_json,
        )
        reduce_timeout_seconds = min(
            configurable.evidence_synthesis_timeout_seconds,
            240,
        )
        try:
            reduce_response = await invoke_with_timeout_and_retries(
                lambda: reduce_model.ainvoke([HumanMessage(content=reduce_prompt)]),
                timeout_seconds=reduce_timeout_seconds,
                max_retries=reduce_retry_budget,
                log_label="证据归纳与冲突检测",
            )
            return (
                reduce_response.evidence_summary,
                reduce_response.coverage_matrix or {},
                reduce_response.conflict_notes or [],
                [
                    cluster.model_dump()
                    for cluster in reduce_response.evidence_clusters
                ],
                False,
            )
        except Exception as exc:
            active_logger.exception(f"证据归纳失败，回退极速模式: {exc}")
            evidence_summary, coverage_matrix, conflict_notes, evidence_clusters = (
                run_fast_synthesis(
                    facts_payload,
                    evidence_facts,
                    fallback_dimension_sections,
                    registry_map,
                )
            )
            return (
                evidence_summary,
                coverage_matrix,
                conflict_notes,
                evidence_clusters,
                True,
            )

    active_logger.info(
        "证据综合检测到多批次证据集，强制回退极速模式: batches=%s facts=%s",
        total_batches,
        len(facts_payload),
    )
    evidence_summary, coverage_matrix, conflict_notes, evidence_clusters = (
        run_fast_synthesis(
            facts_payload,
            evidence_facts,
            fallback_dimension_sections,
            registry_map,
        )
    )
    return (
        evidence_summary,
        coverage_matrix,
        conflict_notes,
        evidence_clusters,
        True,
    )
