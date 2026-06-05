"""State update helpers for evidence synthesis.

证据综合状态更新辅助函数。
"""

from __future__ import annotations

from typing import Any

from evidence.coverage import (
    compute_citation_candidate_count,
    compute_fact_source_count,
    compute_section_coverage_ratio,
)


def build_evidence_execution_summary(
    existing_summary: dict[str, Any],
    *,
    coverage_matrix: dict[str, Any],
    evidence_facts: list[dict[str, Any]],
    source_registry: list[dict[str, Any]],
    fast_synthesis_triggered: bool,
    total_batches: int,
) -> dict[str, Any]:
    """Build execution summary fields owned by evidence synthesis.

    构造证据综合节点写入 execution_summary 的字段。
    """

    section_coverage_ratio = compute_section_coverage_ratio(coverage_matrix)
    fact_source_count = compute_fact_source_count(evidence_facts)
    citation_candidate_count = compute_citation_candidate_count(
        evidence_facts,
        source_registry,
    )
    summary = dict(existing_summary or {})
    summary.update(
        {
            "section_coverage_ratio": section_coverage_ratio,
            "fact_source_count": fact_source_count,
            "citation_candidate_count": citation_candidate_count,
            "fast_synthesis_triggered": bool(fast_synthesis_triggered),
            "evidence_batches": int(total_batches),
        }
    )
    return summary
