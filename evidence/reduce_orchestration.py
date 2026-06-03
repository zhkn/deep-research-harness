"""Evidence reduce and coverage orchestration helpers.

证据 reduce 与 coverage 的 LLM 编排辅助函数。
"""

from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.messages import HumanMessage

from core.model_clients import invoke_with_timeout_and_retries
from evidence.reduce_payloads import build_cluster_summaries, chunk_list
from prompts.templates import (
    evidence_coverage_prompt,
    evidence_coverage_sections_prompt,
    evidence_summary_merge_prompt,
)

logger = logging.getLogger("DeepResearch")


async def merge_batch_summaries(
    batch_summaries: list[str],
    summary_model: Any,
    summary_batch_size: int,
    timeout_seconds: int,
    timeout_retries: int,
) -> str:
    """Merge batch summaries through the configured summary model.

    使用摘要模型合并批次摘要。
    """

    summaries = [s for s in batch_summaries if s.strip()]
    if not summaries:
        return ""
    if len(summaries) == 1:
        return summaries[0]

    batch_size = max(2, summary_batch_size)
    current = summaries
    while len(current) > 1:
        next_round = []
        for group in chunk_list(current, batch_size):
            group_text = "\n".join(f"- {s}" for s in group)
            prompt = evidence_summary_merge_prompt.format(batch_summaries=group_text)
            try:
                response = await invoke_with_timeout_and_retries(
                    lambda: summary_model.ainvoke([HumanMessage(content=prompt)]),
                    timeout_seconds=timeout_seconds,
                    max_retries=timeout_retries,
                    log_label="证据摘要合并",
                )
                merged = str(response.summary or "").strip()
            except Exception as exc:
                logger.exception("证据摘要合并失败: %s", exc)
                merged = "\n".join(group)
            next_round.append(merged)
        current = next_round
    return current[0]


async def extract_coverage_sections(
    research_brief: str,
    sections_model: Any,
    fallback_dimension_sections: list[str],
    timeout_seconds: int,
    timeout_retries: int,
) -> list[str]:
    """Extract target coverage sections from a research brief.

    从研究 brief 中提取 coverage 章节。
    """

    if not research_brief.strip():
        return fallback_dimension_sections
    prompt = evidence_coverage_sections_prompt.format(research_brief=research_brief)
    try:
        response = await invoke_with_timeout_and_retries(
            lambda: sections_model.ainvoke([HumanMessage(content=prompt)]),
            timeout_seconds=timeout_seconds,
            max_retries=timeout_retries,
            log_label="覆盖章节提取",
        )
        sections = [s.strip() for s in response.sections if s.strip()]
        if len(sections) < 4:
            for item in fallback_dimension_sections:
                if item not in sections:
                    sections.append(item)
                if len(sections) >= 4:
                    break
        return sections
    except Exception as exc:
        logger.exception("覆盖章节提取失败: %s", exc)
        return fallback_dimension_sections


async def build_coverage_matrix(
    clusters: list[dict],
    sections: list[str],
    research_brief: str,
    coverage_model: Any,
    coverage_clusters_per_batch: int,
    timeout_seconds: int,
    timeout_retries: int,
) -> dict:
    """Build a coverage matrix from evidence clusters.

    基于 evidence clusters 构建 coverage matrix。
    """

    if not clusters:
        return {}

    cluster_summaries = build_cluster_summaries(clusters)
    batch_size = max(50, coverage_clusters_per_batch)
    coverage = {}
    for batch in chunk_list(cluster_summaries, batch_size):
        clusters_json = json.dumps(batch, ensure_ascii=False)
        sections_text = "\n".join(f"- {s}" for s in sections) if sections else "自动提取"
        prompt = evidence_coverage_prompt.format(
            research_brief=research_brief,
            sections=sections_text,
            clusters_json=clusters_json,
        )
        try:
            response = await invoke_with_timeout_and_retries(
                lambda: coverage_model.ainvoke([HumanMessage(content=prompt)]),
                timeout_seconds=timeout_seconds,
                max_retries=timeout_retries,
                log_label="覆盖矩阵生成",
            )
            partial = response.coverage_matrix or {}
            for section, ids in partial.items():
                if section not in coverage:
                    coverage[section] = []
                for cluster_id in ids or []:
                    if cluster_id not in coverage[section]:
                        coverage[section].append(cluster_id)
        except Exception as exc:
            logger.exception("覆盖矩阵生成失败: %s", exc)
            continue
    return coverage
