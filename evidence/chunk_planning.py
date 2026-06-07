"""Fact extraction chunk planning helpers.

事实抽取分块规划辅助函数。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from core.token_utils import count_tokens
from evidence.extraction_guards import (
    compute_fact_extraction_chunk_budget,
    sanitize_text_for_evidence_extraction,
)
from evidence.extraction import (
    select_representative_chunk_indexes,
    split_text_by_tokens,
)


@dataclass(frozen=True)
class FactExtractionChunkPlan:
    """Chunk selection plan for evidence fact extraction.

    证据事实抽取的分块选择计划。
    """

    extraction_text: str
    raw_chunks: list[str]
    selected_chunk_indexes: list[int]
    max_chunk_tokens: int
    min_chunk_tokens: int


def plan_fact_extraction_chunks(
    *,
    raw_notes_text: str,
    notes_text: str,
    existing_facts: list[dict],
    configurable: object,
    model_name: str,
    fact_max_tokens: int,
    logger: logging.Logger | None = None,
) -> FactExtractionChunkPlan:
    """Choose text and sampled chunks for fact extraction.

    选择事实抽取使用的文本和采样分块。
    """

    active_logger = logger or logging.getLogger("DeepResearch")
    max_chunk_tokens = compute_fact_extraction_chunk_budget(
        configurable.evidence_synthesis_chunk_tokens,
        model_name,
        fact_max_tokens,
    )
    min_chunk_tokens = 600
    extraction_text = raw_notes_text
    raw_notes_tokens = count_tokens(raw_notes_text, model_name) if raw_notes_text else 0
    notes_tokens = count_tokens(notes_text, model_name) if notes_text else 0
    if raw_notes_tokens >= 12000 and notes_text:
        extraction_text = notes_text
        active_logger.info(
            "raw_notes 过大，切换为 notes 做事实抽取以提升速度: raw_tokens=%s notes_tokens=%s",
            raw_notes_tokens,
            notes_tokens,
        )

    extraction_notes_text = (
        sanitize_text_for_evidence_extraction(extraction_text) or extraction_text
    )
    raw_chunks = split_text_by_tokens(
        extraction_notes_text,
        max_chunk_tokens,
        model_name,
    )

    max_extraction_chunks = 8 if not existing_facts else 6
    selected_chunk_indexes = list(range(len(raw_chunks)))
    if len(raw_chunks) > max_extraction_chunks:
        selected_chunk_indexes = select_representative_chunk_indexes(
            len(raw_chunks),
            max_extraction_chunks,
        )
        active_logger.info(
            "事实抽取启用分块采样: total_chunks=%s sampled=%s",
            len(raw_chunks),
            len(selected_chunk_indexes),
        )

    return FactExtractionChunkPlan(
        extraction_text=extraction_text,
        raw_chunks=raw_chunks,
        selected_chunk_indexes=selected_chunk_indexes,
        max_chunk_tokens=max_chunk_tokens,
        min_chunk_tokens=min_chunk_tokens,
    )
