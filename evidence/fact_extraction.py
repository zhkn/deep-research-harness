"""Evidence fact extraction LLM orchestration.

证据事实抽取的 LLM 调用编排。
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from langchain_core.messages import HumanMessage

from core.model_clients import (
    invoke_with_timeout_and_retries,
    is_output_length_error,
    is_transient_model_error,
)
from core.shared_utils import get_today_str
from core.token_utils import count_tokens
from evidence.extraction import normalize_fact_entries, parse_fact_response, split_text_by_tokens
from prompts.templates import evidence_fact_extraction_prompt

logger = logging.getLogger("DeepResearch")


class EvidenceExtractionNeedsSplitError(Exception):
    """Raised when a chunk should be retried with smaller slices.

    当 chunk 需要降级拆分后重试时抛出。
    """


async def run_fact_extraction(
    chunk_text: str,
    chunk_id: str,
    model: Any,
    raw_model: Any,
    log_label: str,
    max_facts_for_call: int,
    max_retries: int,
    fact_timeout_seconds: int,
) -> list[dict]:
    """Run structured fact extraction with raw fallback parsing.

    运行结构化事实抽取，并在失败时回退到原始输出解析。
    """

    prompt = evidence_fact_extraction_prompt.format(
        chunk_id=chunk_id,
        date=get_today_str(),
        raw_notes=chunk_text,
        max_facts=max_facts_for_call,
    )
    try:
        response = await invoke_with_timeout_and_retries(
            lambda: model.ainvoke([HumanMessage(content=prompt)]),
            timeout_seconds=fact_timeout_seconds,
            max_retries=max_retries,
            log_label=log_label,
        )
        return normalize_fact_entries(response.facts, chunk_id, max_facts_for_call)
    except asyncio.TimeoutError:
        raise
    except Exception as exc:
        logger.warning("%s 结构化解析失败，回退解析: %s", log_label, exc)
        should_split = is_output_length_error(exc)
        try:
            fallback_response = await invoke_with_timeout_and_retries(
                lambda: raw_model.ainvoke([HumanMessage(content=prompt)]),
                timeout_seconds=fact_timeout_seconds,
                max_retries=max_retries,
                log_label=f"{log_label}-fallback",
            )
            raw_content = (
                fallback_response
                if isinstance(fallback_response, str)
                else str(getattr(fallback_response, "content", ""))
            )
            parsed = parse_fact_response(raw_content, chunk_id, max_facts_for_call)
            if parsed:
                return parsed
            logger.warning("%s 回退解析失败，未找到有效JSON", log_label)
            should_split = True
        except Exception as fallback_error:
            should_split = should_split or is_output_length_error(
                fallback_error
            ) or is_transient_model_error(fallback_error)
            if should_split:
                logger.warning(
                    "%s 回退解析暂时失败，准备降级分块: %s",
                    log_label,
                    fallback_error,
                )
            else:
                logger.exception("%s 回退解析失败: %s", log_label, fallback_error)
        if should_split:
            raise EvidenceExtractionNeedsSplitError(log_label)
        return []


async def extract_chunk_with_backoff(
    chunk_text: str,
    chunk_id: str,
    chunk_budget: int,
    *,
    fact_model: Any,
    fallback_fact_model: Any,
    fact_raw_model: Any,
    fallback_fact_raw_model: Any,
    main_max_facts: int,
    fallback_max_facts: int,
    fact_timeout_seconds: int,
    min_chunk_tokens: int,
    model_name: str,
    use_fallback_models: bool = False,
    split_depth: int = 0,
) -> list[dict]:
    """Extract facts from a chunk, retrying once with smaller sub-chunks.

    从 chunk 抽取事实，必要时降级拆分一次后重试。
    """

    log_label = f"证据抽取[{chunk_id}]"
    model = fallback_fact_model if use_fallback_models else fact_model
    raw_model = fallback_fact_raw_model if use_fallback_models else fact_raw_model
    max_facts_for_call = fallback_max_facts if use_fallback_models else main_max_facts
    try:
        return await run_fact_extraction(
            chunk_text,
            chunk_id,
            model,
            raw_model,
            log_label,
            max_facts_for_call,
            0,
            fact_timeout_seconds,
        )
    except asyncio.TimeoutError:
        logger.warning("%s 调用超时，快速跳过该chunk", log_label)
        return []
    except EvidenceExtractionNeedsSplitError:
        split_reason = "解析失败"

    if split_depth >= 1:
        logger.warning("%s %s，达到快速失败拆分上限", log_label, split_reason)
        return []

    current_tokens = count_tokens(chunk_text, model_name)
    next_budget = max(min_chunk_tokens, min(chunk_budget // 2, current_tokens // 2))
    if current_tokens <= min_chunk_tokens or next_budget >= current_tokens:
        logger.warning("%s %s，已降至最小分块仍失败", log_label, split_reason)
        return []

    sub_chunks = split_text_by_tokens(chunk_text, next_budget, model_name)
    if len(sub_chunks) <= 1:
        logger.warning("%s %s，无法继续拆分", log_label, split_reason)
        return []

    logger.warning("%s %s，启用降级分块 (%d 段)", log_label, split_reason, len(sub_chunks))
    facts: list[dict] = []
    for sub_idx, sub_chunk in enumerate(sub_chunks, start=1):
        sub_id = f"{chunk_id}.{sub_idx}"
        try:
            facts.extend(
                await extract_chunk_with_backoff(
                    sub_chunk,
                    sub_id,
                    next_budget,
                    fact_model=fact_model,
                    fallback_fact_model=fallback_fact_model,
                    fact_raw_model=fact_raw_model,
                    fallback_fact_raw_model=fallback_fact_raw_model,
                    main_max_facts=main_max_facts,
                    fallback_max_facts=fallback_max_facts,
                    fact_timeout_seconds=fact_timeout_seconds,
                    min_chunk_tokens=min_chunk_tokens,
                    model_name=model_name,
                    use_fallback_models=True,
                    split_depth=split_depth + 1,
                )
            )
        except Exception as exc:
            logger.exception("证据抽取失败（Chunk %s）: %s", sub_id, exc)
            continue
    return facts
