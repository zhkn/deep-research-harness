"""Evidence fact extraction helpers.

证据事实抽取辅助函数。
"""

from __future__ import annotations

from typing import Any

from core.shared_utils import extract_json_object_from_text, load_json_relaxed
from core.token_utils import count_tokens, split_content_by_tokens
from evidence.extraction_guards import extract_partial_array_objects
from evidence.coverage import normalize_source_url


def split_text_by_tokens(text: str, max_tokens: int, model_name: str) -> list[str]:
    """Split text into paragraph-preserving token chunks.

    按 token 预算拆分文本，并尽量保留段落边界。
    """

    paragraphs = [p for p in text.split("\n\n") if p.strip()]
    chunks = []
    current_parts = []
    current_tokens = 0
    for paragraph in paragraphs:
        paragraph_tokens = count_tokens(paragraph, model_name)
        if paragraph_tokens > max_tokens:
            paragraph_parts = split_content_by_tokens(
                paragraph, max_tokens, model_name
            )
        else:
            paragraph_parts = [paragraph]
        for part in paragraph_parts:
            part_tokens = count_tokens(part, model_name)
            if current_parts and current_tokens + part_tokens > max_tokens:
                chunks.append("\n\n".join(current_parts))
                current_parts = [part]
                current_tokens = part_tokens
                continue
            current_parts.append(part)
            current_tokens += part_tokens
    if current_parts:
        chunks.append("\n\n".join(current_parts))
    return chunks or [text]


def select_representative_chunk_indexes(
    total_chunks: int,
    max_chunks: int,
) -> list[int]:
    """Pick evenly spaced chunk indexes for bounded extraction.

    从分块中选择均匀分布的代表性索引。
    """

    if total_chunks <= 0 or max_chunks <= 0:
        return []
    if total_chunks <= max_chunks:
        return list(range(total_chunks))
    if max_chunks == 1:
        return [total_chunks - 1]
    step = (total_chunks - 1) / max(max_chunks - 1, 1)
    indexes = {0, total_chunks - 1}
    for idx in range(1, max_chunks - 1):
        indexes.add(int(round(idx * step)))
    return sorted(indexes)[:max_chunks]


def normalize_fact_entries(
    fact_items: list[object], chunk_id: str, max_items: int
) -> list[dict]:
    """Normalize structured or parsed fact objects into dictionaries.

    将结构化对象或解析出的 fact 条目统一为 dict，并补齐 fact_id。
    """

    facts: list[dict] = []
    for fact_idx, fact in enumerate(fact_items[:max_items], start=1):
        if isinstance(fact, dict):
            if not fact.get("fact_id"):
                fact["fact_id"] = f"F{chunk_id}-{fact_idx:03d}"
            facts.append(fact)
            continue

        fact_obj = fact
        if not getattr(fact_obj, "fact_id", None):
            setattr(fact_obj, "fact_id", f"F{chunk_id}-{fact_idx:03d}")
        facts.append(fact_obj.model_dump())
    return facts


def parse_fact_response(
    raw_content: str, chunk_id: str, max_items: int
) -> list[dict]:
    """Parse raw model fallback content into fact dictionaries.

    从非结构化模型输出中解析 facts 数组。
    """

    json_str = extract_json_object_from_text(raw_content, marker="facts")
    if json_str:
        data = load_json_relaxed(json_str)
        if isinstance(data, dict):
            fact_items = data.get("facts", [])
            if isinstance(fact_items, list):
                return normalize_fact_entries(fact_items, chunk_id, max_items)

    partial_items = extract_partial_array_objects(
        raw_content,
        field_name="facts",
        max_items=max_items,
    )
    if partial_items:
        return normalize_fact_entries(partial_items, chunk_id, max_items)
    return []


def dedupe_facts(facts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate facts by claim, normalized source, entity, time, and value.

    按 claim、规范化来源、实体、时间和值去重。
    """

    seen = set()
    deduped = []
    for fact in facts:
        claim = str(fact.get("claim", "")).strip()
        source_raw = str(fact.get("source", "")).strip()
        source = normalize_source_url(source_raw) or source_raw
        entity = str(fact.get("entity", "")).strip()
        time_value = str(fact.get("time", "")).strip()
        value = str(fact.get("value", "")).strip()
        unit = str(fact.get("unit", "")).strip()
        key = (claim, source, entity, time_value, value, unit)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(fact)
    return deduped
