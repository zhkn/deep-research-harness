"""Evidence reduce payload helpers.

证据 reduce 阶段的 payload 辅助函数。
"""

from __future__ import annotations

from core.token_utils import truncate_content_by_tokens
from evidence.coverage import normalize_source_url


def normalize_fact_payload(fact: dict, model_name: str) -> dict:
    """Normalize and truncate a fact for reduce prompts.

    规范化并裁剪用于 reduce prompt 的事实 payload。
    """

    claim = str(fact.get("claim", "")).strip()
    if claim:
        claim = truncate_content_by_tokens(claim, 120, model_name)
    entity = str(fact.get("entity", "")).strip()
    if entity:
        entity = truncate_content_by_tokens(entity, 20, model_name)
    time_value = str(fact.get("time", "")).strip()
    if time_value:
        time_value = truncate_content_by_tokens(time_value, 20, model_name)
    value = str(fact.get("value", "")).strip()
    if value:
        value = truncate_content_by_tokens(value, 8, model_name)
    unit = str(fact.get("unit", "")).strip()
    if unit:
        unit = truncate_content_by_tokens(unit, 8, model_name)
    source = normalize_source_url(str(fact.get("source", "")).strip()) or str(
        fact.get("source", "")
    ).strip()
    if source:
        source = truncate_content_by_tokens(source, 32, model_name)
    return {
        "fact_id": fact.get("fact_id", ""),
        "claim": claim,
        "entity": entity,
        "time": time_value,
        "value": value,
        "unit": unit,
        "source": source,
    }


def chunk_list(items: list[object], chunk_size: int) -> list[list[object]]:
    """Split a list into fixed-size chunks.

    将列表按固定大小拆分。
    """

    if chunk_size <= 0:
        return [items]
    return [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]


def dedupe_list(items: list[str]) -> list[str]:
    """Deduplicate non-empty strings while preserving order.

    按原顺序去重非空字符串。
    """

    seen = set()
    result = []
    for item in items:
        value = str(item or "").strip()
        if not value or value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def build_cluster_summaries(clusters: list[dict]) -> list[dict]:
    """Build compact cluster summaries for coverage prompts.

    构建用于 coverage prompt 的紧凑 cluster 摘要。
    """

    summaries = []
    for cluster in clusters:
        summaries.append(
            {
                "cluster_id": cluster.get("cluster_id", ""),
                "topic": cluster.get("topic", ""),
                "sources": (cluster.get("sources") or [])[:3],
                "fact_ids": (cluster.get("fact_ids") or [])[:5],
            }
        )
    return summaries
