"""Evidence synthesis helpers.

证据合成辅助函数。
"""

from __future__ import annotations

import json

from core.token_utils import count_tokens, truncate_content_by_tokens


def build_fast_evidence_summary(
    batch_summaries: list[str],
    model_name: str,
    max_items: int = 4,
) -> str:
    """Build a compact summary without extra model calls.

    不额外调用模型，快速生成压缩后的批次摘要。
    """

    summaries = [
        str(item or "").strip()
        for item in batch_summaries
        if str(item or "").strip()
    ]
    if not summaries:
        return ""

    lines = []
    for summary in summaries[:max_items]:
        lines.append(
            "- "
            + truncate_content_by_tokens(summary, 220, model_name).strip().lstrip("- ").strip()
        )
    if len(summaries) > max_items:
        lines.append(f"- 另有 {len(summaries) - max_items} 个批次摘要已折叠")
    return "\n".join(lines)


def chunk_facts_for_reduce(
    facts: list[dict],
    max_items_per_batch: int,
    max_batch_tokens: int,
    model_name: str,
) -> list[list[dict]]:
    """Split reduce payloads by both item count and token budget.

    按条目数和 token 预算拆分 reduce 输入。
    """

    if not facts:
        return []

    safe_item_limit = max(1, max_items_per_batch)
    safe_token_limit = max(800, max_batch_tokens)
    batches: list[list[dict]] = []
    current_batch: list[dict] = []
    current_tokens = 0

    for fact in facts:
        fact_tokens = count_tokens(json.dumps(fact, ensure_ascii=False), model_name)
        should_split = (
            current_batch
            and (
                len(current_batch) >= safe_item_limit
                or current_tokens + fact_tokens > safe_token_limit
            )
        )
        if should_split:
            batches.append(current_batch)
            current_batch = [fact]
            current_tokens = fact_tokens
            continue

        current_batch.append(fact)
        current_tokens += fact_tokens

    if current_batch:
        batches.append(current_batch)

    return batches
