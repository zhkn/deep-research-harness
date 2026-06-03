"""Claim grounding checks for final reports.

最终报告 claim grounding 校验。
"""

from __future__ import annotations

import re
from typing import Any, Literal

from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from core.state import AgentState


def _sentences(text: str) -> list[str]:
    parts = re.split(r"[。！？.!?]\s*", str(text or ""))
    return [part.strip() for part in parts if len(part.strip()) >= 4]


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,}|[\u4e00-\u9fff]{2,8}|\d{4}", str(text or "").lower()))


def compute_claim_grounding_metrics(report_text: str, facts: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute lightweight claim grounding metrics."""
    report_sentences = _sentences(report_text)
    fact_tokens = [_tokens(str(fact.get("claim", "") or "")) for fact in facts if isinstance(fact, dict)]
    supported = 0
    unsupported = 0
    for sentence in report_sentences:
        sentence_tokens = _tokens(sentence)
        if not sentence_tokens:
            continue
        match = any(len(sentence_tokens & tokens) >= max(2, min(4, len(tokens))) for tokens in fact_tokens if tokens)
        if match:
            supported += 1
        else:
            unsupported += 1
    total = supported + unsupported
    return {
        "supported_claim_count": supported,
        "unsupported_claim_count": unsupported,
        "grounding_ratio": round(supported / total, 3) if total else 0.0,
    }


async def claim_grounding_check(
    state: AgentState,
    config: RunnableConfig,
) -> Command[Literal["__end__"]]:
    """Attach grounding metrics after report drafting when used as a graph node."""
    metrics = compute_claim_grounding_metrics(
        str(state.get("final_report", "") or ""),
        state.get("evidence_facts", []) or [],
    )
    return Command(goto="__end__", update={"claim_grounding": metrics})
