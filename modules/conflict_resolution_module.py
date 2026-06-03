"""Evidence conflict resolution utilities.

证据冲突消解模块。
"""

from __future__ import annotations

import re
from typing import Any, Literal

from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from core.state import AgentState
from modules.source_quality_module import score_source_quality


CONFLICT_PATTERNS = re.compile(
    r"delay|delayed|until|may|might|争议|冲突|延迟|推迟|可能|尚无|未披露",
    re.IGNORECASE,
)


def resolve_evidence_conflicts(facts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Resolve conflicts by entity and prefer stronger source quality."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for fact in facts or []:
        entity = str(fact.get("entity") or "").strip()
        if not entity:
            continue
        grouped.setdefault(entity, []).append(fact)

    conflicts: list[dict[str, Any]] = []
    for entity, items in grouped.items():
        if len(items) < 2:
            continue
        text = " ".join(str(item.get("claim", "") or "") for item in items)
        if not CONFLICT_PATTERNS.search(text):
            continue
        ranked = sorted(
            items,
            key=lambda item: score_source_quality({"url": item.get("source", ""), "claim": item.get("claim", "")}).composite,
            reverse=True,
        )
        conflicts.append(
            {
                "entity": entity,
                "fact_ids": [str(item.get("fact_id") or "") for item in items],
                "preferred_source": str(ranked[0].get("source") or ""),
                "conflict_reason": "Sources describe materially different timing, certainty, or outcome.",
                "uncertainty": "Keep both sides visible unless stronger primary-source evidence settles the point.",
            }
        )
    return conflicts


async def conflict_resolution(
    state: AgentState,
    config: RunnableConfig,
) -> Command[Literal["structured_findings_generation"]]:
    """Attach structured conflict resolution before findings generation."""
    conflicts = resolve_evidence_conflicts(state.get("evidence_facts", []) or [])
    return Command(
        goto="structured_findings_generation",
        update={
            "resolved_conflicts": conflicts,
            "conflict_notes": [
                f"{item['entity']}: {item['conflict_reason']}" for item in conflicts
            ],
        },
    )
