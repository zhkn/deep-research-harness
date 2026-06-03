"""Source quality scoring for evidence and search results.

来源质量评分模块。
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from core.state import AgentState


class SourceQualityScore(BaseModel):
    """Quality dimensions for a source."""

    authority: float
    freshness: float
    relevance: float
    independence: float
    bias_risk: float
    composite: float


def _domain_authority(url: str) -> float:
    domain = (urlparse(url).netloc or "").lower()
    if not domain:
        return 0.45
    if any(token in domain for token in ["sec.gov", ".gov", ".edu", "nature.com", "science.org", "who.int", "oecd.org"]):
        return 0.95
    if any(token in domain for token in ["reuters.com", "bloomberg.com", "ft.com", "wsj.com"]):
        return 0.82
    if any(token in domain for token in ["zhihu.com", "weibo.com", "baijiahao", "sohu.com", "medium.com"]):
        return 0.35
    return 0.65


def _freshness_from_text(text: str) -> float:
    years = [int(value) for value in re.findall(r"\b(20\d{2})\b", str(text or ""))]
    if not years:
        return 0.55
    latest = max(years)
    current_year = datetime.now().year
    if latest >= current_year:
        return 1.0
    if latest >= current_year - 1:
        return 0.9
    if latest >= current_year - 3:
        return 0.75
    return 0.55


def score_source_quality(source: dict[str, Any]) -> SourceQualityScore:
    """Score authority, freshness, relevance, independence and bias risk."""
    url = str(source.get("url") or source.get("source") or "").strip()
    title = str(source.get("title") or source.get("claim") or "").strip()
    query = str(source.get("query") or "").strip()
    text = " ".join([url, title, str(source.get("published_at") or ""), str(source.get("time") or "")])
    authority = _domain_authority(url)
    freshness = _freshness_from_text(text)
    relevance = 0.7 if not query else min(1.0, 0.55 + 0.15 * len(set(query.lower().split()) & set(title.lower().split())))
    independence = 0.75 if url else 0.4
    bias_risk = 1.0 - authority
    composite = (
        0.35 * authority
        + 0.25 * freshness
        + 0.2 * relevance
        + 0.1 * independence
        + 0.1 * (1.0 - bias_risk)
    )
    return SourceQualityScore(
        authority=round(authority, 3),
        freshness=round(freshness, 3),
        relevance=round(relevance, 3),
        independence=round(independence, 3),
        bias_risk=round(bias_risk, 3),
        composite=round(composite, 3),
    )


async def source_quality_scoring(
    state: AgentState,
    config: RunnableConfig,
) -> Command[Literal["conflict_resolution"]]:
    """Score source_registry entries and evidence facts after evidence synthesis."""
    registry = state.get("source_registry", []) or []
    scored = []
    for item in registry:
        if not isinstance(item, dict):
            continue
        score = score_source_quality(item)
        scored.append({**item, "source_quality": score.model_dump()})
    scored_facts = []
    for fact in state.get("evidence_facts", []) or []:
        if not isinstance(fact, dict):
            continue
        score = score_source_quality(
            {
                "url": fact.get("source", ""),
                "title": fact.get("claim", ""),
                "published_at": fact.get("time", ""),
            }
        )
        scored_facts.append({**fact, "source_quality": score.model_dump()})
    return Command(
        goto="conflict_resolution",
        update={"source_registry": scored, "evidence_facts": scored_facts},
    )
