"""Fact scoring and selection helpers for evidence synthesis.

证据综合的事实评分与筛选辅助函数。
"""

from __future__ import annotations

import re
from urllib.parse import urlparse

from evidence.coverage import normalize_source_url

FACT_QUALITY_THRESHOLD = 0.58
BOUNDARY_SIGNAL_PATTERNS = (
    (
        "conflict",
        re.compile(
            r"争议|分歧|冲突|相反|矛盾|反证|contradict|conflict|dispute|controvers",
            re.IGNORECASE,
        ),
    ),
    (
        "risk",
        re.compile(
            r"风险|挑战|瓶颈|警告|约束|risk|challenge|warning|constraint|headwind|downside",
            re.IGNORECASE,
        ),
    ),
    (
        "uncertainty",
        re.compile(
            r"不确定|待补充|待确认|尚无|缺失|无法|未披露|未知|不明|"
            r"uncertain|uncertainty|unknown|missing|not disclosed|not yet|open item",
            re.IGNORECASE,
        ),
    ),
    (
        "negative",
        re.compile(
            r"延迟|推迟|失败|下滑|下降|亏损|不足|未达标|未实现|不及预期|"
            r"delay|delayed|fail|failed|decline|loss|below expectation|missed target",
            re.IGNORECASE,
        ),
    ),
)


def estimate_fact_quality_score(fact: dict) -> dict:
    """估算事实质量分（相关性/权威性/时效性/信息密度）。

    Estimate heuristic fact quality score for ranking evidence value.
    """
    claim = str(fact.get("claim", "") or "")
    source_raw = str(fact.get("source", "") or "")
    source_url = normalize_source_url(source_raw)
    entity = str(fact.get("entity", "") or "")
    time_value = str(fact.get("time", "") or "")
    value = str(fact.get("value", "") or "")
    unit = str(fact.get("unit", "") or "")

    relevance = 0.55
    if entity:
        relevance += 0.15
    if claim and len(claim) >= 20:
        relevance += 0.1
    relevance = min(relevance, 1.0)

    authority = 0.45
    if source_raw in {"[Internal Data]"}:
        authority = 0.9
    elif source_url:
        domain = (urlparse(source_url).netloc or "").lower()
        if any(
            key in domain
            for key in [
                "sec.gov",
                "gov",
                "edu",
                "nature",
                "ieee",
                "who",
                "oecd",
                "worldbank",
                "science.org",
                "cell.com",
                "wiley.com",
                "springer.com",
                "sciencedirect.com",
                "doi.org",
                "acs.org",
            ]
        ):
            authority = 0.9
        elif any(key in domain for key in ["reuters", "bloomberg", "ft.com", "wsj", "economist"]):
            authority = 0.8
        elif any(
            key in domain
            for key in [
                "xueqiu.com",
                "baijiahao.baidu.com",
                "zhihu.com",
                "weibo.com",
                "bilibili.com",
                "caifuhao.eastmoney.com",
                "sohu.com",
                "163.com",
                "qq.com",
                "seekingalpha.com",
                "benzinga.com",
                "fool.com",
            ]
        ):
            authority = 0.35
        else:
            authority = 0.65

    recency = 0.5
    years = re.findall(r"\b(20\d{2})\b", f"{time_value} {claim}")
    if years:
        try:
            latest_year = max(int(y) for y in years)
            if latest_year >= 2025:
                recency = 1.0
            elif latest_year >= 2023:
                recency = 0.85
            elif latest_year >= 2021:
                recency = 0.7
            else:
                recency = 0.55
        except Exception:
            recency = 0.5

    info_density = 0.35
    if value:
        info_density += 0.2
    if unit:
        info_density += 0.1
    if claim and re.search(r"\d", claim):
        info_density += 0.2
    if len(claim) >= 40:
        info_density += 0.15
    info_density = min(info_density, 1.0)

    composite = (
        0.6 * relevance
        + 0.2 * authority
        + 0.1 * recency
        + 0.1 * info_density
    )

    return {
        "relevance": round(relevance, 3),
        "authority": round(authority, 3),
        "recency": round(recency, 3),
        "info_density": round(info_density, 3),
        "composite": round(composite, 3),
    }


def classify_boundary_fact_signals(fact: dict) -> list[str]:
    """识别需要保留的边界证据信号。

    Identify low-score facts that still matter for conflict, risk, and uncertainty.
    """
    text = " ".join(
        str(fact.get(key, "") or "").strip()
        for key in ("claim", "source", "time")
    ).lower()
    if not text:
        return []

    signals = []
    for signal, pattern in BOUNDARY_SIGNAL_PATTERNS:
        if pattern.search(text):
            signals.append(signal)
    return signals


def build_fact_identity(fact: dict) -> str:
    fact_id = str(fact.get("fact_id", "") or "").strip()
    if fact_id:
        return fact_id
    claim = str(fact.get("claim", "") or "").strip().lower()
    source = str(fact.get("source", "") or "").strip().lower()
    return f"{claim}::{source}"


def select_diverse_facts(facts: list[dict], max_items: int) -> list[dict]:
    """Keep top-ranked facts while avoiding single-source domination."""
    if max_items <= 0 or len(facts) <= max_items:
        return facts

    selected: list[dict] = []
    deferred: list[dict] = []
    seen_sources = set()
    seen_entities = set()
    seen_claim_signatures = set()
    diversity_floor = max(6, max_items // 3)

    for item in facts:
        source = normalize_source_url(str(item.get("source", "") or ""))
        entity = str(item.get("entity", "") or "").strip().lower()
        claim = re.sub(
            r"\s+",
            " ",
            str(item.get("claim", "") or "").strip().lower(),
        )
        signature = claim[:48]
        novelty = 0
        if source and source not in seen_sources:
            novelty += 1
        if entity and entity not in seen_entities:
            novelty += 1
        if signature and signature not in seen_claim_signatures:
            novelty += 1

        if novelty > 0 or len(selected) < diversity_floor:
            selected.append(item)
            if source:
                seen_sources.add(source)
            if entity:
                seen_entities.add(entity)
            if signature:
                seen_claim_signatures.add(signature)
        else:
            deferred.append(item)

        if len(selected) >= max_items:
            return selected

    for item in deferred:
        selected.append(item)
        if len(selected) >= max_items:
            break
    return selected


def select_facts_for_synthesis(
    scored_facts_payload: list[dict],
    quality_threshold: float = FACT_QUALITY_THRESHOLD,
    max_high_quality_facts: int = 36,
    max_total_facts: int = 48,
) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """选择用于证据聚类与覆盖分析的 facts。

    Keep high-quality facts as primary evidence and retain a bounded set of
    lower-scoring counter-evidence / uncertainty samples.
    """
    ordered_facts = sorted(
        scored_facts_payload,
        key=lambda item: float(item.get("composite_score", 0.0)),
        reverse=True,
    )
    high_quality_facts = [
        item
        for item in ordered_facts
        if float(item.get("composite_score", 0.0)) >= quality_threshold
    ]
    high_quality_facts = select_diverse_facts(
        high_quality_facts,
        max_high_quality_facts,
    )
    low_quality_facts = [
        item
        for item in ordered_facts
        if float(item.get("composite_score", 0.0)) < quality_threshold
    ]

    primary_source_urls = {
        normalize_source_url(str(item.get("source", "") or ""))
        for item in high_quality_facts
        if normalize_source_url(str(item.get("source", "") or ""))
    }

    boundary_candidates = []
    for item in low_quality_facts:
        signals = classify_boundary_fact_signals(item)
        if not signals:
            continue

        source_url = normalize_source_url(str(item.get("source", "") or ""))
        text = f"{item.get('time', '')} {item.get('claim', '')}"
        priority = float(item.get("composite_score", 0.0)) + 0.45 * len(signals)
        if source_url and source_url not in primary_source_urls:
            priority += 0.2
        if re.search(r"\b20\d{2}\b", text):
            priority += 0.1

        enriched = dict(item)
        enriched["boundary_signals"] = signals
        enriched["boundary_priority"] = round(priority, 3)
        boundary_candidates.append(enriched)

    boundary_candidates.sort(
        key=lambda item: (
            float(item.get("boundary_priority", 0.0)),
            float(item.get("composite_score", 0.0)),
        ),
        reverse=True,
    )

    boundary_limit = min(
        max(0, max_total_facts - len(high_quality_facts)),
        12,
        max(3, len(high_quality_facts) // 4 if high_quality_facts else 3),
    )
    retained_boundary_facts = []
    seen_keys = {build_fact_identity(item) for item in high_quality_facts}
    for item in boundary_candidates:
        identity = build_fact_identity(item)
        if identity in seen_keys:
            continue
        retained_boundary_facts.append(item)
        seen_keys.add(identity)
        if len(retained_boundary_facts) >= boundary_limit:
            break

    facts_payload = (
        high_quality_facts + retained_boundary_facts
        if high_quality_facts
        else select_diverse_facts(ordered_facts, max_total_facts)
    )
    return (
        facts_payload,
        high_quality_facts,
        low_quality_facts,
        retained_boundary_facts,
    )
