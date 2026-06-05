"""Evidence scoring and digest helpers.

证据评分与 digest 辅助函数。
"""

from __future__ import annotations

from evidence.coverage import format_source_link
from evidence.facts import estimate_fact_quality_score, select_diverse_facts
from evidence.reduce_payloads import normalize_fact_payload


def build_scored_facts_payload(evidence_facts: list[dict], model_name: str) -> list[dict]:
    """Normalize facts and attach heuristic quality scores.

    规范化事实并附加启发式质量分。
    """

    scored_facts_payload = []
    for item in evidence_facts:
        normalized = normalize_fact_payload(item, model_name)
        score = estimate_fact_quality_score(normalized)
        normalized["quality_score"] = score
        normalized["composite_score"] = score["composite"]
        scored_facts_payload.append(normalized)
    return scored_facts_payload


def select_digest_facts(
    evidence_facts: list[dict],
    scored_facts_payload: list[dict],
    facts_payload: list[dict],
    max_digest_facts: int = 120,
) -> list[dict]:
    """Select facts kept for downstream digest and lookup.

    选择下游 digest 和查找要保留的事实。
    """

    fact_by_id = {
        str(fact.get("fact_id", "")).strip(): fact
        for fact in evidence_facts
        if str(fact.get("fact_id", "")).strip()
    }
    ordered_scored = sorted(
        scored_facts_payload,
        key=lambda item: float(item.get("composite_score", 0.0)),
        reverse=True,
    )
    digest_payload = select_diverse_facts(ordered_scored, max_digest_facts)
    digest_facts: list[dict] = []
    digest_seen_ids = set()
    for item in digest_payload:
        fact_id = str(item.get("fact_id", "")).strip()
        if not fact_id or fact_id in digest_seen_ids:
            continue
        digest_seen_ids.add(fact_id)
        digest_facts.append(fact_by_id.get(fact_id, item))

    for item in facts_payload:
        fact_id = str(item.get("fact_id", "")).strip()
        if fact_id and fact_id not in digest_seen_ids:
            digest_seen_ids.add(fact_id)
            digest_facts.append(fact_by_id.get(fact_id, item))
    return digest_facts


def build_evidence_digest(evidence_facts: list[dict], registry_map: dict) -> str:
    """Build a compact evidence digest with source links and scores.

    生成包含来源链接和评分的紧凑 evidence digest。
    """

    evidence_lines = []
    for fact in evidence_facts:
        claim = str(fact.get("claim", "")).strip()
        if not claim:
            continue
        source = str(fact.get("source", "")).strip()
        citation = format_source_link(source, registry_map)
        score = estimate_fact_quality_score(fact)
        line = f"- {claim} {citation} (score={score['composite']})".strip()
        evidence_lines.append(line)
    return "\n".join(evidence_lines)


def build_quality_note(
    scored_facts_payload: list[dict],
    high_quality_facts: list[dict],
    low_quality_facts: list[dict],
) -> str:
    """Build a compact quality summary note.

    生成紧凑的证据质量摘要说明。
    """

    if not scored_facts_payload:
        return ""
    avg_score = sum(
        float(item.get("composite_score", 0.0)) for item in scored_facts_payload
    ) / max(len(scored_facts_payload), 1)
    return (
        f"\n\n[Evidence Quality] total={len(scored_facts_payload)}, "
        f"high={len(high_quality_facts)}, low={len(low_quality_facts)}, "
        f"avg_composite={avg_score:.3f}"
    )
