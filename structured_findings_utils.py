"""Utilities for compact and resilient structured findings generation."""

import json
import re
from typing import Any, Optional


def _normalize_source_reference(source: str) -> str:
    """Normalize source value into a compact reference string."""
    if not source:
        return ""
    source_text = str(source).strip()
    if not source_text:
        return ""
    markdown_match = re.search(r"\((https?://[^\s\)]+)\)", source_text)
    if markdown_match:
        return markdown_match.group(1).rstrip(".,;:\"'<>")
    url_match = re.search(r"https?://[^\s\)\]\}]+", source_text)
    if url_match:
        return url_match.group(0).rstrip(".,;:\"'<>")
    return source_text[:120]


def _pick_fact_id(fact: dict[str, Any], fallback_index: int) -> str:
    fact_id = str(fact.get("fact_id", "") or "").strip()
    return fact_id or f"F{fallback_index}"


def _pick_cluster_id(cluster: dict[str, Any], fallback_index: int) -> str:
    cluster_id = str(cluster.get("cluster_id", "") or "").strip()
    return cluster_id or f"C{fallback_index}"


def build_compact_structured_findings_packet(
    evidence_facts: list[dict[str, Any]],
    evidence_clusters: list[dict[str, Any]],
    coverage_matrix: dict[str, list[str]],
    conflict_notes: list[str],
    max_facts: int = 14,
    max_clusters: int = 10,
) -> dict[str, Any]:
    """Build a compact packet for structured findings generation."""
    fact_map = {
        _pick_fact_id(fact, idx + 1): fact for idx, fact in enumerate(evidence_facts)
    }
    compact_facts = []
    for idx, fact in enumerate(evidence_facts[:max_facts]):
        compact_facts.append(
            {
                "fact_id": _pick_fact_id(fact, idx + 1),
                "claim": str(fact.get("claim", "") or "").strip()[:280],
                "entity": str(fact.get("entity", "") or "").strip()[:80],
                "time": str(fact.get("time", "") or "").strip()[:60],
                "source": _normalize_source_reference(str(fact.get("source", "") or "")),
            }
        )

    compact_clusters = []
    for idx, cluster in enumerate(evidence_clusters[:max_clusters]):
        cluster_id = _pick_cluster_id(cluster, idx + 1)
        linked_sections = [
            section
            for section, cluster_ids in (coverage_matrix or {}).items()
            if cluster_id in (cluster_ids or [])
        ][:3]
        representative_claims = []
        for fact_id in (cluster.get("fact_ids") or [])[:2]:
            fact = fact_map.get(str(fact_id).strip(), {})
            claim = str(fact.get("claim", "") or "").strip()
            if claim:
                representative_claims.append(claim[:220])
        compact_clusters.append(
            {
                "cluster_id": cluster_id,
                "topic": str(cluster.get("topic", "") or "").strip()[:140],
                "sections": linked_sections,
                "conflict": bool(cluster.get("conflict", False)),
                "fact_ids": [str(item).strip() for item in (cluster.get("fact_ids") or [])[:4]],
                "sources": [
                    _normalize_source_reference(str(item or ""))
                    for item in (cluster.get("sources") or [])[:3]
                    if str(item or "").strip()
                ],
                "representative_claims": representative_claims,
            }
        )

    compact_coverage = [
        {"section": str(section), "cluster_ids": (cluster_ids or [])[:5]}
        for section, cluster_ids in list((coverage_matrix or {}).items())[:8]
    ]

    return {
        "facts": compact_facts,
        "clusters": compact_clusters,
        "coverage": compact_coverage,
        "conflict_notes": [str(item).strip() for item in (conflict_notes or [])[:8] if str(item).strip()],
    }


def build_heuristic_structured_findings(
    research_brief: str,
    evidence_facts: list[dict[str, Any]],
    evidence_clusters: list[dict[str, Any]],
    coverage_matrix: dict[str, list[str]],
    conflict_notes: list[str],
    max_facts: int = 10,
    max_insights: int = 5,
) -> dict[str, Any]:
    """Build a deterministic non-empty structured findings payload."""
    compact_packet = build_compact_structured_findings_packet(
        evidence_facts,
        evidence_clusters,
        coverage_matrix,
        conflict_notes,
        max_facts=max_facts,
        max_clusters=max_insights + 2,
    )
    compact_facts = compact_packet.get("facts") or []
    compact_clusters = compact_packet.get("clusters") or []
    compact_coverage = compact_packet.get("coverage") or []

    facts = []
    for idx, item in enumerate(compact_facts, start=1):
        fact_id = str(item.get("fact_id") or f"F{idx}")
        sources = []
        source = str(item.get("source", "") or "").strip()
        if source:
            sources.append(source)
        statement_parts = [
            str(item.get("claim", "") or "").strip(),
            str(item.get("time", "") or "").strip(),
        ]
        statement = " ".join(part for part in statement_parts if part).strip()
        if statement:
            facts.append(
                {
                    "id": fact_id,
                    "statement": statement[:320],
                    "sources": sources,
                }
            )

    insights = []
    argument_tree = []
    for idx, item in enumerate(compact_coverage[:max_insights], start=1):
        section = str(item.get("section", "") or "").strip() or f"维度{idx}"
        cluster_ids = [str(cluster_id).strip() for cluster_id in (item.get("cluster_ids") or []) if str(cluster_id).strip()]
        linked_clusters = [cluster for cluster in compact_clusters if str(cluster.get("cluster_id", "")).strip() in cluster_ids]
        if not linked_clusters:
            continue
        topic_fragments = [
            str(cluster.get("topic", "") or "").strip()
            for cluster in linked_clusters[:2]
            if str(cluster.get("topic", "") or "").strip()
        ]
        based_on_facts = []
        for cluster in linked_clusters[:2]:
            based_on_facts.extend(
                [
                    fact_id
                    for fact_id in (cluster.get("fact_ids") or [])[:2]
                    if str(fact_id).strip()
                ]
            )
        based_on_facts = list(dict.fromkeys(based_on_facts))[:3]
        conflict_cluster = next(
            (cluster for cluster in linked_clusters if bool(cluster.get("conflict", False))),
            None,
        )
        if re.search(r"风险|不确定|争议|风险与不确定性|risk|uncertain|conflict", section, re.IGNORECASE):
            statement = (
                f"{section}维度的证据主要集中在"
                + "、".join(topic_fragments or ["边界条件"])
                + "，说明最终判断需要显式保留限制条件和失效情景。"
            )
            evidence_strength = "medium"
        elif re.search(r"对比|差异|竞争|compare|versus|peer", section, re.IGNORECASE):
            statement = (
                f"{section}维度显示"
                + "、".join(topic_fragments or ["关键对象"])
                + "之间存在可验证差异，报告正文应把差异点落到事实与来源。"
            )
            evidence_strength = "high" if len(based_on_facts) >= 2 else "medium"
        else:
            statement = (
                f"{section}维度的核心证据围绕"
                + "、".join(topic_fragments or ["关键主题"])
                + "展开，这一维度应作为最终判断的重要支撑。"
            )
            evidence_strength = "high" if len(based_on_facts) >= 2 else "medium"

        counter_evidence = ""
        if conflict_cluster:
            counter_evidence = (
                f"相关 cluster 存在冲突/风险信号：{str(conflict_cluster.get('topic', '')).strip()}"
            )
        elif conflict_notes:
            counter_evidence = str(conflict_notes[0]).strip()

        insight_id = f"I{idx}"
        insights.append(
            {
                "id": insight_id,
                "statement": statement,
                "based_on_facts": based_on_facts,
                "evidence_strength": evidence_strength,
                "counter_evidence": counter_evidence,
            }
        )
        argument_tree.append(
            {
                "conclusion_id": f"C{idx}",
                "conclusion": statement,
                "supporting_insights": [insight_id],
                "supporting_facts": based_on_facts[:2],
                "counter_evidence": counter_evidence,
                "confidence": 0.72 if evidence_strength == "high" else 0.58,
            }
        )

    uncertainties = []
    for idx, note in enumerate(conflict_notes[:4], start=1):
        statement = str(note or "").strip()
        if not statement:
            continue
        uncertainties.append(
            {
                "id": f"U{idx}",
                "statement": statement,
                "impact": "相关结论需要保留边界条件或降低确定性表述。",
            }
        )
    if not uncertainties and len(compact_facts) < 6:
        uncertainties.append(
            {
                "id": "U1",
                "statement": "当前结构化证据数量有限，部分维度只能形成方向性判断。",
                "impact": "最终报告需要明确说明证据密度不足带来的置信度限制。",
            }
        )
    if len(compact_coverage) < 4:
        uncertainties.append(
            {
                "id": f"U{len(uncertainties) + 1}",
                "statement": "覆盖矩阵维度不足，部分主题可能尚未形成独立章节证据束。",
                "impact": "最终报告应避免把未充分覆盖的维度写成强结论。",
            }
        )

    recommendations = []
    if insights:
        recommendations.append(
            {
                "id": "R1",
                "statement": "优先围绕证据最密集的章节组织结论，把关键判断直接挂到 fact 与 cluster 上。",
                "priority": "high",
                "conditions": "适用于需要形成正式研究报告的场景。",
                "based_on_insights": [insights[0]["id"]],
            }
        )
    if uncertainties:
        recommendation_insights = [item["id"] for item in insights[:2]]
        recommendations.append(
            {
                "id": "R2",
                "statement": "对存在争议、缺口或冲突信号的主题，正文必须补充边界条件与失效场景。",
                "priority": "high",
                "conditions": "适用于证据存在冲突或时效性不足的主题。",
                "based_on_insights": recommendation_insights,
            }
        )
    if re.search(r"建议|判断|什么时候|风险|坑|可行|商业化", str(research_brief or ""), re.IGNORECASE):
        recommendation_insights = [item["id"] for item in insights[:3]]
        recommendations.append(
            {
                "id": f"R{len(recommendations) + 1}",
                "statement": "在结论与建议章节中，应给出时间窗口、触发条件与保守情景，而不是只给单点结论。",
                "priority": "medium",
                "conditions": "适用于存在时间判断、风险暴露或投资决策的问题。",
                "based_on_insights": recommendation_insights,
            }
        )

    reportable_scope = []
    for item in insights[:max_insights]:
        statement = str(item.get("statement", "") or "").strip()
        if not statement:
            continue
        reportable_scope.append(
            {
                "topic": statement[:160],
                "reason": "已有 facts / coverage 支撑，可进入正式报告正文。",
            }
        )

    non_reportable_scope = []
    for item in uncertainties[:5]:
        statement = str(item.get("statement", "") or "").strip()
        if not statement:
            continue
        non_reportable_scope.append(
            {
                "topic": statement[:160],
                "reason": "当前更适合作为边界、争议或待验证事项，而不是确定结论。",
            }
        )
    if len(compact_facts) < 6:
        non_reportable_scope.append(
            {
                "topic": "证据总量仍然偏薄的长尾维度",
                "reason": "facts 数量不足，不能支撑高确定性扩写。",
            }
        )

    open_questions = []
    if uncertainties:
        for item in uncertainties[:4]:
            statement = str(item.get("statement", "") or "").strip()
            if not statement:
                continue
            open_questions.append(
                {
                    "question": statement[:180],
                    "why_it_matters": str(item.get("impact", "") or "").strip()
                    or "该缺口会影响最终结论的置信度与适用边界。",
                }
            )
    elif len(compact_coverage) < 4:
        open_questions.append(
            {
                "question": "仍有哪些主题尚未形成独立章节级证据束？",
                "why_it_matters": "会直接影响最终报告能否覆盖用户核心问题。",
            }
        )

    return {
        "facts": facts,
        "insights": insights[:max_insights],
        "uncertainties": uncertainties[:5],
        "recommendations": recommendations[:4],
        "argument_tree": argument_tree[:max_insights],
        "reportable_scope": reportable_scope[:6],
        "non_reportable_scope": non_reportable_scope[:6],
        "open_questions": open_questions[:6],
    }


def should_short_circuit_structured_findings(
    evidence_fact_count: int,
    coverage_section_count: int,
    compact_packet_tokens: int,
    skip_threshold: int = 6,
    mode: str = "auto",
) -> bool:
    """Decide whether structured findings should skip the LLM path.

    该策略只做轻量短路，不引入新的业务模式。
    """
    normalized_mode = str(mode or "auto").strip().lower()
    if normalized_mode == "heuristic_only":
        return True
    if normalized_mode == "full":
        return False

    if evidence_fact_count <= 0:
        return True
    if evidence_fact_count < max(1, int(skip_threshold or 0)):
        return True
    if coverage_section_count < 2:
        return True
    if compact_packet_tokens and compact_packet_tokens < 256:
        return True
    return False


def merge_structured_findings_payload(
    fallback_payload: dict[str, Any],
    model_payload: Optional[dict[str, Any]],
) -> dict[str, Any]:
    """Merge model payload with deterministic fallback payload."""
    if not isinstance(model_payload, dict):
        return fallback_payload

    merged: dict[str, Any] = {}
    for key in (
        "facts",
        "insights",
        "uncertainties",
        "recommendations",
        "argument_tree",
        "reportable_scope",
        "non_reportable_scope",
        "open_questions",
    ):
        model_value = model_payload.get(key)
        if isinstance(model_value, list) and model_value:
            merged[key] = model_value
        else:
            merged[key] = fallback_payload.get(key, [])
    return merged
