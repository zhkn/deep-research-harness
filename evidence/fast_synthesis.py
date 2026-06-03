"""Heuristic evidence synthesis helpers.

极速启发式证据合成辅助函数。
"""

from __future__ import annotations

import re

from evidence.coverage import format_source_link, normalize_source_url
from evidence.facts import classify_boundary_fact_signals
from evidence.reduce_payloads import dedupe_list


def assign_fast_synthesis_section(fact: dict) -> str:
    """Assign a fact to a default synthesis section by keywords.

    根据关键词将事实分配到默认合成章节。
    """

    text = " ".join(
        str(fact.get(key, "") or "").strip()
        for key in ("claim", "entity", "time")
    ).lower()
    if re.search(
        r"风险|不确定|争议|缺失|延迟|下滑|risk|uncertain|conflict|delay|loss",
        text,
    ):
        return "风险与不确定性"
    if re.search(
        r"对比|差异|竞争|同业|benchmark|peer|compare|versus|vs",
        text,
    ):
        return "横向对比与差异"
    if re.search(
        r"驱动|原因|机制|推动|because|driver|mechanism|catalyst",
        text,
    ):
        return "驱动因素与机制"
    if re.search(
        r"建议|影响|启示|outlook|impact|implication|recommend",
        text,
    ):
        return "业务影响与建议"
    return "现状与关键事实"


def run_fast_synthesis(
    selected_facts: list[dict],
    evidence_facts: list[dict],
    fallback_dimension_sections: list[str],
    registry_map: dict,
) -> tuple[str, dict, list[str], list[dict]]:
    """Return heuristic evidence_summary/coverage_matrix/conflicts/clusters.

    返回启发式 evidence summary、coverage matrix、conflict notes 和 clusters。
    """

    fact_lookup = {
        str(fact.get("fact_id", "")).strip(): fact
        for fact in evidence_facts
        if str(fact.get("fact_id", "")).strip()
    }

    section_fact_ids: dict[str, list[str]] = {
        section: [] for section in fallback_dimension_sections
    }
    for item in selected_facts:
        fact_id = str(item.get("fact_id", "")).strip()
        if not fact_id:
            continue
        section = assign_fast_synthesis_section(item)
        section_fact_ids.setdefault(section, []).append(fact_id)

    clusters: list[dict] = []
    coverage: dict[str, list[str]] = {
        section: [] for section in fallback_dimension_sections
    }
    conflicts: list[str] = []
    cluster_counter = 1

    for section in fallback_dimension_sections:
        fact_ids = section_fact_ids.get(section) or []
        if not fact_ids:
            continue

        entity_buckets: dict[str, list[str]] = {}
        for fact_id in fact_ids:
            fact = fact_lookup.get(fact_id, {})
            entity = str(fact.get("entity", "") or "").strip() or "（未标注主体）"
            entity_buckets.setdefault(entity, []).append(fact_id)

        for entity, bucket in sorted(
            entity_buckets.items(), key=lambda item: len(item[1]), reverse=True
        ):
            sources: list[str] = []
            has_conflict = False
            for fid in bucket:
                fact = fact_lookup.get(fid, {})
                src = normalize_source_url(str(fact.get("source", "") or "")) or str(
                    fact.get("source", "") or ""
                ).strip()
                if src and src not in sources:
                    sources.append(src)
                signals = classify_boundary_fact_signals(fact)
                if signals:
                    has_conflict = True
            if has_conflict:
                conflicts.append(f"{section}: {entity} 存在争议/风险/不确定性信号")

            cluster_id = f"H{cluster_counter:03d}"
            cluster_counter += 1
            clusters.append(
                {
                    "cluster_id": cluster_id,
                    "topic": f"{section} | {entity}",
                    "fact_ids": bucket[:12],
                    "sources": sources[:4],
                    "conflict": has_conflict,
                    "conflict_notes": "",
                }
            )
            coverage.setdefault(section, []).append(cluster_id)
            if len(clusters) >= 18:
                break
        if len(clusters) >= 18:
            break

    conflicts = dedupe_list(conflicts)[:12]

    summary_lines: list[str] = []
    for section in fallback_dimension_sections:
        fact_ids = section_fact_ids.get(section) or []
        if not fact_ids:
            continue
        summary_lines.append(f"## {section}")
        for fid in fact_ids[:6]:
            fact = fact_lookup.get(fid, {})
            claim = str(fact.get("claim", "")).strip()
            if not claim:
                continue
            citation = format_source_link(
                str(fact.get("source", "")).strip(),
                registry_map,
            )
            summary_lines.append(f"- {claim} {citation}".strip())
        summary_lines.append("")
    summary = "\n".join(summary_lines).strip()

    return summary, coverage, conflicts, clusters
