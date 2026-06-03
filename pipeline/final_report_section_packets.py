"""Section evidence packet selection helpers for final report generation.

最终报告章节证据包选择 helper。
"""

from __future__ import annotations

from typing import Any

from pipeline.final_report_sources import resolve_citation_number
from report.contract import match_report_section_keys
from report.sections import score_section_packet_relevance


def build_section_cluster_packets(
    coverage_matrix: dict[str, Any],
    cluster_lookup: dict[str, dict[str, Any]],
    fact_lookup: dict[str, dict[str, Any]],
    citation_map: dict[str, int],
) -> dict[str, list[dict[str, Any]]]:
    """Build per-coverage-key cluster packets with citation numbers.

    根据 coverage key 构建章节可用的 cluster packet 和引用编号。
    """
    packets: dict[str, list[dict[str, Any]]] = {}
    for coverage_key, cluster_ids in (coverage_matrix or {}).items():
        if not isinstance(cluster_ids, list):
            continue
        cluster_packets: list[dict[str, Any]] = []
        for cluster_id in cluster_ids[:8]:
            cluster = cluster_lookup.get(str(cluster_id).strip())
            if not cluster:
                continue
            packet_facts = []
            packet_citations: list[int] = []
            for source in (cluster.get("sources") or [])[:4]:
                citation_num = resolve_citation_number(str(source), citation_map)
                if citation_num:
                    packet_citations.append(citation_num)
            for fact_id in (cluster.get("fact_ids") or [])[:3]:
                fact = fact_lookup.get(str(fact_id).strip())
                if not fact:
                    continue
                citation_num = resolve_citation_number(
                    str(fact.get("source", "") or "").strip(),
                    citation_map,
                )
                if citation_num:
                    packet_citations.append(citation_num)
                fact_citations = [citation_num] if citation_num else []
                if not fact_citations and packet_citations:
                    fact_citations = sorted(set(packet_citations))[:2]
                packet_facts.append(
                    {
                        "fact_id": str(fact.get("fact_id", "") or "").strip(),
                        "claim": str(fact.get("claim", "") or "").strip(),
                        "citation_numbers": fact_citations,
                    }
                )
            cluster_packets.append(
                {
                    "cluster_id": str(cluster.get("cluster_id", "") or "").strip(),
                    "topic": str(cluster.get("topic", "") or "").strip(),
                    "conflict": bool(cluster.get("conflict", False)),
                    "citations": sorted(set(packet_citations)),
                    "facts": packet_facts,
                }
            )
        if cluster_packets:
            packets[str(coverage_key)] = cluster_packets
    return packets


def prioritize_section_cluster_packets(
    cluster_packets: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Order packets by citation breadth, conflict signal, and fact count.

    按引用覆盖、冲突信号和事实数量排序章节证据包。
    """
    if len(cluster_packets) <= 1:
        return cluster_packets

    ordered = sorted(
        cluster_packets,
        key=lambda packet: (
            len(set(packet.get("citations") or [])),
            int(bool(packet.get("conflict", False))),
            len(packet.get("facts") or []),
        ),
        reverse=True,
    )
    selected: list[dict[str, Any]] = []
    deferred: list[dict[str, Any]] = []
    seen_citations: set[int] = set()

    for packet in ordered:
        packet_citations = {
            int(number)
            for number in (packet.get("citations") or [])
            if isinstance(number, int) or str(number).isdigit()
        }
        if packet_citations - seen_citations:
            selected.append(packet)
            seen_citations.update(packet_citations)
        else:
            deferred.append(packet)
    return selected + deferred


def resolve_section_cluster_packets(
    section: dict[str, Any],
    section_cluster_packets: dict[str, list[dict[str, Any]]],
    all_section_cluster_packets: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Resolve the best cluster packets for one report section.

    为单个报告章节选择最相关的 cluster packet。
    """
    selected_keys = list(section.get("evidence_keys") or [])
    if not selected_keys:
        selected_keys = match_report_section_keys(
            [],
            list(section_cluster_packets.keys()),
            section_title=str(section.get("title", "") or ""),
            section_purpose=str(section.get("purpose", "") or ""),
        )
    packets: list[dict[str, Any]] = []
    seen_cluster_ids = set()
    for key in selected_keys:
        for packet in section_cluster_packets.get(str(key), []):
            cluster_id = str(packet.get("cluster_id", "") or "").strip()
            if not cluster_id or cluster_id in seen_cluster_ids:
                continue
            seen_cluster_ids.add(cluster_id)
            packets.append(packet)

    title = str(section.get("title", "") or "")
    purpose = str(section.get("purpose", "") or "")
    must_cover = [
        str(item).strip()
        for item in (section.get("must_cover") or [])
        if str(item).strip()
    ]
    scored_global_packets = sorted(
        all_section_cluster_packets,
        key=lambda packet: score_section_packet_relevance(
            title,
            purpose,
            must_cover,
            packet,
        ),
        reverse=True,
    )
    for packet in scored_global_packets:
        cluster_id = str(packet.get("cluster_id", "") or "").strip()
        if not cluster_id or cluster_id in seen_cluster_ids:
            continue
        relevance_score = score_section_packet_relevance(
            title,
            purpose,
            must_cover,
            packet,
        )
        if relevance_score <= 0:
            continue
        seen_cluster_ids.add(cluster_id)
        packets.append(packet)
        if len(packets) >= 6:
            break
    return prioritize_section_cluster_packets(packets)
