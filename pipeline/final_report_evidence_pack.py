"""Local evidence pack construction for final report sections.

最终报告章节本地 evidence pack 构建 helper。
"""

from __future__ import annotations

import re
from typing import Any

from pipeline.final_report_prompt_fields import truncate_prompt_field
from pipeline.final_report_section_packets import resolve_section_cluster_packets
from report.citations import count_valid_reference_numbers
from report.contract import match_report_section_keys


def build_local_evidence_pack(
    section: dict[str, Any],
    *,
    compact: bool = False,
    section_evidence_packs: dict[str, list[str]],
    reference_lines: list[str],
    section_cluster_packets: dict[str, list[dict[str, Any]]],
    all_section_cluster_packets: list[dict[str, Any]],
    section_evidence_text: str,
    evidence_digest_text: str,
    model_name: str,
) -> str:
    """Build a focused evidence pack for one report section.

    为单个报告章节构建聚焦的本地 evidence pack。
    """
    selected_keys = [
        str(key)
        for key in (section.get("evidence_keys") or [])
        if str(key).strip()
    ]
    blocks: list[str] = []
    block_signatures: set[str] = set()
    collected_refs: set[int] = set()
    seen_cluster_ids: set[str] = set()
    seen_keys: set[str] = set()
    target_unique_refs = min(len(reference_lines), 2 if compact else 3)
    packet_limit = 3 if compact else 5
    fact_limit = 1 if compact else 3
    max_lines_per_key = 6 if compact else 10

    def append_block(block_text: str) -> None:
        if not block_text:
            return
        signature = re.sub(r"\s+", " ", block_text).strip()
        if not signature or signature in block_signatures:
            return
        block_signatures.add(signature)
        blocks.append(block_text)
        collected_refs.update(
            count_valid_reference_numbers(block_text, len(reference_lines))
        )

    def append_packet(packet: dict[str, Any]) -> None:
        cluster_id = str(packet.get("cluster_id", "") or "").strip()
        if cluster_id and cluster_id in seen_cluster_ids:
            return
        fact_lines: list[str] = []
        for item in packet.get("facts", [])[:fact_limit]:
            claim = str(item.get("claim", "") or "").strip()
            citations = "".join(
                f"[{number}]"
                for number in (item.get("citation_numbers") or [])[:2]
                if isinstance(number, int) or str(number).isdigit()
            )
            if claim:
                fact_lines.append(f"- {claim} {citations}".strip())
        packet_citations = [
            int(number)
            for number in (packet.get("citations") or [])
            if isinstance(number, int) or str(number).isdigit()
        ]
        if not fact_lines and packet_citations:
            citation_tail = "".join(f"[{number}]" for number in packet_citations[:2])
            topic = str(packet.get("topic", "") or "").strip() or cluster_id
            fact_lines.append(f"- {topic}相关已登记来源 {citation_tail}".strip())
        if not fact_lines:
            return
        topic = str(packet.get("topic", "") or "").strip() or cluster_id
        append_block(f"## {topic} ({cluster_id})\n" + "\n".join(fact_lines))
        if cluster_id:
            seen_cluster_ids.add(cluster_id)

    def append_key(key: str) -> None:
        normalized_key = str(key or "").strip()
        if not normalized_key or normalized_key in seen_keys:
            return
        items = section_evidence_packs.get(normalized_key, [])
        if not items:
            return
        append_block(f"## {normalized_key}\n" + "\n".join(items[:max_lines_per_key]))
        seen_keys.add(normalized_key)

    for packet in resolve_section_cluster_packets(
        section,
        section_cluster_packets,
        all_section_cluster_packets,
    )[:packet_limit]:
        append_packet(packet)
    for key in selected_keys:
        append_key(key)

    if len(collected_refs) < target_unique_refs:
        fallback_keys = match_report_section_keys(
            [],
            list(section_evidence_packs.keys()),
            section_title=str(section.get("title", "") or ""),
            section_purpose=str(section.get("purpose", "") or ""),
            max_matches=4,
        )
        for key in fallback_keys:
            append_key(key)
            if len(collected_refs) >= target_unique_refs:
                break

    if len(collected_refs) < target_unique_refs:
        for packet in all_section_cluster_packets:
            packet_numbers = {
                int(number)
                for number in (packet.get("citations") or [])
                if isinstance(number, int) or str(number).isdigit()
            }
            if packet_numbers and not (packet_numbers - collected_refs):
                continue
            append_packet(packet)
            if len(collected_refs) >= target_unique_refs or len(blocks) >= 6:
                break

    if blocks:
        return "\n\n".join(blocks)
    if section_evidence_text:
        token_limit = 1400 if compact else 2200
        return truncate_prompt_field(
            section_evidence_text,
            token_limit,
            "preserve_urls",
            model_name,
        )
    token_limit = 1400 if compact else 2200
    return truncate_prompt_field(
        evidence_digest_text,
        token_limit,
        "preserve_urls",
        model_name,
    )


def build_local_evidence_pack_for_section(
    section: dict[str, Any],
    *,
    compact: bool = False,
    section_evidence_packs: dict[str, list[str]],
    reference_lines: list[str],
    section_cluster_packets: dict[str, list[dict[str, Any]]],
    all_section_cluster_packets: list[dict[str, Any]],
    prompt_fields: dict[str, dict[str, str]],
    model_name: str,
) -> str:
    """Build a local evidence pack from final-report prompt context.

    从最终报告 prompt 上下文构建章节本地 evidence pack。
    """

    return build_local_evidence_pack(
        section,
        compact=compact,
        section_evidence_packs=section_evidence_packs,
        reference_lines=reference_lines,
        section_cluster_packets=section_cluster_packets,
        all_section_cluster_packets=all_section_cluster_packets,
        section_evidence_text=prompt_fields["section_evidence_packs"]["text"],
        evidence_digest_text=prompt_fields["evidence_digest"]["text"],
        model_name=model_name,
    )
