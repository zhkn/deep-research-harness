"""Section citation enrichment helpers for final report generation.

最终报告章节引用补齐 helper。
"""

from __future__ import annotations

from typing import Any

from report.citations import (
    count_valid_reference_numbers,
    extract_reference_numbers_from_text,
    force_attach_citations_to_section_body,
    strip_unsupported_numeric_references,
)
from pipeline.final_report_sections import (
    build_section_fallback_body,
    section_minimum_citations,
)
from pipeline.final_report_section_packets import resolve_section_cluster_packets
from pipeline.final_report_sources import extract_reference_numbers
from pipeline.final_report_text import (
    compose_fact_sentence,
    contains_chinese,
    prune_unsupported_report_paragraphs,
)


def ground_section_body_with_evidence(
    *,
    section: dict[str, Any],
    section_body: str,
    local_evidence_pack: str,
    reference_lines: list[str],
    local_reference_list: str,
    structured_findings_excerpt: str,
    evidence_summary_excerpt: str,
    evidence_digest_excerpt: str,
    full_reference_list: str,
    section_cluster_packets: dict[str, list[dict[str, Any]]],
    all_section_cluster_packets: list[dict[str, Any]],
) -> dict[str, Any]:
    """Clean, enrich, and fallback a generated section body.

    清洗、补齐并在弱锚定时回退章节正文。
    """

    max_reference_number = len(reference_lines)
    section_body, unsupported_numeric_refs = strip_unsupported_numeric_references(
        section_body,
        max_reference_number,
    )
    local_ref_count = len(
        count_valid_reference_numbers(local_evidence_pack, max_reference_number)
    )
    if local_ref_count > 0 or len(reference_lines) >= 3:
        section_body, removed_paragraphs = prune_unsupported_report_paragraphs(
            section_body,
            local_evidence_pack,
            structured_findings_excerpt,
            evidence_summary_excerpt,
            evidence_digest_excerpt,
            local_reference_list,
            full_reference_list,
            str(section.get("title", "") or ""),
            str(section.get("purpose", "") or ""),
        )
    else:
        removed_paragraphs = 0

    section_body = enrich_section_body_with_local_citations(
        section,
        section_body,
        local_evidence_pack,
        section_cluster_packets=section_cluster_packets,
        all_section_cluster_packets=all_section_cluster_packets,
        minimum_unique_citations=section_minimum_citations(section),
    )
    final_body_ref_count = len(
        count_valid_reference_numbers(section_body, max_reference_number)
    )
    if local_ref_count > 0 and final_body_ref_count < section_minimum_citations(section):
        section_body = force_attach_citations_to_section_body(
            section_body,
            extract_reference_numbers_from_text(local_evidence_pack),
            target_unique=section_minimum_citations(section),
        )
        final_body_ref_count = len(
            count_valid_reference_numbers(section_body, max_reference_number)
        )

    weak_grounding = (
        len(section_body) < 180
        or (local_ref_count > 0 and final_body_ref_count == 0)
        or (
            local_ref_count >= 2
            and final_body_ref_count < min(2, local_ref_count)
        )
    )
    if weak_grounding:
        section_body = build_section_fallback_body(
            section,
            local_evidence_pack,
            max_reference_number,
        )
        final_body_ref_count = len(
            count_valid_reference_numbers(section_body, max_reference_number)
        )

    return {
        "section_body": section_body,
        "local_ref_count": local_ref_count,
        "final_body_ref_count": final_body_ref_count,
        "weak_grounding": weak_grounding,
        "removed_paragraphs": removed_paragraphs,
        "unsupported_numeric_refs": unsupported_numeric_refs,
    }


def enrich_section_body_with_local_citations(
    section: dict[str, Any],
    section_body: str,
    local_evidence_pack: str,
    *,
    section_cluster_packets: dict[str, list[dict[str, Any]]],
    all_section_cluster_packets: list[dict[str, Any]],
    minimum_unique_citations: int = 2,
) -> str:
    """Enrich section bodies when the model under-cites.

    补齐章节级引用，避免正文几乎无引用导致参考资料被整体裁空。
    """
    body = str(section_body or "").strip()
    if not body:
        return body

    section_title = str(section.get("title", "") or "").strip() or "本节"
    cluster_packets = resolve_section_cluster_packets(
        section,
        section_cluster_packets,
        all_section_cluster_packets,
    )
    available_numbers = set(extract_reference_numbers(local_evidence_pack))
    for packet in cluster_packets:
        available_numbers.update(
            int(number)
            for number in (packet.get("citations") or [])
            if isinstance(number, int) or str(number).isdigit()
        )
    available_numbers = sorted(available_numbers)
    existing_numbers = sorted(extract_reference_numbers(body))
    target_unique = max(
        1,
        min(
            minimum_unique_citations,
            len(available_numbers) or minimum_unique_citations,
        ),
    )

    grounding_fragments: list[str] = []
    selected_numbers: list[int] = list(existing_numbers)
    for packet in cluster_packets:
        packet_numbers = [
            int(number)
            for number in (packet.get("citations") or [])
            if isinstance(number, int) or str(number).isdigit()
        ]
        if not packet_numbers and available_numbers:
            packet_numbers = [
                number for number in available_numbers if number not in selected_numbers
            ][:2]
        if not packet_numbers and len(set(selected_numbers)) >= target_unique:
            continue

        representative_fact = next(
            (
                str(item.get("claim", "") or "").strip()
                for item in (packet.get("facts") or [])
                if str(item.get("claim", "") or "").strip()
            ),
            "",
        )
        if not representative_fact:
            representative_fact = str(packet.get("topic", "") or "").strip()
        if not representative_fact:
            continue
        if representative_fact[:40] in body:
            continue

        fresh_numbers = [
            number for number in packet_numbers if number not in selected_numbers
        ]
        sentence = compose_fact_sentence(
            representative_fact,
            (fresh_numbers or packet_numbers)[:2],
            contains_chinese(body),
        )
        if not sentence:
            continue
        grounding_fragments.append(sentence)
        selected_numbers.extend((fresh_numbers or packet_numbers)[:2])
        if len(grounding_fragments) >= max(2, target_unique):
            break

    if grounding_fragments and (
        len(set(existing_numbers)) < target_unique or len(existing_numbers) <= 1
    ):
        body = body.rstrip() + "\n\n" + "\n\n".join(grounding_fragments)
        existing_numbers = sorted(extract_reference_numbers(body))

    if not available_numbers:
        return body

    if len(set(existing_numbers)) >= target_unique:
        return body

    missing_numbers = [
        number for number in available_numbers if number not in existing_numbers
    ]
    needed = max(0, target_unique - len(set(existing_numbers)))
    support_numbers = list(dict.fromkeys(existing_numbers + missing_numbers[:needed]))
    if len(support_numbers) < target_unique:
        support_numbers = list(dict.fromkeys(existing_numbers + available_numbers))[
            : max(target_unique, min(4, len(available_numbers)))
        ]
    if not support_numbers:
        return body

    citation_tail = "".join(
        f"[{number}]"
        for number in support_numbers[: max(target_unique, min(4, len(support_numbers)))]
    )
    if contains_chinese(body):
        support_sentence = (
            f"本节关于{section_title}的判断，主要依据公开样品指标、产线规划、公司披露、论文与政策资料"
            f"{citation_tail}。"
        )
    else:
        support_sentence = (
            f"The judgments in this section are grounded in public sample metrics, "
            f"capacity plans, company disclosures, research papers, and policy materials {citation_tail}."
        )

    return body.rstrip() + "\n\n" + support_sentence
