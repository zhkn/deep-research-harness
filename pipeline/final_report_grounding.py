"""Grounding helpers for final report generation.

最终报告生成的来源覆盖和证据锚定辅助函数。
"""

import logging
import re
from typing import Any

from report.citations import count_valid_reference_numbers
from report.contract import (
    match_report_section_keys,
    normalize_report_section_key,
    strip_section_title_numbering,
)
from pipeline.final_report_sections import clean_heading_text
from pipeline.final_report_sources import extract_reference_numbers, resolve_citation_number
from pipeline.final_report_text import (
    compose_fact_sentence,
    contains_chinese,
    extract_second_level_sections,
    find_section_anchors,
    insert_section_supplements,
    split_sources_section,
)
from researcher_loop_utils import extract_urls_from_text

logger = logging.getLogger("DeepResearch")


def ensure_sources_in_report(
    report_text: str,
    reference_lines: list[str],
) -> str:
    if not report_text or not reference_lines:
        return report_text

    main_content, sources_section = split_sources_section(report_text)
    source_marker = "### 参考资料" if contains_chinese(report_text) else "### References"
    referenced_numbers = extract_reference_numbers(main_content)
    filtered_lines = [
        line
        for line in reference_lines
        if not referenced_numbers
        or (
            (match := re.search(r"\[(\d+)\]", line))
            and int(match.group(1)) in referenced_numbers
        )
    ]
    if not filtered_lines:
        filtered_lines = reference_lines

    new_sources_section = source_marker + "\n" + "\n".join(filtered_lines) + "\n"
    if sources_section:
        return main_content.rstrip() + "\n\n" + new_sources_section
    return report_text.rstrip() + "\n\n" + new_sources_section


def compute_coverage(
    main_text: str,
    clusters: list[dict],
    citation_map: dict[str, int],
) -> tuple[float, list[dict], int, int]:
    if not clusters:
        return 1.0, [], 0, 0
    report_urls = set(extract_urls_from_text(main_text))
    uncovered = []
    covered_count = 0
    total = 0
    for cluster in clusters:
        sources = cluster.get("sources") or []
        if not sources:
            continue
        total += 1
        covered = False
        for source in sources:
            if not isinstance(source, str):
                continue
            if source.startswith("http"):
                if source in report_urls:
                    covered = True
                    break
                citation_num = resolve_citation_number(source, citation_map)
                if citation_num and f"[{citation_num}]" in main_text:
                    covered = True
                    break
            elif source and source in main_text:
                covered = True
                break
            else:
                citation_num = resolve_citation_number(source, citation_map)
                if citation_num and f"[{citation_num}]" in main_text:
                    covered = True
                    break
        if covered:
            covered_count += 1
        else:
            uncovered.append(cluster)
    if total == 0:
        return 1.0, [], 0, 0
    return covered_count / total, uncovered, total, covered_count


def build_cluster_grounding_supplements(
    body_text: str,
    uncovered_clusters: list[dict[str, Any]],
    *,
    coverage_matrix: dict[str, list[str]] | None,
    fact_lookup: dict[str, dict[str, Any]],
    citation_map: dict[str, int],
    max_clusters_per_section: int = 2,
) -> dict[str, str]:
    """Build section supplements for uncovered evidence clusters.

    为未覆盖的证据簇构建章节补充内容。
    """

    sections = extract_second_level_sections(body_text)
    if not sections or not uncovered_clusters:
        return {}

    report_titles = [clean_heading_text(item.get("heading", "")) for item in sections]
    title_to_anchor = {
        clean_heading_text(item.get("heading", "")): str(item.get("anchor", "")).strip()
        for item in sections
        if clean_heading_text(item.get("heading", ""))
    }
    anchor_to_section = {
        str(item.get("anchor", "")).strip(): item
        for item in sections
        if str(item.get("anchor", "")).strip()
    }
    supplements: dict[str, list[str]] = {}
    supplement_counts: dict[str, int] = {}
    unmatched_clusters = 0

    def select_fallback_section_anchor(
        coverage_keys: list[str],
        cluster_topic: str,
    ) -> str | None:
        candidates = [
            strip_section_title_numbering(item)
            for item in [*coverage_keys, cluster_topic]
            if str(item or "").strip()
        ]
        token_pool: list[str] = []
        for item in candidates:
            token_pool.extend(
                [
                    token
                    for token in re.split(r"[^\w\u4e00-\u9fff]+", item.lower())
                    if len(token.strip()) >= 2
                ]
            )
        best_anchor = None
        best_score = 0
        for anchor, section in anchor_to_section.items():
            heading = clean_heading_text(section.get("heading", ""))
            content = str(section.get("content", "") or "")
            haystack = (
                normalize_report_section_key(heading)
                + " "
                + normalize_report_section_key(content[:400])
            )
            score = 0
            for token in token_pool:
                normalized_token = normalize_report_section_key(token)
                if normalized_token and normalized_token in haystack:
                    score += 3 if normalized_token in normalize_report_section_key(heading) else 1
            if score > best_score:
                best_score = score
                best_anchor = anchor
        return best_anchor if best_score > 0 else None

    for cluster in uncovered_clusters:
        cluster_id = str(cluster.get("cluster_id", "") or "").strip()
        coverage_keys = [
            section_key
            for section_key, cluster_ids in (coverage_matrix or {}).items()
            if cluster_id and cluster_id in (cluster_ids or [])
        ]
        matched_titles: list[str] = []
        for key in coverage_keys or [str(cluster.get("topic", "") or "").strip()]:
            matched_titles.extend(
                match_report_section_keys(
                    [key],
                    report_titles,
                    section_title=key,
                    section_purpose=str(cluster.get("topic", "") or ""),
                    max_matches=1,
                )
            )
        target_title = next((title for title in matched_titles if title in title_to_anchor), None)
        target_anchor = title_to_anchor.get(target_title or "")
        if not target_anchor:
            target_anchor = select_fallback_section_anchor(
                coverage_keys,
                str(cluster.get("topic", "") or "").strip(),
            )
        if not target_anchor:
            unmatched_clusters += 1
            continue
        current_count = supplement_counts.get(target_anchor, 0)
        if current_count >= max_clusters_per_section:
            continue

        representative_fact = ""
        citation_numbers: list[int] = []
        for fact_id in (cluster.get("fact_ids") or [])[:2]:
            fact = fact_lookup.get(str(fact_id).strip())
            if not fact:
                continue
            claim = str(fact.get("claim", "") or "").strip()
            if claim and not representative_fact:
                representative_fact = claim
            citation_num = resolve_citation_number(
                str(fact.get("source", "") or "").strip(),
                citation_map,
            )
            if citation_num:
                citation_numbers.append(citation_num)
        if not representative_fact:
            representative_fact = str(cluster.get("topic", "") or "").strip()
        if not representative_fact:
            continue
        if not citation_numbers:
            for source in (cluster.get("sources") or [])[:2]:
                citation_num = resolve_citation_number(str(source), citation_map)
                if citation_num:
                    citation_numbers.append(citation_num)
        sentence = compose_fact_sentence(
            representative_fact,
            sorted(set(citation_numbers))[:2],
            contains_chinese(body_text),
        )
        if not sentence:
            continue
        supplements.setdefault(target_anchor, []).append(sentence)
        supplement_counts[target_anchor] = current_count + 1

    normalized: dict[str, str] = {}
    for anchor, sentences in supplements.items():
        if not sentences:
            continue
        normalized[anchor] = "\n\n".join(
            sentence.strip() for sentence in sentences if str(sentence or "").strip()
        )
    logger.info(
        "coverage grounding映射: uncovered=%d matched_sections=%d unmatched_clusters=%d",
        len(uncovered_clusters),
        len(normalized),
        unmatched_clusters,
    )
    return normalized


def build_section_reference_supplements(
    body_text: str,
    *,
    reference_lines: list[str],
    section_cluster_packets: dict[str, list[dict[str, Any]]],
    max_sections: int = 4,
) -> dict[str, str]:
    """Add small natural paragraphs so more sections carry grounded citations.

    添加简短自然段，让更多章节带有证据锚定引用。
    """

    sections = extract_second_level_sections(body_text)
    if not sections:
        return {}

    supplements: dict[str, str] = {}
    global_numbers = set(extract_reference_numbers(body_text))
    target_total_refs = min(len(reference_lines), max(10, len(sections)))

    for section in sections:
        anchor = str(section.get("anchor", "")).strip()
        heading = clean_heading_text(section.get("heading", ""))
        content = str(section.get("content", "") or "")
        if not anchor or not heading or anchor == "section-1":
            continue
        current_numbers = set(extract_reference_numbers(content))
        if (
            len(current_numbers) >= 2
            and len(global_numbers) >= target_total_refs
        ):
            continue

        matched_keys = match_report_section_keys(
            [],
            list(section_cluster_packets.keys()),
            section_title=heading,
            section_purpose=heading,
            max_matches=2,
        )
        candidate_packets: list[dict[str, Any]] = []
        seen_clusters = set()
        for key in matched_keys:
            for packet in section_cluster_packets.get(str(key), []):
                cluster_id = str(packet.get("cluster_id", "") or "").strip()
                if cluster_id and cluster_id not in seen_clusters:
                    seen_clusters.add(cluster_id)
                    candidate_packets.append(packet)
        if not candidate_packets:
            continue

        chosen_packet = None
        chosen_numbers: list[int] = []
        for packet in candidate_packets:
            packet_numbers = [
                int(number)
                for number in (packet.get("citations") or [])
                if isinstance(number, int) or str(number).isdigit()
            ]
            fresh_numbers = [
                number for number in packet_numbers if number not in current_numbers
            ]
            if not fresh_numbers:
                continue
            preferred_numbers = [
                number for number in fresh_numbers if number not in global_numbers
            ] or fresh_numbers
            chosen_packet = packet
            chosen_numbers = preferred_numbers[:2]
            break
        if not chosen_packet or not chosen_numbers:
            continue

        representative_fact = next(
            (
                str(item.get("claim", "") or "").strip()
                for item in (chosen_packet.get("facts") or [])
                if str(item.get("claim", "") or "").strip()
            ),
            "",
        )
        if not representative_fact:
            representative_fact = str(chosen_packet.get("topic", "") or "").strip()
        if not representative_fact or representative_fact[:50] in content:
            continue

        supplement_sentence = compose_fact_sentence(
            representative_fact,
            chosen_numbers,
            contains_chinese(body_text),
        )
        if not supplement_sentence:
            continue
        supplements[anchor] = supplement_sentence
        global_numbers.update(chosen_numbers)
        if len(supplements) >= max_sections and len(global_numbers) >= target_total_refs:
            break

    if supplements:
        logger.info(
            "章节级引用扩展: sections=%d total_unique_refs=%d target=%d",
            len(supplements),
            len(global_numbers),
            target_total_refs,
        )
    return supplements


def measure_report_grounding(
    report_text: str,
    *,
    evidence_clusters: list[dict[str, Any]],
    citation_map: dict[str, int],
    reference_lines: list[str],
) -> tuple[float, list[dict[str, Any]], int, int, int, int]:
    """Measure final report evidence coverage and body reference density.

    度量最终报告的证据覆盖率和正文引用密度。
    """

    main_report_body, _ = split_sources_section(report_text)
    coverage_ratio, uncovered_clusters, coverage_total, covered_count = compute_coverage(
        main_report_body,
        evidence_clusters,
        citation_map,
    )
    body_reference_count = len(
        count_valid_reference_numbers(main_report_body, len(reference_lines))
    )
    section_anchor_count = len(find_section_anchors(main_report_body))
    minimum_body_references = min(
        len(reference_lines),
        max(6, max(0, section_anchor_count - 1)),
    )
    return (
        coverage_ratio,
        uncovered_clusters,
        coverage_total,
        covered_count,
        body_reference_count,
        minimum_body_references,
    )


def apply_report_grounding(
    report_text: str,
    *,
    coverage_threshold_value: float,
    evidence_clusters: list[dict[str, Any]],
    citation_map: dict[str, int],
    reference_lines: list[str],
    coverage_matrix: dict[str, list[str]] | None,
    fact_lookup: dict[str, dict[str, Any]],
    enforce_reference_floor: bool = False,
) -> tuple[str, float, list[dict[str, Any]], int, int, int]:
    """Apply section-level grounding supplements when coverage is weak.

    当覆盖率不足时，应用章节级证据补充。
    """

    (
        coverage_ratio,
        uncovered_clusters,
        coverage_total,
        covered_count,
        body_reference_count,
        minimum_body_references,
    ) = measure_report_grounding(
        report_text,
        evidence_clusters=evidence_clusters,
        citation_map=citation_map,
        reference_lines=reference_lines,
    )
    if (
        coverage_total <= 0
        or not uncovered_clusters
        or (
            coverage_ratio >= coverage_threshold_value
            and (
                not enforce_reference_floor
                or body_reference_count >= minimum_body_references
            )
        )
    ):
        return (
            report_text,
            coverage_ratio,
            uncovered_clusters,
            coverage_total,
            covered_count,
            body_reference_count,
        )

    current_body_for_grounding, _ = split_sources_section(report_text)
    grounding_supplements = build_cluster_grounding_supplements(
        current_body_for_grounding,
        uncovered_clusters,
        coverage_matrix=coverage_matrix,
        fact_lookup=fact_lookup,
        citation_map=citation_map,
        max_clusters_per_section=3,
    )
    if not grounding_supplements:
        return (
            report_text,
            coverage_ratio,
            uncovered_clusters,
            coverage_total,
            covered_count,
            body_reference_count,
        )

    logger.info(
        "最终报告启用章节级 coverage grounding: supplements=%d min_body_refs=%d current_body_refs=%d",
        len(grounding_supplements),
        minimum_body_references,
        body_reference_count,
    )
    grounded_body = insert_section_supplements(
        current_body_for_grounding,
        grounding_supplements,
    )
    (
        grounded_ratio,
        grounded_uncovered,
        grounded_total,
        grounded_covered,
        grounded_reference_count,
        _,
    ) = measure_report_grounding(
        grounded_body,
        evidence_clusters=evidence_clusters,
        citation_map=citation_map,
        reference_lines=reference_lines,
    )
    logger.info(
        "章节级 coverage grounding 后: ratio=%.2f covered=%d total=%d body_reference_count=%d",
        grounded_ratio,
        grounded_covered,
        grounded_total,
        grounded_reference_count,
    )
    return (
        grounded_body,
        grounded_ratio,
        grounded_uncovered,
        grounded_total,
        grounded_covered,
        grounded_reference_count,
    )
