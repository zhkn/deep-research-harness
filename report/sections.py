"""Report section planning and fallback helpers."""

import re
from difflib import SequenceMatcher
from typing import Any, Optional

from report.citations import (
    count_valid_reference_numbers,
    extract_reference_numbers_from_text,
    resolve_citation_number,
)
from report.contract import (
    contains_chinese_text,
    normalize_report_section_key,
    strip_section_title_numbering,
)
from report.rendering import extract_report_sections


_REFERENCE_STOPWORDS = {
    "report",
    "research",
    "analysis",
    "study",
    "battery",
    "batteries",
    "industry",
    "global",
    "latest",
    "current",
    "today",
    "中国",
    "全球",
    "行业",
    "研究",
    "报告",
    "分析",
    "最新",
    "当前",
}


_SECTION_SEMANTIC_HINTS = {
    "technology": (
        "技术",
        "成熟度",
        "验证",
        "性能",
        "能量密度",
        "循环",
        "temperature",
        "temperaturewindow",
        "technology",
        "validation",
        "performance",
        "density",
        "lifecycle",
        "milestone",
    ),
    "supply": (
        "供应链",
        "原材料",
        "材料",
        "资源",
        "出口管制",
        "关税",
        "地缘",
        "supply",
        "rawmaterial",
        "resource",
        "tariff",
        "geopolit",
        "lithium",
        "nickel",
        "cobalt",
    ),
    "competition": (
        "竞争",
        "格局",
        "玩家",
        "参与者",
        "专利",
        "patent",
        "competitive",
        "landscape",
        "player",
        "peer",
        "benchmark",
    ),
    "policy": (
        "政策",
        "标准",
        "车规",
        "认证",
        "监管",
        "补贴",
        "policy",
        "standard",
        "certification",
        "regulation",
        "compliance",
    ),
    "commercialization": (
        "商业化",
        "量产",
        "成本",
        "时间",
        "里程碑",
        "产能",
        "gwh",
        "commercial",
        "timeline",
        "cost",
        "ramp",
        "capacity",
    ),
    "risk": (
        "风险",
        "不确定",
        "争议",
        "反证",
        "延迟",
        "constraint",
        "risk",
        "uncertain",
        "conflict",
        "counter",
        "delay",
        "headwind",
    ),
    "summary": (
        "摘要",
        "结论",
        "建议",
        "summary",
        "conclusion",
        "recommendation",
    ),
}


def _semantic_families_from_text(text: str) -> set[str]:
    normalized = normalize_report_section_key(text)
    families: set[str] = set()
    if not normalized:
        return families
    for family, markers in _SECTION_SEMANTIC_HINTS.items():
        if any(normalize_report_section_key(marker) in normalized for marker in markers):
            families.add(family)
    return families


def score_section_packet_relevance(
    section_title: str,
    section_purpose: str,
    must_cover: Optional[list[str]],
    packet: dict[str, Any],
) -> int:
    """Score how relevant a cluster packet is for a target report section."""
    section_text = " ".join(
        part
        for part in [
            str(section_title or "").strip(),
            str(section_purpose or "").strip(),
            " ".join(str(item or "").strip() for item in (must_cover or []) if str(item or "").strip()),
        ]
        if part
    )
    packet_text = " ".join(
        [
            str(packet.get("topic", "") or "").strip(),
            " ".join(
                str(item.get("claim", "") or "").strip()
                for item in (packet.get("facts") or [])[:4]
                if isinstance(item, dict)
            ),
        ]
    )
    normalized_section = normalize_report_section_key(section_text)
    normalized_packet = normalize_report_section_key(packet_text)
    if not normalized_section or not normalized_packet:
        return 0

    score = 0
    section_families = _semantic_families_from_text(section_text)
    packet_families = _semantic_families_from_text(packet_text)
    score += 8 * len(section_families & packet_families)

    tokens = [
        normalize_report_section_key(token)
        for token in re.findall(r"[A-Za-z][A-Za-z0-9+._/-]{2,}|[\u4e00-\u9fff]{2,8}", section_text)
    ]
    seen: set[str] = set()
    for token in tokens:
        if not token or token in seen or token in _REFERENCE_STOPWORDS:
            continue
        seen.add(token)
        if token == normalized_packet:
            score += 10
        elif token in normalized_packet:
            score += 4 + min(len(token), 3)

    citation_count = len(
        {
            int(number)
            for number in (packet.get("citations") or [])
            if isinstance(number, int) or str(number).isdigit()
        }
    )
    score += min(citation_count * 2, 6)
    if packet.get("conflict") and "risk" in section_families:
        score += 6
    return score


def build_cluster_packets_from_clusters(
    evidence_clusters: list[dict[str, Any]],
    fact_lookup: dict[str, dict[str, Any]],
    citation_map: dict[str, int],
    *,
    max_sources: int = 4,
    max_facts: int = 3,
) -> list[dict[str, Any]]:
    """Build reusable section packets directly from evidence clusters.

    This keeps report grounding available even when coverage_matrix is sparse.
    """
    packets: list[dict[str, Any]] = []
    for cluster in evidence_clusters or []:
        cluster_id = str(cluster.get("cluster_id", "") or "").strip()
        topic = str(cluster.get("topic", "") or "").strip()
        packet_citations: list[int] = []
        for source in (cluster.get("sources") or [])[:max_sources]:
            citation_num = resolve_citation_number(str(source), citation_map)
            if citation_num:
                packet_citations.append(citation_num)

        packet_facts: list[dict[str, Any]] = []
        for fact_id in (cluster.get("fact_ids") or [])[:max_facts]:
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

        if not cluster_id and not topic and not packet_facts and not packet_citations:
            continue

        packets.append(
            {
                "cluster_id": cluster_id,
                "topic": topic,
                "conflict": bool(cluster.get("conflict", False)),
                "citations": sorted(set(packet_citations)),
                "facts": packet_facts,
            }
        )
    return packets


def merge_section_cluster_packets_with_topics(
    section_cluster_packets: dict[str, list[dict[str, Any]]],
    global_cluster_packets: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Backfill section packet keys with cluster topics when coverage keys are sparse."""
    merged: dict[str, list[dict[str, Any]]] = {
        str(key): list(value or [])
        for key, value in (section_cluster_packets or {}).items()
        if str(key).strip()
    }
    seen_per_key: dict[str, set[str]] = {
        key: {
            str(packet.get("cluster_id", "") or "").strip()
            for packet in packets
            if str(packet.get("cluster_id", "") or "").strip()
        }
        for key, packets in merged.items()
    }

    for packet in global_cluster_packets or []:
        topic = str(packet.get("topic", "") or "").strip()
        cluster_id = str(packet.get("cluster_id", "") or "").strip()
        if not topic:
            continue
        packets = merged.setdefault(topic, [])
        seen = seen_per_key.setdefault(topic, set())
        if cluster_id and cluster_id in seen:
            continue
        packets.append(packet)
        if cluster_id:
            seen.add(cluster_id)
    return merged


def extract_tagged_block(text: str, tag: str) -> str:
    """提取指定 XML 样式标签中的内容。

    Extract content from a simple XML-like tag.
    """
    if not text or not tag:
        return ""
    pattern = rf"<{tag}>\s*(.*?)\s*</{tag}>"
    match = re.search(pattern, text, flags=re.DOTALL | re.IGNORECASE)
    if not match:
        return ""
    return str(match.group(1) or "").strip()


def clean_generated_section_body(text: str) -> str:
    """清理章节生成结果，保留正常正文与表格。

    Clean generated section text while keeping normal prose and tables.
    """
    if not text:
        return ""
    cleaned = str(text).replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r'(?m)<a\s+id="section-[^"]+"\s*></a>\s*', "", cleaned)
    cleaned = re.sub(r"(?im)^#{1,6}\s+.*参考资料.*$", "", cleaned)
    cleaned = re.sub(r"(?im)^#{1,6}\s+.*references.*$", "", cleaned)
    cleaned = re.sub(r"(?im)^#{1,6}\s*补充分析\s*$", "", cleaned)
    cleaned = re.sub(r"(?m)^\s*---+\s*$", "", cleaned)
    cleaned = re.sub(r"(?m)^\s*#{1,6}[\s\-\.:：]*$", "", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def build_section_degradation_prompt_block(
    level: str,
    chinese: bool = True,
) -> str:
    """Build a normalized chapter-level degradation guidance block."""
    normalized = str(level or "normal").strip().lower()
    if normalized == "normal":
        return ""

    if chinese:
        if normalized == "compact":
            return (
                "\n<Degradation Guidance>\n"
                "当前章节进入 compact 稳态模式：\n"
                "1) 优先写清‘事实 -> 机制 -> 边界 -> 本章结论’，减少背景铺垫。\n"
                "2) 禁止输出任何 URL；引用仅允许 [数字]。\n"
                "3) 禁止‘补充分析/以下继续/附加说明’等过程化口吻。\n"
                "4) 证据不足时直接写‘公开来源不足’或‘暂无公开数据’，不要编造硬数字。\n"
                "</Degradation Guidance>\n"
            )
        return (
            "\n<Degradation Guidance>\n"
            "当前章节进入 simplified 兜底模式：\n"
            "1) 仅保留 4 段结构：关键事实、机制解释、边界条件、阶段结论。\n"
            "2) 禁止新增 URL；引用只能使用已给编号 [数字]。\n"
            "3) 禁止过程话语与补丁式语气，正文需可直接并入最终报告。\n"
            "4) 所有金额/比例/时间节点等硬信息都必须可由给定证据直接支持。\n"
            "</Degradation Guidance>\n"
        )

    if normalized == "compact":
        return (
            "\n<Degradation Guidance>\n"
            "This chapter is now in compact stability mode:\n"
            "1) Prioritize a direct chain: facts -> mechanism -> boundary -> section conclusion.\n"
            "2) Do not output any URL; citations must stay in [number] format only.\n"
            "3) Avoid process tone like addendum/follow-up/continuation notes.\n"
            "4) If evidence is thin, state public-source insufficiency explicitly instead of fabricating hard numbers.\n"
            "</Degradation Guidance>\n"
        )
    return (
        "\n<Degradation Guidance>\n"
        "This chapter is now in simplified fallback mode:\n"
        "1) Keep only four parts: key facts, mechanism explanation, boundary conditions, staged conclusion.\n"
        "2) No new URLs; use only provided [number] citations.\n"
        "3) Keep user-facing final-report prose, not process narration.\n"
        "4) Any hard numeric claim must be directly supported by the provided evidence.\n"
        "</Degradation Guidance>\n"
    )


def evaluate_section_quality(
    section_body: str,
    write_mode: str,
    minimum_chars: int,
    minimum_citations: int,
    local_reference_count: int,
) -> dict[str, Any]:
    """Evaluate chapter quality with stable, testable rules."""
    body = str(section_body or "").strip()
    mode = str(write_mode or "parallel").strip().lower()
    reasons: list[str] = []

    if len(body) < max(120, int(minimum_chars or 0)):
        reasons.append("section_body_too_short")

    if re.search(r"https?://", body):
        reasons.append("section_contains_url")

    process_tone_patterns = (
        r"补充分析",
        r"以下继续",
        r"附加说明",
        r"继续补充",
        r"from supplementary evidence",
        r"additional note",
    )
    if any(re.search(pattern, body, flags=re.IGNORECASE) for pattern in process_tone_patterns):
        reasons.append("section_process_tone_detected")

    body_citation_count = len(extract_reference_numbers_from_text(body))
    if int(local_reference_count or 0) > 0 and body_citation_count < max(1, int(minimum_citations or 1)):
        reasons.append("section_missing_required_citations")

    return {
        "passes": not reasons,
        "reasons": reasons,
        "metrics": {
            "write_mode": mode,
            "body_chars": len(body),
            "minimum_chars": max(120, int(minimum_chars or 0)),
            "body_citation_count": body_citation_count,
            "minimum_citations": max(1, int(minimum_citations or 1)),
            "local_reference_count": int(local_reference_count or 0),
        },
    }


def dedupe_report_paragraphs(
    body_text: str,
    similarity_threshold: float = 0.94,
) -> str:
    """Remove near-duplicate long paragraphs from an assembled report body.

    删除拼装后报告中的长段落重复内容，但保留标题、目录和表格块。
    """
    if not body_text:
        return ""

    blocks = re.split(r"\n\s*\n", str(body_text).strip())
    seen_signatures: list[str] = []
    seen_short_signatures: set[str] = set()
    kept_blocks: list[str] = []

    for block in blocks:
        cleaned = block.strip()
        if not cleaned:
            continue
        if (
            re.match(r"^#{1,6}\s", cleaned)
            or cleaned.startswith("* [")
            or cleaned.startswith("|")
            or "<a id=" in cleaned
        ):
            kept_blocks.append(cleaned)
            continue

        signature = re.sub(r"\[\d+\](?:\(#ref-\d+\))?", "", cleaned)
        signature = re.sub(r"[^\w\u4e00-\u9fff]+", "", signature).lower()
        if len(signature) >= 20:
            if signature in seen_short_signatures:
                continue
            seen_short_signatures.add(signature)
        if len(signature) < 40:
            kept_blocks.append(cleaned)
            continue

        truncated_signature = signature[:800]
        duplicated = False
        for existing in seen_signatures:
            if truncated_signature == existing:
                duplicated = True
                break
            if (
                abs(len(truncated_signature) - len(existing)) <= 120
                and SequenceMatcher(
                    None, truncated_signature, existing
                ).ratio()
                >= similarity_threshold
            ):
                duplicated = True
                break
        if duplicated:
            continue

        seen_signatures.append(truncated_signature)
        kept_blocks.append(cleaned)

    return "\n\n".join(kept_blocks).strip()


def build_section_evidence_overview(
    section_packs: dict[str, list[str]],
    max_items_per_section: int = 4,
) -> str:
    """构建用于报告计划阶段的章节证据概览。

    Build a compact section-evidence overview for contract planning.
    """
    if not section_packs:
        return ""
    blocks = []
    for section, items in section_packs.items():
        lines = [f"## {section}"]
        lines.extend(items[:max_items_per_section])
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def extract_evidence_lines_from_pack(
    pack_text: str,
    max_items: int = 6,
) -> list[str]:
    """Extract clean evidence lines from a section evidence pack.

    从章节证据包中提取可直接转成正文句子的事实行。
    """
    if not pack_text or max_items <= 0:
        return []

    lines: list[str] = []
    seen: set[str] = set()
    for raw_line in str(pack_text).splitlines():
        cleaned = str(raw_line or "").strip()
        if not cleaned or cleaned.startswith("## "):
            continue
        cleaned = re.sub(r"^[-*]\s+", "", cleaned).strip()
        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
        signature = re.sub(r"[^\w\u4e00-\u9fff]+", "", cleaned).lower()
        if len(signature) < 8 or signature in seen:
            continue
        seen.add(signature)
        lines.append(cleaned)
        if len(lines) >= max_items:
            break
    return lines


def extract_evidence_headings_from_pack(
    pack_text: str,
    max_items: int = 3,
) -> list[str]:
    """Extract compact topic headings from a section evidence pack.

    从章节证据包中提取主题标题，用于确定性回退写作。
    """
    if not pack_text or max_items <= 0:
        return []

    headings: list[str] = []
    seen: set[str] = set()
    for raw_line in str(pack_text).splitlines():
        cleaned = str(raw_line or "").strip()
        if not cleaned.startswith("## "):
            continue
        heading = strip_section_title_numbering(cleaned[3:].strip())
        heading = re.sub(r"\s*\([^)]*\)\s*$", "", heading).strip()
        signature = normalize_report_section_key(heading)
        if not heading or not signature or signature in seen:
            continue
        seen.add(signature)
        headings.append(heading)
        if len(headings) >= max_items:
            break
    return headings


def build_grounded_fallback_section_body(
    section_title: str,
    section_purpose: str,
    local_evidence_pack: str,
    max_reference_number: int,
    evidence_gap_note: str = "",
) -> str:
    """Build a deterministic grounded section body when LLM output is weak.

    在章节写作过弱、无引用或模型失败时，用证据包拼出可交付正文。
    """
    chinese = contains_chinese_text(
        f"{section_title}\n{section_purpose}\n{local_evidence_pack}\n{evidence_gap_note}"
    )
    section_label = (
        strip_section_title_numbering(section_title).strip()
        or str(section_purpose or "").strip()
        or ("本节" if chinese else "this section")
    )
    focus = str(section_purpose or "").strip() or section_label
    evidence_lines = extract_evidence_lines_from_pack(local_evidence_pack, max_items=6)
    evidence_headings = extract_evidence_headings_from_pack(
        local_evidence_pack, max_items=3
    )
    reference_numbers = sorted(
        count_valid_reference_numbers(local_evidence_pack, max_reference_number)
    )

    def normalize_sentence(text: str) -> str:
        cleaned = str(text or "").strip()
        cleaned = re.sub(r"^[-*]\s+", "", cleaned).strip()
        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
        if not cleaned:
            return ""
        if chinese:
            if re.search(r"[。！？]$", cleaned):
                return cleaned
            return cleaned + "。"
        if re.search(r"[.!?]$", cleaned):
            return cleaned
        return cleaned + "."

    def citation_tail(numbers: list[int], limit: int = 3) -> str:
        return "".join(
            f"[{number}]"
            for number in numbers[:limit]
            if isinstance(number, int) and number > 0
        )

    if not evidence_lines:
        if chinese:
            paragraphs = [
                (
                    f"围绕{focus}，当前能够直接挂载到正文的一手公开证据仍然不足。"
                    f"现阶段只能确认公开披露边界，而不能把未给出原始出处的说法扩展为确定结论"
                    f"{citation_tail(reference_numbers)}。"
                ),
                (
                    f"这意味着，凡是涉及{section_label}中的时间点、性能阈值、成本、产能、法规适用或商业绑定关系，"
                    "只要缺少公司公告、政府文件、原始论文、标准原文或可核验数据库支撑，就必须明确保留为“未披露”或待验证事项。"
                ),
                (
                    evidence_gap_note.strip()
                    or "后续应优先补充官方投资者材料、专利数据库、标准原文和原始论文，再更新本节判断。"
                ),
            ]
        else:
            paragraphs = [
                (
                    f"On {focus}, directly verifiable primary evidence remains limited. "
                    f"Only the current disclosure boundary can be stated with confidence{citation_tail(reference_numbers)}."
                ),
                (
                    f"That means any claim about timing, performance thresholds, cost, capacity, regulation, "
                    f"or commercial tie-ups in {section_label} must stay conditional unless it is backed by "
                    "company filings, government documents, original papers, standards, or traceable databases."
                ),
                (
                    evidence_gap_note.strip()
                    or "The next update should prioritize official filings, patent databases, standards, and original papers."
                ),
            ]
        return "\n\n".join(
            paragraph.strip() for paragraph in paragraphs if str(paragraph or "").strip()
        ).strip()

    topic_summary = "、".join(evidence_headings[:3]) if chinese else ", ".join(
        evidence_headings[:3]
    )
    primary_refs = citation_tail(reference_numbers[:3])
    secondary_refs = citation_tail(reference_numbers[3:6] or reference_numbers[:2], 3)

    if chinese:
        overview = (
            f"围绕{focus}，当前公开证据主要集中在{topic_summary or section_label}等方面。"
            f"能够直接支撑判断的内容优先以已登记来源中的事实为准，"
            f"未被公开披露的指标不外推为确定结论{primary_refs}。"
        )
    else:
        overview = (
            f"For {focus}, the public evidence currently concentrates on "
            f"{topic_summary or section_label}. Only facts anchored to the registered sources "
            f"should be treated as hard support, and undisclosed metrics should remain conditional{primary_refs}."
        )

    grouped_lines = [
        evidence_lines[idx : idx + 2] for idx in range(0, len(evidence_lines[:6]), 2)
    ]
    paragraphs = [overview]
    for group in grouped_lines[:2]:
        paragraph = " ".join(
            sentence
            for sentence in (normalize_sentence(item) for item in group)
            if sentence
        ).strip()
        if paragraph:
            paragraphs.append(paragraph)

    boundary_markers = (
        "未披露",
        "暂无公开数据",
        "争议",
        "不确定",
        "延迟",
        "条件",
        "风险",
        "uncertain",
        "undisclosed",
        "delay",
        "risk",
    )
    has_boundary_signal = any(
        marker.lower() in (local_evidence_pack or "").lower() for marker in boundary_markers
    )

    if chinese:
        boundary = (
            evidence_gap_note.strip()
            or (
                f"由于{section_label}仍存在披露缺口，当前结论必须附带条件："
                f"若后续公开材料无法补齐良率、认证进度、量产节奏或成本口径，"
                f"本节判断仍可能顺延或下修{secondary_refs}。"
            )
        )
    else:
        boundary = (
            evidence_gap_note.strip()
            or (
                f"Disclosure gaps remain material for {section_label}, so the judgment here has to stay conditional. "
                f"If later disclosures fail to close the gaps on yield, certification, ramp-up timing, or cost, "
                f"the conclusion should be revised downward or pushed out{secondary_refs}."
            )
        )
    if has_boundary_signal or evidence_gap_note.strip():
        paragraphs.append(boundary.strip())

    return "\n\n".join(
        paragraph.strip() for paragraph in paragraphs if str(paragraph or "").strip()
    ).strip()


def identify_underfilled_report_sections(
    report_text: str,
    report_contract: dict[str, Any],
    *,
    minimum_fill_ratio: float = 0.65,
    minimum_shortfall_chars: int = 400,
) -> list[dict[str, Any]]:
    """Find sections that materially undershoot their target character budgets."""
    sections = extract_report_sections(report_text)
    if not sections:
        return []

    section_map = {
        str(item.get("normalized_title") or "").strip(): item
        for item in sections
        if str(item.get("normalized_title") or "").strip()
    }
    underfilled: list[dict[str, Any]] = []
    for section in (report_contract or {}).get("sections") or []:
        title = str(section.get("title") or "").strip()
        normalized_title = strip_section_title_numbering(title)
        if not normalized_title:
            continue
        rendered = section_map.get(normalized_title)
        if not rendered:
            continue
        target_chars = max(0, int(section.get("target_chars") or 0))
        if target_chars <= 0:
            continue
        current_chars = int(rendered.get("body_chars") or 0)
        shortfall = max(0, target_chars - current_chars)
        fill_ratio = (current_chars / target_chars) if target_chars else 1.0
        if fill_ratio >= float(minimum_fill_ratio or 0.0):
            continue
        if shortfall < max(0, int(minimum_shortfall_chars or 0)):
            continue
        underfilled.append(
            {
                "title": title,
                "normalized_title": normalized_title,
                "anchor": str(rendered.get("anchor") or "").strip(),
                "body_chars": current_chars,
                "target_chars": target_chars,
                "shortfall_chars": shortfall,
                "fill_ratio": fill_ratio,
            }
        )

    underfilled.sort(
        key=lambda item: (
            -int(item.get("shortfall_chars") or 0),
            str(item.get("title") or ""),
        )
    )
    return underfilled


def build_section_attempt_summary(
    section_attempt_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build compact chapter-attempt convergence metrics for verification payloads."""
    records = [item for item in (section_attempt_records or []) if isinstance(item, dict)]
    if not records:
        return {
            "section_count": 0,
            "sections_with_retry": 0,
            "total_attempts": 0,
            "quality_fail_count": 0,
            "error_count": 0,
            "simplified_attempt_count": 0,
            "fallback_count": 0,
            "converged_sections": 0,
            "convergence_ratio": 1.0,
        }

    by_section: dict[str, list[dict[str, Any]]] = {}
    for item in records:
        section = str(item.get("section") or "").strip() or "unknown"
        by_section.setdefault(section, []).append(item)

    section_count = len(by_section)
    total_attempts = len(records)
    sections_with_retry = sum(
        1 for items in by_section.values() if len(items) > 1
    )
    quality_fail_count = sum(
        1 for item in records if str(item.get("status") or "") == "quality_fail"
    )
    error_count = sum(
        1 for item in records if str(item.get("status") or "") == "error"
    )
    simplified_attempt_count = sum(
        1
        for item in records
        if str(item.get("level") or "").strip().lower() == "simplified"
    )
    fallback_count = sum(
        1 for item in records if str(item.get("status") or "") == "fallback"
    )

    converged_sections = 0
    for items in by_section.values():
        statuses = [str(item.get("status") or "") for item in items]
        if "pass" in statuses and "fallback" not in statuses:
            converged_sections += 1
    convergence_ratio = (
        float(converged_sections) / float(section_count)
        if section_count > 0
        else 1.0
    )

    return {
        "section_count": section_count,
        "sections_with_retry": sections_with_retry,
        "total_attempts": total_attempts,
        "quality_fail_count": quality_fail_count,
        "error_count": error_count,
        "simplified_attempt_count": simplified_attempt_count,
        "fallback_count": fallback_count,
        "converged_sections": converged_sections,
        "convergence_ratio": convergence_ratio,
    }


__all__ = [
    "score_section_packet_relevance",
    "build_cluster_packets_from_clusters",
    "merge_section_cluster_packets_with_topics",
    "extract_tagged_block",
    "clean_generated_section_body",
    "build_section_degradation_prompt_block",
    "evaluate_section_quality",
    "dedupe_report_paragraphs",
    "build_section_evidence_overview",
    "extract_evidence_lines_from_pack",
    "extract_evidence_headings_from_pack",
    "build_grounded_fallback_section_body",
    "identify_underfilled_report_sections",
    "build_section_attempt_summary",
]
