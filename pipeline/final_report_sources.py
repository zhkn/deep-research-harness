"""Source and citation helpers for final report generation.

最终报告生成的来源清理与引用编号辅助函数。
"""

import re
from typing import Optional
from urllib.parse import urlparse

from modules.evidence_module import normalize_source_url
from pipeline.final_report_text import contains_chinese, split_sources_section
from report.citations import (
    extract_reference_numbers_from_text,
    extract_source_aliases,
    score_reference_relevance,
    should_keep_reference_entry,
)

def build_citation_registry(
    registry: list[dict],
) -> tuple[list[str], dict[str, int]]:
    lines: list[str] = []
    citation_map: dict[str, int] = {}
    seen: set[str] = set()
    index = 1
    for item in registry:
        label = str(item.get("label") or "").strip()
        url = str(item.get("url") or "").strip()
        key = url or label
        if not key or key in seen:
            continue
        seen.add(key)
        display_label = label or url or f"Source {index}"
        for alias in extract_source_aliases(url or label, label):
            citation_map.setdefault(alias, index)
        line = f"[{index}] {display_label}"
        if url:
            line = f"{line} - {url}"
        lines.append(line)
        index += 1
    return lines, citation_map


def extract_reference_numbers(text: str) -> set[int]:
    return set(extract_reference_numbers_from_text(text))


def is_bad_reference_label(label: str) -> bool:
    if not label:
        return True
    trimmed = label.strip()
    if not trimmed:
        return True
    if len(trimmed) > 200:
        return True
    if trimmed.startswith("[{") or trimmed.startswith("{"):
        return True
    if '"title"' in trimmed or '"url"' in trimmed:
        return True
    if "<SOURCE_REGISTRY>" in trimmed:
        return True
    return False


def clean_source_registry(
    registry: list[dict],
    allow_internal: bool,
    topic_hints: list[str],
    source_fact_counts: dict[str, int],
    source_contexts: dict[str, list[str]],
) -> list[dict]:
    internal_whitelist = {
        "[Internal Data]",
    }
    cleaned: list[dict] = []
    deferred: list[dict] = []
    for item in registry:
        label = str(item.get("label") or "").strip()
        url = str(item.get("url") or "").strip()
        normalized_url = normalize_source_url(url or label)
        if normalized_url:
            aliases = extract_source_aliases(url or label, label)
            usage_count = max(
                (int(source_fact_counts.get(alias, 0)) for alias in aliases),
                default=0,
            )
            context_lines: list[str] = []
            for alias in aliases:
                context_lines.extend(source_contexts.get(alias, []))
            deduped_context_lines = []
            seen_contexts: set[str] = set()
            for line in context_lines:
                normalized_line = re.sub(r"\s+", " ", str(line or "")).strip()
                if not normalized_line or normalized_line in seen_contexts:
                    continue
                seen_contexts.add(normalized_line)
                deduped_context_lines.append(normalized_line)
                if len(deduped_context_lines) >= 4:
                    break
            context_text = "\n".join(deduped_context_lines)
            if is_bad_reference_label(label):
                label = ""
            if not label:
                label = normalized_url
            entry = {
                "label": label,
                "url": normalized_url,
                "type": "web",
                "usage_count": usage_count,
                "context_text": context_text,
            }
            if should_keep_reference_entry(
                label,
                normalized_url,
                topic_hints,
                context_text=context_text,
                usage_count=usage_count,
            ):
                cleaned.append(entry)
            else:
                deferred.append(entry)
            continue
        if allow_internal and label in internal_whitelist:
            cleaned.append({"label": label, "url": "", "type": "internal"})
    if cleaned and (len(cleaned) >= 3 or not deferred):
        return cleaned
    deferred.sort(
        key=lambda item: (
            int(item.get("usage_count", 0)),
            len(str(item.get("context_text", "") or "")),
        ),
        reverse=True,
    )
    combined = list(cleaned)
    for entry in deferred:
        if len(combined) >= max(4, len(cleaned)):
            break
        combined.append(entry)
    return combined[:4]


def rank_source_registry(
    registry: list[dict],
    source_fact_counts: dict[str, int],
    topic_hints: list[str],
    source_contexts: dict[str, list[str]],
) -> list[dict]:
    """Promote primary / higher-authority sources in citation numbering."""
    if len(registry) <= 1:
        return registry

    weak_domains = (
        "xueqiu.com",
        "baijiahao.baidu.com",
        "zhihu.com",
        "weibo.com",
        "bilibili.com",
        "caifuhao.eastmoney.com",
        "sohu.com",
        "163.com",
        "qq.com",
        "toutiao.com",
        "seekingalpha.com",
        "benzinga.com",
        "fool.com",
    )
    strong_domains = (
        "sec.gov",
        "gov.cn",
        "gov",
        "edu",
        "nature.com",
        "science.org",
        "cell.com",
        "wiley.com",
        "springer.com",
        "sciencedirect.com",
        "ieee.org",
        "acs.org",
        "doi.org",
        "arxiv.org",
        "reuters.com",
        "bloomberg.com",
        "ft.com",
        "wsj.com",
        "economist.com",
        "xinhuanet.com",
        "chinadaily.com.cn",
    )
    company_signals = (
        "investor",
        "ir.",
        "newsroom",
        "press",
        "media",
        "quantumscape",
        "toyota",
        "tesla",
        "catl",
    )

    def score_item(item: dict) -> tuple[float, int, str]:
        label = str(item.get("label") or "").strip()
        url = normalize_source_url(str(item.get("url") or "").strip())
        aliases = extract_source_aliases(url or label, label)
        key = url or label
        usage_count = max(
            (int(source_fact_counts.get(alias, 0)) for alias in aliases),
            default=int(item.get("usage_count", 0) or 0),
        )
        context_lines: list[str] = []
        for alias in aliases:
            context_lines.extend(source_contexts.get(alias, []))
        context_text = (
            "\n".join(context_lines[:4])
            or str(item.get("context_text", "") or "")
        )
        score = float(usage_count) * 4.0

        if str(item.get("type") or "").strip() == "internal":
            score += 120.0
        elif url:
            domain = (urlparse(url).netloc or "").lower()
            if any(marker in domain for marker in weak_domains):
                score -= 30.0
            if any(marker in domain for marker in strong_domains):
                score += 70.0
            elif any(marker in domain for marker in company_signals):
                score += 55.0
            else:
                score += 35.0
            if "doi.org/" in url or "/doi/" in url:
                score += 18.0
            score += float(
                score_reference_relevance(
                    label,
                    url,
                    topic_hints,
                    context_text=context_text,
                    usage_count=usage_count,
                )
            )
        if label and label != url:
            score += min(8.0, len(label) / 20.0)

        return score, usage_count, key

    return sorted(
        registry,
        key=lambda item: score_item(item),
        reverse=True,
    )


def finalize_report_citations(
    report_text: str, reference_lines: list[str]
) -> str:
    if not report_text:
        return report_text
    main_content, _ = split_sources_section(report_text)
    referenced_numbers = sorted(extract_reference_numbers(main_content))
    if not referenced_numbers:
        return report_text
    valid_numbers = [
        number
        for number in referenced_numbers
        if 1 <= number <= len(reference_lines)
    ]
    if not valid_numbers:
        return report_text
    extra_numbers = [
        number
        for number in range(1, len(reference_lines) + 1)
        if number not in valid_numbers
    ][:4]
    ordered_numbers = valid_numbers + extra_numbers
    remap = {
        number: index + 1 for index, number in enumerate(ordered_numbers)
    }

    def replace_citation(match: re.Match) -> str:
        number = int(match.group(1))
        new_number = remap.get(number)
        if not new_number:
            return match.group(0)
        return f"[{new_number}]"

    linked_main = re.sub(r"\[(\d+)\]", replace_citation, main_content)
    new_reference_lines: list[str] = []
    for number in ordered_numbers:
        line = reference_lines[number - 1]
        line = re.sub(r"^\s*[-*]\s*\[\d+\]\s*", "", line)
        line = re.sub(r"^\s*\[\d+\]\s*", "", line)
        line = line.strip()
        if not line:
            continue
        new_number = remap[number]
        new_reference_lines.append(f"[{new_number}] {line}")
    if not new_reference_lines:
        return linked_main
    source_marker = "## 参考资料" if contains_chinese(linked_main) else "## References"
    return (
        linked_main.rstrip()
        + "\n\n"
        + source_marker
        + "\n"
        + "\n".join(new_reference_lines)
        + "\n"
    )


def resolve_citation_number(
    source: str, citation_map: dict[str, int]
) -> Optional[int]:
    if not source:
        return None
    for alias in extract_source_aliases(source):
        if alias in citation_map:
            return citation_map[alias]
    return None


def build_section_evidence_packs(
    coverage: dict,
    clusters: list[dict],
    facts: list[dict],
    citation_map: dict[str, int],
    max_facts: int = 12,
) -> dict[str, list[str]]:
    if not coverage or not clusters or not facts:
        return {}
    cluster_map = {
        str(cluster.get("cluster_id", "")): cluster for cluster in clusters
    }
    fact_map = {str(fact.get("fact_id", "")): fact for fact in facts}
    section_packs: dict[str, list[str]] = {}
    for section, cluster_ids in coverage.items():
        if not isinstance(cluster_ids, list):
            continue
        lines: list[str] = []
        for cluster_id in cluster_ids:
            cluster = cluster_map.get(str(cluster_id))
            if not cluster:
                continue
            cluster_citations: list[int] = []
            for source in cluster.get("sources") or []:
                citation_num = resolve_citation_number(str(source).strip(), citation_map)
                if citation_num:
                    cluster_citations.append(citation_num)
            for fact_id in cluster.get("fact_ids") or []:
                fact = fact_map.get(str(fact_id))
                if not fact:
                    continue
                claim = str(fact.get("claim", "")).strip()
                if not claim:
                    continue
                source = str(fact.get("source", "")).strip()
                citation_num = resolve_citation_number(source, citation_map)
                fact_citations = []
                if citation_num:
                    cluster_citations.append(citation_num)
                    fact_citations.append(citation_num)
                elif cluster_citations:
                    fact_citations.extend(sorted(set(cluster_citations))[:2])
                citation = "".join(
                    f"[{number}]" for number in sorted(set(fact_citations))[:2]
                )
                line = f"- {claim} {citation}".strip()
                lines.append(line)
                if len(lines) >= max_facts:
                    break
            if cluster_citations and len(lines) < max_facts:
                cluster_topic = str(cluster.get("topic", "") or "").strip() or str(cluster_id)
                citation_tail = "".join(
                    f"[{number}]"
                    for number in sorted(set(cluster_citations))[:3]
                )
                lines.append(f"- {cluster_topic}相关来源 {citation_tail}".strip())
            if len(lines) >= max_facts:
                break
        if lines:
            section_packs[str(section)] = lines
    return section_packs


def build_section_evidence_text(section_packs: dict[str, list[str]]) -> str:
    if not section_packs:
        return ""
    lines: list[str] = []
    for section, items in section_packs.items():
        lines.append(f"## {section}")
        lines.extend(items)
        lines.append("")
    return "\n".join(lines).rstrip()


def align_evidence_digest_citations(
    digest: str,
    citation_map: dict[str, int],
) -> str:
    if not digest or not citation_map:
        return digest

    def replace_markdown(match: re.Match) -> str:
        label = match.group(1).strip()
        url = match.group(2).strip()
        citation_num = resolve_citation_number(url, citation_map)
        if not citation_num:
            citation_num = resolve_citation_number(label, citation_map)
        if citation_num:
            return f"[{citation_num}]"
        return match.group(0)

    def replace_url(match: re.Match) -> str:
        url = match.group(0)
        cleaned = url.rstrip(".,;:\"'<>")
        suffix = url[len(cleaned) :]
        citation_num = resolve_citation_number(cleaned, citation_map)
        if citation_num:
            return f"[{citation_num}]{suffix}"
        return url

    digest = re.sub(
        r"\[([^\]]+)\]\((https?://[^\s\)]+)\)",
        replace_markdown,
        digest,
    )
    digest = re.sub(r"https?://[^\s\)\]]+", replace_url, digest)
    return digest
