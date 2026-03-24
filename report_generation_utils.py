"""Utilities for report-contract planning and section assembly."""

import json
import re
from difflib import SequenceMatcher
from typing import Any, Optional
from urllib.parse import parse_qs, urlparse


def strip_section_title_numbering(value: str) -> str:
    """Strip heading markers and leading chapter numbering.

    去掉标题层级标记与前置章节编号，便于做章节语义匹配。
    """
    text = str(value or "").strip()
    if not text:
        return ""
    text = re.sub(r"^#{1,6}\s+", "", text)
    text = re.sub(r'(?i)<a\s+id="section-[^"]+"\s*></a>', "", text).strip()
    text = re.sub(r"^\s*\d+[\.\-、:：\)\]\s]+", "", text).strip()
    return text


def _extract_json_object_from_index(
    text: str, start_idx: int
) -> tuple[Optional[str], Optional[int]]:
    """从指定位置开始提取完整 JSON 对象。

    Extract a complete JSON object from a start index.
    """
    if start_idx < 0:
        return None, None
    brace_start = text.find("{", start_idx)
    if brace_start == -1:
        return None, None

    stack = []
    for idx in range(brace_start, len(text)):
        char = text[idx]
        if char in "{[":
            stack.append(char)
        elif char == "}" and stack and stack[-1] == "{":
            stack.pop()
            if not stack:
                return text[brace_start : idx + 1], idx + 1
        elif char == "]" and stack and stack[-1] == "[":
            stack.pop()
            if not stack:
                return text[brace_start : idx + 1], idx + 1
    return None, None


def extract_json_object_from_text(text: str) -> Optional[str]:
    """从原始文本中提取 JSON 对象。

    Extract a JSON object from raw text.
    """
    if not text or not isinstance(text, str):
        return None

    cleaned = re.sub(r"^\s*```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```\s*$", "", cleaned).strip()
    if cleaned and cleaned[0] in "{[":
        try:
            json.loads(cleaned)
            return cleaned
        except json.JSONDecodeError:
            pass

    json_str, _ = _extract_json_object_from_index(cleaned or text, 0)
    if not json_str:
        return None
    try:
        json.loads(json_str)
        return json_str
    except json.JSONDecodeError:
        return None


def normalize_report_section_key(value: str) -> str:
    """规范化章节键，便于做模糊匹配。

    Normalize section keys for fuzzy matching.
    """
    normalized = re.sub(
        r"\s+",
        "",
        strip_section_title_numbering(str(value or "")).lower(),
    )
    return re.sub(r"[^\w\u4e00-\u9fff]+", "", normalized)


def contains_chinese_text(value: str) -> bool:
    """Check whether text contains Chinese characters."""
    return bool(re.search(r"[\u4e00-\u9fff]", str(value or "")))


_DOI_PATTERN = re.compile(
    r"(?i)\b(?:doi[:\s]*|https?://(?:dx\.)?doi\.org/)?(10\.\d{4,9}/[-._;()/:A-Z0-9]+)"
)
_PATENT_PATTERN = re.compile(
    r"(?i)\b((?:CN|US|WO|EP|JP|KR)\s*\d{6,}[A-Z0-9]{0,3}|TW\s*I\s*\d{6,})\b"
)
_ARXIV_PATTERN = re.compile(
    r"(?i)\b(?:arxiv[:\s]*)?(\d{4}\.\d{4,5}(?:v\d+)?)\b"
)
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


def extract_doi_identifier(source: str) -> str:
    """Extract a DOI identifier from raw source text."""
    text = str(source or "").replace("*", "").replace("`", "").strip()
    if not text:
        return ""
    match = _DOI_PATTERN.search(text)
    if not match:
        return ""
    doi = str(match.group(1) or "").strip().rstrip(").,;:]>}")
    return doi.lower()


def extract_patent_identifier(source: str) -> str:
    """Extract a compact patent identifier from raw source text."""
    text = str(source or "").strip()
    if not text:
        return ""
    match = _PATENT_PATTERN.search(text)
    if not match:
        return ""
    patent = re.sub(r"[\s\-_/]+", "", str(match.group(1) or "").upper())
    if patent.startswith("TWI"):
        return patent
    if patent.startswith("TW"):
        return patent.replace("TWI", "TWI").replace("TW", "TWI", 1)
    return patent


def infer_public_source_url(source: str) -> str:
    """Infer a public URL from a raw source string when possible."""
    text = str(source or "").strip()
    if not text:
        return ""

    markdown_match = re.search(r"\((https?://[^\s\)]+)\)", text)
    if markdown_match:
        return markdown_match.group(1).rstrip(".,;:\"'<>")

    url_match = re.search(r"https?://[^\s\)\]\}]+", text)
    if url_match:
        return url_match.group(0).rstrip(".,;:\"'<>")

    doi = extract_doi_identifier(text)
    if doi:
        return f"https://doi.org/{doi}"

    arxiv_match = _ARXIV_PATTERN.search(text)
    if arxiv_match:
        arxiv_id = str(arxiv_match.group(1) or "").strip().lower()
        return f"https://arxiv.org/abs/{arxiv_id}"

    patent_id = extract_patent_identifier(text)
    if patent_id:
        return f"https://patents.google.com/patent/{patent_id}"

    return ""


def extract_reference_numbers_from_text(text: str) -> list[int]:
    """Extract unique numeric citations while preserving ascending order."""
    numbers = {
        int(match)
        for match in re.findall(r"\[(\d+)\](?:\(#ref-\d+\))?", str(text or ""))
        if str(match).isdigit()
    }
    return sorted(numbers)


def force_attach_citations_to_section_body(
    section_body: str,
    reference_numbers: list[int],
    *,
    target_unique: int = 2,
) -> str:
    """Attach missing citations to a grounded section without rewriting the body.

    This is used when the writer produced a substantive section but under-cited it.
    """
    body = str(section_body or "").strip()
    available = [int(number) for number in reference_numbers if int(number) > 0]
    if not body or not available:
        return body

    existing = set(extract_reference_numbers_from_text(body))
    if len(existing) >= max(1, int(target_unique or 1)):
        return body

    missing: list[int] = []
    for number in available:
        if number in existing or number in missing:
            continue
        missing.append(number)
        if len(existing) + len(missing) >= max(1, int(target_unique or 1)):
            break
    if not missing:
        return body

    citation_tail = "".join(f"[{number}]" for number in missing)
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", body) if part.strip()]
    if not paragraphs:
        return body

    first = paragraphs[0]
    if citation_tail not in first:
        first = first.rstrip("。.;； ")
        if re.search(r"[\u4e00-\u9fff]", first):
            first = f"{first}{citation_tail}。"
        else:
            first = f"{first} {citation_tail}."
        paragraphs[0] = first
    return "\n\n".join(paragraphs).strip()


def extract_source_aliases(source: str, label: str = "") -> set[str]:
    """Build alias identifiers so references and facts can be matched robustly."""
    aliases: set[str] = set()
    for raw_value in (source, label):
        value = str(raw_value or "").strip()
        if not value:
            continue
        aliases.add(value)
        aliases.add(value.lower())

        doi = extract_doi_identifier(value)
        if doi:
            aliases.add(doi)
            aliases.add(f"doi:{doi}")

        patent_id = extract_patent_identifier(value)
        if patent_id:
            aliases.add(patent_id)
            aliases.add(patent_id.lower())

        inferred_url = infer_public_source_url(value)
        if inferred_url:
            aliases.add(inferred_url)
            parsed = urlparse(inferred_url)
            domain = (parsed.netloc or "").lower()
            if domain:
                aliases.add(domain)
            base_url = (
                f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
                if parsed.scheme and parsed.netloc
                else ""
            )
            if base_url:
                aliases.add(base_url)

    return {alias for alias in aliases if str(alias or "").strip()}


def resolve_citation_number(
    source: str, citation_map: dict[str, int]
) -> Optional[int]:
    """Resolve a citation number from any normalized alias of the source."""
    if not source:
        return None
    for alias in extract_source_aliases(source):
        if alias in citation_map:
            return citation_map[alias]
    return None


def is_probably_low_value_reference(label: str, url: str) -> bool:
    """Detect reference targets that are usually profile/index pages instead of sources."""
    normalized_url = infer_public_source_url(url or label)
    if not normalized_url:
        return False

    parsed = urlparse(normalized_url)
    domain = (parsed.netloc or "").lower()
    path = (parsed.path or "").lower()
    query = parse_qs(parsed.query or "")
    normalized_label = str(label or "").strip().lower()

    if domain in {"orcid.org", "www.orcid.org"}:
        return True

    low_value_path_markers = (
        "/toc/",
        "/issue/",
        "/issues/",
        "/author/",
        "/authors/",
        "/profile/",
        "/people/",
        "/user/",
        "/users/",
        "/search",
        "/journal/",
        "/journals/",
        "/category/",
        "/tag/",
    )
    if any(marker in path for marker in low_value_path_markers):
        return True

    if path in {"", "/"} and normalized_label in {domain, f"www.{domain}".lstrip("www.")}:
        return True

    if domain == "pubs.acs.org" and path.startswith("/toc/"):
        return True

    if "articleRef" in query and "/doi/" not in path:
        return True

    return False


def build_reference_topic_hints(
    research_brief: str,
    evidence_facts: Optional[list[dict[str, Any]]] = None,
    evidence_clusters: Optional[list[dict[str, Any]]] = None,
    max_terms: int = 48,
) -> list[str]:
    """Build topic hints for reference filtering and ranking."""
    candidates: list[str] = []
    for text in (
        str(research_brief or ""),
        *[
            " ".join(
                [
                    str(fact.get("entity", "") or "").strip(),
                    str(fact.get("claim", "") or "").strip()[:120],
                ]
            )
            for fact in (evidence_facts or [])[:80]
        ],
        *[
            str(cluster.get("topic", "") or "").strip()
            for cluster in (evidence_clusters or [])[:40]
        ],
    ):
        if not text:
            continue
        candidates.extend(re.findall(r"[A-Za-z][A-Za-z0-9+._/-]{2,}", text))
        candidates.extend(re.findall(r"[\u4e00-\u9fff]{2,12}", text))

    hints: list[str] = []
    seen: set[str] = set()
    for item in candidates:
        normalized = normalize_report_section_key(item)
        if (
            not normalized
            or len(normalized) < 2
            or normalized.isdigit()
            or normalized in _REFERENCE_STOPWORDS
            or normalized in seen
        ):
            continue
        seen.add(normalized)
        hints.append(normalized)
        if len(hints) >= max_terms:
            break
    return hints


def score_reference_relevance(
    label: str,
    url: str,
    topic_hints: list[str],
    context_text: str = "",
    usage_count: int = 0,
) -> int:
    """Estimate how likely a reference is relevant to the current research topic."""
    searchable = normalize_report_section_key(
        " ".join(
            part
            for part in [str(label or ""), str(url or ""), str(context_text or "")]
            if str(part or "").strip()
        )
    )
    if not searchable:
        return usage_count * 4

    score = usage_count * 4
    for hint in topic_hints:
        if not hint:
            continue
        if hint == searchable:
            score += 12 + min(len(hint), 6)
            continue
        if hint in searchable:
            score += 5 + min(len(hint), 4)
            continue
        if len(hint) >= 5 and searchable in hint:
            score += 2

    if "solidstate" in searchable or "固态电池" in searchable:
        score += 4
    if any(marker in searchable for marker in ("patent", "专利", "环评", "8k", "investor", "年报", "doi")):
        score += 2
    return score


def should_keep_reference_entry(
    label: str,
    url: str,
    topic_hints: list[str],
    context_text: str = "",
    usage_count: int = 0,
) -> bool:
    """Decide whether a reference should survive final-report registry cleaning."""
    normalized_url = infer_public_source_url(url or label)
    if not normalized_url:
        return False
    relevance = score_reference_relevance(
        label,
        normalized_url,
        topic_hints,
        context_text=context_text,
        usage_count=usage_count,
    )
    if is_probably_low_value_reference(label, normalized_url):
        return usage_count >= 2 and relevance >= 12
    if usage_count > 0:
        return relevance >= 4
    return relevance >= 8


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


def should_retry_with_monolithic_report(
    used_parallel_report: bool,
    hard_evidence_gap: bool,
    coverage_total: int,
    coverage_ratio: float,
    parallel_acceptance_ratio: float,
    body_reference_count: int,
    minimum_body_references: int,
    reference_line_count: int,
    fact_source_count: int,
) -> bool:
    """Retry weak parallel output with one monolithic write when evidence is available."""
    if not used_parallel_report or hard_evidence_gap or coverage_total <= 0:
        return False
    evidence_rich = reference_line_count >= 3 and fact_source_count >= 3
    if not evidence_rich:
        return False
    weak_grounding = coverage_ratio < parallel_acceptance_ratio
    severe_reference_gap = body_reference_count <= max(1, minimum_body_references // 2)
    coverage_still_soft = coverage_ratio < max(0.55, parallel_acceptance_ratio + 0.2)
    weak_references = severe_reference_gap and coverage_still_soft
    return weak_grounding or weak_references


def should_enter_evidence_gap_mode(
    reference_line_count: int,
    fact_source_count: int,
    evidence_cluster_count: int,
    section_pack_count: int,
    observed_external_url_count: int,
    search_failure_hits: int,
    structured_findings_text: str = "",
    evidence_summary_text: str = "",
) -> bool:
    """Decide whether final report must switch to evidence-gap mode."""
    has_structured_evidence = bool(str(structured_findings_text or "").strip())
    has_evidence_summary = bool(str(evidence_summary_text or "").strip())
    no_grounded_evidence = (
        reference_line_count <= 0
        and fact_source_count <= 0
        and evidence_cluster_count <= 0
        and section_pack_count <= 0
    )
    if no_grounded_evidence:
        return True

    # Raw URLs in prompts or failed search traces are not enough; when the source
    # registry cannot form a usable reference list, the report should degrade
    # early instead of writing a long deterministic draft from thin evidence.
    if reference_line_count <= 0:
        if fact_source_count <= 1:
            return True
        if search_failure_hits >= 2 and (
            evidence_cluster_count <= 0
            or section_pack_count <= 0
            or (not has_structured_evidence and not has_evidence_summary)
        ):
            return True

    if reference_line_count < 2 and (
        observed_external_url_count < 4
        or fact_source_count < 3
        or evidence_cluster_count < 2
        or section_pack_count < 2
    ):
        return True

    return (
        reference_line_count <= 0
        and fact_source_count <= 0
        and not has_structured_evidence
        and not has_evidence_summary
        and observed_external_url_count <= 0
        and search_failure_hits >= 2
    )


def build_fallback_report_title(research_brief: str) -> str:
    """Build a concise deliverable title from a raw research brief."""
    raw = str(research_brief or "").strip()
    if not raw:
        return "深度研究报告"

    first_line = raw.splitlines()[0].strip()
    year_match = re.search(r"(20\d{2})\s*[–-]\s*(20\d{2})", first_line)
    year_suffix = (
        f"（{year_match.group(1)}-{year_match.group(2)}）"
        if year_match
        else ""
    )

    candidate = ""
    if re.match(r"^(我需要|请|请你|麻烦你|帮我|调研|研究|分析|希望你|需要你)", first_line):
        relation_match = re.search(
            r"^(?:我需要|请|请你|麻烦你|帮我|调研|研究|分析|希望你|需要你)?\s*(?:对|关于)(.+)$",
            first_line,
        )
        if relation_match:
            candidate = str(relation_match.group(1) or "").strip()
    if not candidate:
        relation_match = re.search(r"(?:^|[，,\s])对(?!未明确部分)(.+)$", first_line)
        if relation_match:
            candidate = str(relation_match.group(1) or "").strip()
    if not candidate:
        candidate = re.sub(
            r"^(我需要|请|请你|麻烦你|帮我|调研|研究|分析|希望你|需要你)\s*",
            "",
            first_line,
        ).strip()
    if not candidate and "对" in first_line:
        candidate = first_line.split("对", 1)[-1].strip()
    candidate = re.sub(r"[（(].*?[）)]", "", candidate).strip()
    candidate = re.split(r"[，。:：;；?？!！]", candidate)[0].strip()
    candidate = re.sub(r"^(在\s*20\d{2}.*?时间窗口内[,，]?)", "", candidate).strip()
    candidate = re.sub(r"^(针对|围绕|关于)\s*", "", candidate).strip()
    candidate = re.sub(r"^(一份|一个|一套|一张|一版)\s*", "", candidate).strip()
    candidate = re.sub(
        r"(并?对未明确部分请标注为.*|若未明确.*|报告语言为.*|并保留.*|并给出.*)$",
        "",
        candidate,
    ).strip()
    candidate = re.sub(
        r"(做系统分析|做详细分析|展开分析|进行分析|进行研究|做研究|研究一下|调研一下|详细分析)$",
        "",
        candidate,
    ).strip()
    candidate = re.sub(r"\s+", " ", candidate)
    candidate = re.sub(r"^[\{\[\(<\"'“”]+", "", candidate).strip()
    candidate = re.sub(r"[\}\]\)>\"'“”]+$", "", candidate).strip()
    candidate = candidate.strip("“”\"'`~!@#$%^&*+=|\\/:;,.?？！，。；：")
    candidate = re.sub(r"\s+", " ", candidate).strip()
    if re.match(r"^(于?未明确部分|开放式|官方链接|原始出处)", candidate):
        candidate = re.sub(
            r"^(我需要|请|请你|麻烦你|帮我|调研|研究|分析|希望你|需要你)\s*",
            "",
            first_line,
        ).strip()
        candidate = re.sub(r"[（(].*?[）)]", "", candidate).strip()
        candidate = re.split(r"[，。:：;；?？!！]", candidate)[0].strip()
        candidate = re.sub(
            r"(并?对未明确部分请标注为.*|若未明确.*|报告语言为.*|并保留.*|并给出.*)$",
            "",
            candidate,
        ).strip()
        candidate = re.sub(r"^(一份|一个|一套|一张|一版)\s*", "", candidate).strip()
        candidate = candidate.strip("“”\"'`~!@#$%^&*+=|\\/:;,.?？！，。；：")
        candidate = re.sub(r"\s+", " ", candidate).strip()

    if contains_chinese_text(first_line):
        topic = re.sub(r"(研究报告|分析报告|报告)$", "", candidate or "深度研究").strip()
        topic = (topic or "深度研究")[:28].rstrip("，。、；： ")
        title = f"{topic}研究报告"
        if year_suffix and year_suffix not in title:
            title += year_suffix
        return title

    topic = re.sub(
        r"(?i)\b(research report|analysis report|report)\b\s*$",
        "",
        candidate or "Deep",
    ).strip()
    topic = (topic or "Deep")[:48].rstrip(" ,.:;")
    title = f"{topic} Research Report"
    if year_suffix:
        title += f" {year_suffix}"
    return title


def match_report_section_keys(
    requested_keys: list[str],
    available_keys: list[str],
    section_title: str = "",
    section_purpose: str = "",
    max_matches: int = 3,
) -> list[str]:
    """根据请求键与章节语义匹配最相关的证据包键。

    Match requested keys and section semantics to available evidence-pack keys.
    """
    if not available_keys:
        return []

    available_index = {
        key: normalize_report_section_key(key) for key in available_keys if str(key).strip()
    }
    token_candidates = [
        str(item or "").strip()
        for item in [*requested_keys, section_title, section_purpose]
        if str(item or "").strip()
    ]
    normalized_candidates = [
        normalize_report_section_key(item) for item in token_candidates if item
    ]
    keyword_candidates = []
    for item in token_candidates:
        keyword_candidates.extend(
            [
                normalize_report_section_key(token)
                for token in re.split(r"[^\w\u4e00-\u9fff]+", item)
                if len(token.strip()) >= 2
            ]
        )
    substring_candidates = []
    for candidate in normalized_candidates:
        if len(candidate) >= 2:
            substring_candidates.extend(
                candidate[idx : idx + 2] for idx in range(len(candidate) - 1)
            )

    scored: list[tuple[int, str]] = []
    for original_key, normalized_key in available_index.items():
        score = 0
        for candidate in normalized_candidates:
            if not candidate:
                continue
            if candidate == normalized_key:
                score = max(score, 100 + len(candidate))
            elif candidate in normalized_key:
                score = max(score, 70 + len(candidate))
            elif normalized_key in candidate:
                score = max(score, 60 + len(normalized_key))
        for token in keyword_candidates:
            if token and token in normalized_key:
                score += min(len(token), 8)
        for token in substring_candidates:
            if token and token in normalized_key:
                score += 2
        if score > 0:
            scored.append((score, original_key))

    scored.sort(key=lambda item: (-item[0], available_keys.index(item[1])))
    matched = []
    for _, key in scored:
        if key not in matched:
            matched.append(key)
        if len(matched) >= max_matches:
            break
    return matched


def rebalance_report_section_targets(
    sections: list[dict[str, Any]],
    target_min_chars: int,
) -> list[dict[str, Any]]:
    """为各章节分配更稳定的目标字数。

    Rebalance target character budgets across sections.
    """
    if not sections:
        return sections

    total_target = max(target_min_chars, max(len(sections) * 1400, 8000))
    weighted_sections: list[tuple[dict[str, Any], float]] = []
    for idx, section in enumerate(sections):
        mode = str(section.get("write_mode", "") or "").lower()
        if idx == 0 or mode == "summary":
            weight = 1.2
        elif idx == len(sections) - 1 or mode == "conclusion":
            weight = 1.3
        else:
            weight = 1.7
        weighted_sections.append((section, weight))

    total_weight = sum(weight for _, weight in weighted_sections) or 1.0
    for section, weight in weighted_sections:
        requested_target = int(section.get("target_chars") or 0)
        balanced_target = int(total_target * weight / total_weight)
        section["target_chars"] = max(requested_target, balanced_target, 1200)
    return sections


def build_fallback_report_contract(
    research_brief: str,
    available_keys: list[str],
    target_min_chars: int,
) -> dict[str, Any]:
    """在计划模型失败时生成一个可用的默认报告契约。

    Build a usable fallback report contract when planning fails.
    """
    chinese = contains_chinese_text(research_brief)
    if chinese:
        canonical_sections = [
            ("现状与关键事实", "梳理当前公开可验证的事实、信息缺口与观察边界。"),
            ("商业化时间判断", "判断落地时间窗口、前置条件与可能顺延因素。"),
            ("领先参与者与竞争格局", "比较关键参与者的路线、节奏、优势与约束。"),
            ("风险与不确定性", "总结反证、争议点、失效条件与监测信号。"),
        ]
        summary_title = "1. 执行摘要"
        conclusion_title = "结论与建议"
        summary_purpose = "概括最重要的判断、证据基础、时间窗口与边界条件。"
        conclusion_purpose = "在综合主体章节后收束结论，并给出适用条件、优先级和预期影响。"
        summary_must_cover = ["核心判断", "时间窗口", "主要支撑证据", "边界条件"]
        body_must_cover = ["事实基础", "机制或因果", "权衡或限制条件"]
        conclusion_must_cover = ["结论收束", "风险边界", "建议优先级", "预期影响"]
    else:
        canonical_sections = [
            ("Current State and Key Facts", "Summarize validated facts, key gaps, and evidence boundaries."),
            ("Commercialization Timing", "Estimate the landing window, gating conditions, and delay triggers."),
            ("Leading Players and Competitive Landscape", "Compare the main participants, routes, strengths, and constraints."),
            ("Risks and Uncertainties", "Cover counter-evidence, disputes, failure conditions, and monitoring signals."),
        ]
        summary_title = "1. Executive Summary"
        conclusion_title = "Conclusions and Recommendations"
        summary_purpose = "Summarize the most important judgments, evidence basis, timing window, and boundary conditions."
        conclusion_purpose = "Close the report after the core chapters and provide applicability, priority, and expected impact."
        summary_must_cover = ["core judgment", "timing window", "supporting evidence", "boundary conditions"]
        body_must_cover = ["factual basis", "mechanism or causality", "trade-offs or constraints"]
        conclusion_must_cover = ["conclusion", "risk boundary", "priority", "expected impact"]

    sections = [
        {
            "title": summary_title,
            "purpose": summary_purpose,
            "target_chars": 1800,
            "write_mode": "summary",
            "evidence_keys": match_report_section_keys(
                [canonical_sections[0][0], canonical_sections[1][0]],
                available_keys,
                section_title=canonical_sections[0][0],
                section_purpose=canonical_sections[1][0],
                max_matches=2,
            ),
            "must_cover": summary_must_cover,
            "avoid_overlap_with": [],
        }
    ]
    for idx, (title, purpose) in enumerate(canonical_sections, start=2):
        sections.append(
            {
                "title": f"{idx}. {title}",
                "purpose": purpose,
                "target_chars": 2200,
                "write_mode": "parallel",
                "evidence_keys": match_report_section_keys(
                    [title],
                    available_keys,
                    section_title=title,
                    section_purpose=purpose,
                ),
                "must_cover": body_must_cover,
                "avoid_overlap_with": [summary_title, f"{len(canonical_sections) + 2}. {conclusion_title}"],
            }
        )
    sections.append(
        {
            "title": f"{len(sections) + 1}. {conclusion_title}",
            "purpose": conclusion_purpose,
            "target_chars": 1800,
            "write_mode": "conclusion",
            "evidence_keys": match_report_section_keys(
                [item[0] for item in canonical_sections[:3]],
                available_keys,
                section_title=conclusion_title,
                section_purpose=conclusion_purpose,
                max_matches=3,
            ),
            "must_cover": conclusion_must_cover,
            "avoid_overlap_with": [item["title"] for item in sections[:-1]],
        }
    )
    return {
        "title": build_fallback_report_title(research_brief),
        "sections": rebalance_report_section_targets(sections, target_min_chars),
    }


def parse_report_contract_payload(
    raw_text: str,
    available_keys: list[str],
    target_min_chars: int,
) -> Optional[dict[str, Any]]:
    """解析并清洗模型返回的报告契约 JSON。

    Parse and sanitize the report contract JSON produced by the model.
    """
    if not raw_text:
        return None
    payload_text = extract_json_object_from_text(raw_text) or raw_text
    try:
        payload = json.loads(payload_text)
    except Exception:
        return None

    title = str(payload.get("title") or payload.get("report_title") or "").strip()
    raw_sections = payload.get("sections") or []
    if not title or not isinstance(raw_sections, list):
        return None

    cleaned_sections: list[dict[str, Any]] = []
    for idx, raw_section in enumerate(raw_sections):
        if not isinstance(raw_section, dict):
            continue
        section_title = str(
            raw_section.get("title")
            or raw_section.get("section_title")
            or raw_section.get("name")
            or ""
        ).strip()
        if not section_title:
            continue
        purpose = str(
            raw_section.get("purpose")
            or raw_section.get("focus")
            or raw_section.get("objective")
            or ""
        ).strip()
        try:
            target_chars = int(raw_section.get("target_chars") or 0)
        except Exception:
            target_chars = 0
        requested_keys = raw_section.get("evidence_keys") or []
        if not isinstance(requested_keys, list):
            requested_keys = []
        evidence_keys = match_report_section_keys(
            [str(item) for item in requested_keys],
            available_keys,
            section_title=section_title,
            section_purpose=purpose,
        )
        must_cover_raw = raw_section.get("must_cover") or []
        if not isinstance(must_cover_raw, list):
            must_cover_raw = []
        must_cover = [
            str(item).strip() for item in must_cover_raw if str(item or "").strip()
        ][:5]
        overlap_raw = raw_section.get("avoid_overlap_with") or []
        if not isinstance(overlap_raw, list):
            overlap_raw = []
        avoid_overlap_with = [
            str(item).strip() for item in overlap_raw if str(item or "").strip()
        ][:6]
        write_mode = str(raw_section.get("write_mode") or "").strip().lower()
        if idx == 0:
            write_mode = "summary"
        elif idx == len(raw_sections) - 1:
            write_mode = "conclusion"
        elif write_mode not in {"parallel", "serial"}:
            write_mode = "parallel"

        cleaned_sections.append(
            {
                "title": section_title,
                "purpose": purpose,
                "target_chars": target_chars,
                "write_mode": write_mode,
                "evidence_keys": evidence_keys,
                "must_cover": must_cover,
                "avoid_overlap_with": avoid_overlap_with,
            }
        )

    if len(cleaned_sections) < 3:
        return None
    return {
        "title": title,
        "sections": rebalance_report_section_targets(cleaned_sections, target_min_chars),
    }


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


def count_valid_reference_numbers(
    text: str,
    max_reference_number: int,
) -> set[int]:
    """Return only numeric references that exist in the current reference list."""
    numbers: set[int] = set()
    if not text or max_reference_number <= 0:
        return numbers
    for match in re.findall(r"\[(\d+)\]", str(text)):
        try:
            value = int(match)
        except ValueError:
            continue
        if 1 <= value <= max_reference_number:
            numbers.add(value)
    return numbers


def strip_unsupported_numeric_references(
    text: str,
    max_reference_number: int,
) -> tuple[str, int]:
    """Remove numeric inline references that cannot be resolved in references."""
    if not text:
        return text, 0

    removed = 0

    def replace_marker(match: re.Match) -> str:
        nonlocal removed
        raw_number = str(match.group(1) or "").strip()
        if not raw_number:
            return match.group(0)
        try:
            number = int(raw_number)
        except ValueError:
            return match.group(0)
        if 1 <= number <= max_reference_number:
            return match.group(0)
        removed += 1
        return ""

    cleaned = re.sub(r"\[(\d+)\](?!\()", replace_marker, str(text))
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip(), removed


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


def build_reference_subset(
    reference_lines: list[str],
    numbers: set[int],
    max_lines: int = 12,
) -> str:
    """按引用编号筛选局部参考资料。

    Build a local reference subset filtered by citation numbers.
    """
    if not reference_lines:
        return ""
    selected_lines = []
    if numbers:
        for line in reference_lines:
            match = re.search(r"\[(\d+)\]", line)
            if match and int(match.group(1)) in numbers:
                selected_lines.append(line)
    if not selected_lines:
        selected_lines = reference_lines[:max_lines]
    return "\n".join(selected_lines[:max_lines])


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


def report_text_looks_like_failure(report_text: str) -> bool:
    """Detect placeholder report text that actually means report generation failed.

    识别表面返回成功、实则是错误占位文本的最终报告。
    """
    text = str(report_text or "").strip().lower()
    if not text:
        return True
    markers = (
        "error generating final report",
        "最终报告生成超时",
        "report generation failed",
        "maximum retries exceeded",
    )
    return any(marker in text for marker in markers)


def split_report_references(report_text: str) -> tuple[str, str]:
    """Split report text into main body and references section."""
    text = str(report_text or "")
    match = re.search(
        r"(?m)^##\s+(参考资料|参考文献|References|Sources)\s*$",
        text,
    )
    if not match:
        return text.strip(), ""
    return text[: match.start()].rstrip(), text[match.start() :].lstrip()


def extract_report_sections(report_text: str) -> list[dict[str, Any]]:
    """Extract second-level report sections with clean titles and body lengths."""
    main_body, _ = split_report_references(report_text)
    if not main_body:
        return []

    pattern = re.compile(
        r'(?m)^##\s+(.+?)(?:\s+<a\s+id="(section-[^"]+)"\s*></a>)?\s*$'
    )
    matches = list(pattern.finditer(main_body))
    sections: list[dict[str, Any]] = []
    for idx, match in enumerate(matches):
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(main_body)
        raw_title = str(match.group(1) or "").strip()
        title = re.sub(r'<a\s+id="section-[^"]+"\s*></a>', "", raw_title).strip()
        body = str(main_body[start:end] or "").strip()
        anchor = str(match.group(2) or "").strip()
        if not title:
            continue
        sections.append(
            {
                "title": title,
                "normalized_title": strip_section_title_numbering(title),
                "anchor": anchor,
                "body": body,
                "body_chars": len(body),
            }
        )
    return sections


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


def verify_report_contract_alignment(
    report_text: str,
    report_contract: dict[str, Any],
) -> dict[str, Any]:
    """Verify that a report roughly follows its contract title and section layout."""
    title_match = re.search(r"(?m)^#\s+(.+?)\s*$", str(report_text or ""))
    actual_title = str(title_match.group(1) or "").strip() if title_match else ""
    expected_title = str((report_contract or {}).get("title") or "").strip()
    expected_sections = [
        str(section.get("title") or "").strip()
        for section in ((report_contract or {}).get("sections") or [])
        if str(section.get("title") or "").strip()
    ]
    missing_sections = [
        section_title
        for section_title in expected_sections
        if f"## {section_title}" not in str(report_text or "")
    ]
    return {
        "title_matches": (not expected_title) or actual_title == expected_title,
        "missing_sections": missing_sections,
        "expected_section_count": len(expected_sections),
    }


def verify_report_references(report_text: str) -> dict[str, Any]:
    """Verify references section and inline citation presence."""
    main_body, references = split_report_references(report_text)
    reference_lines = re.findall(r"(?m)^\[(\d+)\]\s+.+$", references)
    body_reference_numbers = count_valid_reference_numbers(
        main_body,
        max((int(num) for num in reference_lines), default=0),
    )
    return {
        "has_references_section": bool(references.strip()),
        "reference_count": len(reference_lines),
        "body_reference_count": len(body_reference_numbers),
    }


def verify_report_mode_compliance(
    report_text: str,
    mode: str,
    minimum_body_chars: int = 0,
) -> dict[str, Any]:
    """Verify that the report respects the selected delivery mode."""
    normalized_mode = str(mode or "").strip().lower()
    main_body, _ = split_report_references(report_text)
    main_body_length = len(str(main_body or ""))
    numeric_claim_count = len(
        re.findall(
            r"\b(?:19|20)\d{2}\b|"
            r"\b\d+(?:\.\d+)?\s*(?:%|％|GWh|MWh|kWh|Wh/kg|Wh/L|亿元|万美元)\b|"
            r"\$\s?\d+(?:\.\d+)?(?:/\s?kWh)?|"
            r"\bIRR\s*\d+(?:\.\d+)?%?",
            main_body,
            flags=re.IGNORECASE,
        )
    )
    reasons: list[str] = []
    if normalized_mode == "bounded_report" and numeric_claim_count >= 4:
        reasons.append("bounded_report_contains_strong_numeric_claims")
    effective_min_chars = max(0, int(minimum_body_chars or 0))
    if normalized_mode == "standard_report":
        if effective_min_chars > 0 and main_body_length < effective_min_chars:
            reasons.append("report_body_below_min_chars")
        elif main_body_length < 4000:
            reasons.append("standard_report_body_too_short")
    return {
        "mode": normalized_mode,
        "numeric_claim_count": numeric_claim_count,
        "main_body_chars": main_body_length,
        "minimum_body_chars": effective_min_chars,
        "reasons": reasons,
    }


def build_report_verification_result(
    report_text: str,
    report_contract: dict[str, Any],
    delivery_mode: str,
    minimum_body_chars: int = 0,
    section_attempt_summary: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Build a single verification payload for final report generation."""
    contract_check = verify_report_contract_alignment(report_text, report_contract)
    reference_check = verify_report_references(report_text)
    mode_check = verify_report_mode_compliance(
        report_text,
        delivery_mode,
        minimum_body_chars=minimum_body_chars,
    )
    reasons: list[str] = []
    if not contract_check["title_matches"]:
        reasons.append("report_title_mismatch")
    if contract_check["missing_sections"]:
        reasons.append("report_missing_contract_sections")
    if not reference_check["has_references_section"]:
        reasons.append("missing_references_section")
    if reference_check["body_reference_count"] <= 0:
        reasons.append("missing_body_references")
    reasons.extend(mode_check["reasons"])
    section_summary = (
        section_attempt_summary
        if isinstance(section_attempt_summary, dict)
        else {}
    )
    return {
        "passes": not reasons,
        "mode": str(delivery_mode or ""),
        "rewrite_applied": False,
        "reasons": reasons,
        "metrics": {
            **contract_check,
            **reference_check,
            **mode_check,
            "report_length": len(str(report_text or "")),
            "section_attempt_summary": section_summary,
        },
    }


def build_report_plan(
    report_contract: dict[str, Any],
    delivery_mode: str,
    section_evidence_packs: dict[str, list[str]],
    *,
    coverage_ratio: float = 0.0,
    fact_source_count: int = 0,
    reference_count: int = 0,
    hard_evidence_gap: bool = False,
) -> dict[str, Any]:
    """Build a compact, testable report plan for downstream writing.

    计划只描述结构与证据可用性，不直接生成正文。
    """
    contract = report_contract if isinstance(report_contract, dict) else {}
    sections = []
    for section in contract.get("sections") or []:
        if not isinstance(section, dict):
            continue
        title = str(section.get("title", "") or "").strip()
        evidence_keys = [
            str(key).strip()
            for key in (section.get("evidence_keys") or [])
            if str(key).strip()
        ]
        sections.append(
            {
                "title": title,
                "purpose": str(section.get("purpose", "") or "").strip(),
                "write_mode": str(section.get("write_mode", "") or "").strip() or "parallel",
                "target_chars": int(section.get("target_chars", 0) or 0),
                "evidence_keys": evidence_keys,
                "available_evidence_keys": [
                    key for key in evidence_keys if key in section_evidence_packs
                ],
            }
        )

    return {
        "title": str(contract.get("title", "") or "").strip(),
        "mode": str(delivery_mode or "").strip(),
        "outline": [section.get("title", "") for section in sections if section.get("title")],
        "sections": sections,
        "section_evidence_packs": {
            str(key): list(value[:8]) if isinstance(value, list) else []
            for key, value in (section_evidence_packs or {}).items()
        },
        "metrics": {
            "coverage_ratio": float(coverage_ratio or 0.0),
            "fact_source_count": int(fact_source_count or 0),
            "reference_count": int(reference_count or 0),
            "hard_evidence_gap": bool(hard_evidence_gap),
        },
    }


def extract_evidence_gap_lines(
    text: str,
    markers: list[str],
    max_items: int = 6,
) -> list[str]:
    """Extract distinct lines that describe evidence gaps or search scope.

    从日志式文本中提取与证据缺口、检索范围相关的关键句。
    """
    if not text or not markers or max_items <= 0:
        return []

    normalized_markers = [str(marker or "").lower() for marker in markers if str(marker or "").strip()]
    internal_markers = [
        "financial_calculator_tool",
        "think_tool",
        "conductresearch",
        "researchcomplete",
        "tool_calls",
        "tool call",
        "professional analysis matrix",
        "research value score",
        "independent_sources_count",
        "estimated_dimension_coverage",
        "ai 研究员",
        "绩效评估",
        "维度 覆盖率",
        "独立来源数",
        "审查反馈：",
    ]
    candidates: list[str] = []
    for raw_line in re.split(r"[\n\r]+", str(text)):
        line = str(raw_line or "").strip()
        if not line:
            continue
        line = re.sub(r"^[\-\*\d\.\)\(、:：\s]+", "", line).strip()
        line = re.sub(r"<[^>]+>", "", line).strip()
        line = line.replace("**", "").replace("__", "").strip("*#` ").strip()
        line = re.sub(r"\s{2,}", " ", line).strip()
        if len(line) < 10 or len(line) > 240:
            continue
        lowered = line.lower()
        if any(marker in lowered for marker in internal_markers):
            continue
        if any(marker in lowered for marker in normalized_markers):
            candidates.append(line)

    deduped: list[str] = []
    seen: set[str] = set()
    for line in candidates:
        signature = re.sub(r"[^\w\u4e00-\u9fff]+", "", line).lower()
        if not signature or signature in seen:
            continue
        seen.add(signature)
        deduped.append(line)
        if len(deduped) >= max_items:
            break
    return deduped


def extract_research_questions(
    research_brief: str,
    max_items: int = 5,
) -> list[str]:
    """Extract compact user-facing research questions from a brief.

    从研究简报中提取适合写进报告的问题列表。
    """
    if not research_brief or max_items <= 0:
        return []

    questions: list[str] = []
    seen: set[str] = set()
    normalized = str(research_brief).replace("\r\n", "\n").replace("\r", "\n")
    enumerated_matches = re.findall(
        r"(?:^|[：:\n])\s*(\d+\)[^\n]+?)(?=(?:\s+\d+\)|$))",
        normalized,
        flags=re.MULTILINE,
    )
    if enumerated_matches:
        raw_parts = enumerated_matches
    else:
        raw_parts = re.split(r"(?:\n+|(?<=。)|(?<=\.)|(?<=；)|(?<=;))", normalized)
    for raw in raw_parts:
        item = str(raw or "").strip()
        if len(item) > 120:
            sub_parts = re.split(r"[，,、]\s*|(?<=：)", item)
            raw_parts.extend(sub_parts)
            continue
        item = re.sub(r"^\d+[\.\)、:：\s]+", "", item).strip()
        item = re.sub(r"^(请|需要|希望|目标是|要求)\s*", "", item).strip()
        item = re.sub(r"^(同时|另外|并且|最后|优先|必须)\s*", "", item).strip()
        item = re.sub(r"\s+", " ", item).strip("：:;；。.")
        if len(item) < 12 or len(item) > 120:
            continue
        if item.startswith(("B2C", "O2O", "GMV", "CRM")) and len(item) < 20:
            continue
        signature = re.sub(r"[^\w\u4e00-\u9fff]+", "", item).lower()
        if not signature or signature in seen:
            continue
        seen.add(signature)
        questions.append(item)
        if len(questions) >= max_items:
            break
    return questions


def extract_provisional_findings_lines(
    text: str,
    max_items: int = 6,
) -> list[str]:
    """Extract user-facing provisional findings that are still below citation quality bar."""
    if not text or max_items <= 0:
        return []
    lines: list[str] = []
    seen: set[str] = set()
    source_markers = (
        "官方",
        "纪要",
        "财报",
        "年报",
        "公告",
        "白皮书",
        "technical workshop",
        "business update",
        "investor presentation",
        "sec",
        "10-k",
        "nature",
        "joule",
    )
    for raw_line in re.split(r"[\n\r]+", str(text)):
        line = str(raw_line or "").strip()
        line = re.sub(r"^[\-\*\d\.\)\(、:：\s]+", "", line).strip()
        line = re.sub(r"<[^>]+>", "", line).strip()
        line = re.sub(r"\s{2,}", " ", line)
        if len(line) < 18 or len(line) > 260:
            continue
        lowered = line.lower()
        if "未获取到" in line or "未检索到" in line or "未找到" in line or "无有效结果" in lowered:
            continue
        if "|" in line and line.count("|") >= 2:
            line = re.sub(r"\|", " | ", line)
        if not any(marker in lowered for marker in source_markers):
            continue
        signature = re.sub(r"[^\w\u4e00-\u9fff]+", "", lowered)
        if not signature or signature in seen:
            continue
        seen.add(signature)
        lines.append(line)
        if len(lines) >= max_items:
            break
    return lines


def build_evidence_gap_report(
    research_brief: str,
    findings_text: str,
    messages_text: str,
) -> str:
    """Build a readable deliverable report for no-source / tool-failure cases.

    为无来源或工具失效场景生成可交付的“证据缺口报告”。
    """
    combined_text = "\n".join(
        part for part in [str(findings_text or "").strip(), str(messages_text or "").strip()] if part
    ).strip()
    chinese = contains_chinese_text(f"{research_brief}\n{combined_text}")
    title = build_fallback_report_title(research_brief)

    def build_followup_lines() -> list[str]:
        if chinese:
            return [
                "优先补抓官方文档、产品白皮书、标准原文、监管文件和原始论文，而不是继续扩大泛搜索。",
                "对需要具体数值、案例、流程或约束条件的判断，必须优先补原始披露、接口文档、官方案例或数据库原文。",
                "如需内部化或场景化数据，建议增加厂商资料、客户案例、付费数据库或人工核验链路，并明确哪些字段需要本地补录。",
            ]
        return [
            "Prioritize official documentation, product white papers, standards text, regulatory filings, and original papers over broader search expansion.",
            "For any judgment that needs hard numbers, examples, workflows, or constraints, recover original disclosures, API docs, official case studies, or database records first.",
            "If the task depends on internal or scenario-specific data, add vendor material, customer case packs, paid databases, or manual verification, and list the fields that still require local input.",
        ]

    if chinese:
        title = re.sub(r"研究报告$", "", title).strip() + "证据缺口报告"
        summary_body = (
            "本次任务未能形成常规意义上的证据型研究报告。主要原因不是结论已经明确，而是在当前运行环境下，"
            "检索工具多次返回空结果或无法提供可核验的一手网页内容，导致关键判断无法满足最基本的来源门槛。"
        )
        boundary_body = (
            "因此，凡是涉及时间点、效果评估、关键排序、成本收益、合规要求、架构取舍或商业绑定关系等需要明确来源支持的结论，"
            "当前都不能写成确定判断，只能保留为待验证问题。"
        )
        sections = [
            {
                "title": "1. 执行摘要",
                "body": summary_body + "\n\n" + boundary_body,
            },
            {
                "title": "2. 本次任务试图回答的问题",
                "body": "\n".join(
                    f"- {item}" for item in (
                        extract_research_questions(research_brief, max_items=6)
                        or ["本次任务的核心判断", "关键参与方与约束条件", "主要风险与待验证事项"]
                    )
                ),
            },
            {
                "title": "3. 本次检索范围与失败现象",
                "body": "\n".join(
                    f"- {item}" for item in (
                        extract_evidence_gap_lines(
                            combined_text,
                            markers=[
                                "检索范围",
                                "关键词",
                                "site:",
                                "搜索api",
                                "无有效结果",
                                "no valid search results",
                                "工具失效",
                                "已尝试",
                                "查询",
                            ],
                            max_items=8,
                        )
                        or [
                            "当前日志显示，研究员已多次尝试中英文关键词、公司名、技术路线、风险词和时间窗口组合查询。",
                            "检索工具在多轮调用中反复返回空结果或无有效网页内容，无法形成可追溯引用链。",
                        ]
                    )
                ),
            },
            {
                "title": "4. 当前能够确认的边界",
                "body": "\n".join(
                    f"- {item}" for item in (
                        extract_evidence_gap_lines(
                            combined_text,
                            markers=[
                                "无法",
                                "未获取到",
                                "未检索到",
                                "未披露",
                                "证据缺口",
                                "一手",
                                "双源",
                            ],
                            max_items=8,
                        )
                        or [
                            "本次运行未拿到满足质量门槛的外部可引用来源。",
                            "当前不足以支持关键判断、量化口径、流程约束或实施边界的确定性写法。",
                            "后续若没有官方文档、监管文件、标准原文、厂商资料或原始论文，相关结论仍应保持待验证状态。",
                        ]
                    )
                ),
            },
            {
                "title": "5. 已获取但尚未满足引用门槛的公开线索",
                "body": "\n".join(
                    f"- {item}" for item in (
                        extract_provisional_findings_lines(
                            combined_text,
                            max_items=6,
                        )
                        or [
                            "本次运行可能捕捉到零散的公开线索，但尚未形成可直接引用的稳定证据链。",
                            "只要来源原文、发布时间、主体身份或上下文口径仍不完整，就不应把这些线索直接写成最终结论。",
                        ]
                    )
                ),
            },
            {
                "title": "6. 当前不能下结论的关键问题",
                "body": "\n".join(
                    f"- {item}" for item in (
                        extract_research_questions(research_brief, max_items=6)
                        or ["关键结论如何成立", "哪些口径仍未公开", "哪些风险需要补充证据"]
                    )
                )
                + "\n\n"
                + "这些问题不是已经被证伪，而是当前证据条件不足，继续写成结论只会把检索缺口误写成事实。",
            },
            {
                "title": "7. 建议的补证路径",
                "body": "\n".join(
                    f"- {item}" for item in build_followup_lines()
                ),
            },
        ]
        report = render_report_markdown(title, sections)
        return report.rstrip() + "\n\n### 参考资料\n暂无可核验公开来源；本次输出仅说明证据边界、检索范围与补证方向。\n"

    title = re.sub(r"(?i)\bResearch Report\b$", "", title).strip() + " Evidence Gap Report"
    sections = [
        {
            "title": "1. Executive Summary",
            "body": (
                "This run did not produce a normal evidence-backed research report. "
                "The main issue was not that the answer had become clear, but that the search path failed to produce traceable primary web sources."
                "\n\n"
                "As a result, any claim on timing, leadership ranking, cost, regulation, or capacity should remain unconfirmed in this run."
            ),
        },
        {
            "title": "2. Questions This Run Tried to Answer",
            "body": "\n".join(
                f"- {item}" for item in (
                    extract_research_questions(research_brief, max_items=6)
                    or ["commercialization timing", "leading players", "supply-chain and geopolitical risks", "technical and regulatory pitfalls"]
                )
            ),
        },
        {
            "title": "3. Search Scope and Failure Pattern",
            "body": "\n".join(
                f"- {item}" for item in (
                    extract_evidence_gap_lines(
                        combined_text,
                        markers=[
                            "search api",
                            "no valid search results",
                            "query",
                            "keyword",
                            "site:",
                            "tool failure",
                            "attempted",
                        ],
                        max_items=8,
                    )
                    or [
                        "The log shows multiple search attempts across company names, technology routes, risk terms, and time windows.",
                        "The search path repeatedly returned empty or unusable results, so a traceable citation chain could not be built.",
                    ]
                )
            ),
        },
        {
            "title": "4. What Can Be Confirmed at This Stage",
            "body": "\n".join(
                f"- {item}" for item in (
                    extract_evidence_gap_lines(
                        combined_text,
                        markers=[
                            "unable",
                            "not obtain",
                            "not retrieve",
                            "undisclosed",
                            "evidence gap",
                            "primary",
                            "two independent sources",
                        ],
                        max_items=8,
                    )
                    or [
                        "This run did not obtain external sources that met the quality bar for direct citation.",
                        "That means timing, ranking, ROI, compliance, or architecture-tradeoff claims cannot be written as firm conclusions here.",
                    ]
                )
            ),
        },
        {
            "title": "5. Priority Follow-up Paths",
            "body": "\n".join(
                f"- {item}" for item in build_followup_lines()
            ),
        },
    ]
    report = render_report_markdown(title, sections)
    return report.rstrip() + "\n\n### References\nNo verifiable public references were available in this run; this output documents the evidence boundary, search scope, and next validation path.\n"


def render_report_markdown(
    report_title: str,
    ordered_sections: list[dict[str, str]],
) -> str:
    """组装主标题、目录与章节正文。

    Assemble the final markdown report body.
    """
    lines = [f"# {report_title} <a id=\"section-1\"></a>", "", "## 目录", ""]
    for idx, section in enumerate(ordered_sections, start=2):
        title = str(section.get("title") or "").strip()
        if title:
            lines.append(f"* [{title}](#section-{idx})")
    lines.append("")
    for idx, section in enumerate(ordered_sections, start=2):
        title = str(section.get("title") or "").strip()
        body = str(section.get("body") or "").strip()
        if not title:
            continue
        if not body:
            body = (
                "本章节未能完成独立写作，当前先保留已确认的研究边界、已检索范围与待补充证据，"
                "以保证整份报告结构完整并可继续补写。"
            )
        lines.extend(
            [
                f"## {title} <a id=\"section-{idx}\"></a>",
                "",
                body,
                "",
            ]
        )
    return "\n".join(lines).strip() + "\n"


def format_user_facing_report(report_text: str) -> str:
    """Convert an internally-assembled markdown draft into a deliverable report.

    移除内部锚点/链接与明显的拼装痕迹，让导出的报告更适合直接阅读。
    """
    if not report_text:
        return ""

    cleaned = str(report_text).replace("\r\n", "\n").replace("\r", "\n")
    has_chinese = bool(re.search(r"[\u4e00-\u9fff]", cleaned))
    cleaned = re.sub(r"\[(\d+)\]\(#ref-\d+\)", r"[\1]", cleaned)
    cleaned = re.sub(r'(?m)^([*+-]\s*)\[([^\]]+)\]\(#section-\d+\)\s*$', r"\1\2", cleaned)
    cleaned = re.sub(r'\s*<a\s+id="section-[^"]+"\s*></a>', "", cleaned)
    cleaned = re.sub(r'\s*<a\s+id="ref-\d+"\s*></a>', "", cleaned)
    cleaned = re.sub(r"(?m)^\s*---+\s*$", "", cleaned)

    cleaned = re.sub(
        r"(?im)^#{2,3}\s*(参考资料|参考文献|来源|來源|references?|sources?)\s*$",
        "## 参考资料" if has_chinese else "## References",
        cleaned,
    )
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip() + "\n"
