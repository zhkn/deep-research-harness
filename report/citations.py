"""Citation and reference helpers."""

import re
from typing import Any, Optional
from urllib.parse import parse_qs, urlparse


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


def _strip_section_title_numbering(value: str) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    text = re.sub(r"^#{1,6}\s+", "", text)
    text = re.sub(r'(?i)<a\s+id="section-[^"]+"\s*></a>', "", text).strip()
    text = re.sub(r"^\s*\d+[\.\-、:：\)\]\s]+", "", text).strip()
    return text


def _normalize_report_section_key(value: str) -> str:
    normalized = re.sub(
        r"\s+",
        "",
        _strip_section_title_numbering(str(value or "")).lower(),
    )
    return re.sub(r"[^\w\u4e00-\u9fff]+", "", normalized)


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
    """Attach missing citations to a grounded section without rewriting the body."""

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
    source: str,
    citation_map: dict[str, int],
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
    evidence_facts: list[dict[str, Any]] | None = None,
    evidence_clusters: list[dict[str, Any]] | None = None,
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
        normalized = _normalize_report_section_key(item)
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

    searchable = _normalize_report_section_key(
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


__all__ = [
    "build_reference_subset",
    "build_reference_topic_hints",
    "count_valid_reference_numbers",
    "extract_doi_identifier",
    "extract_patent_identifier",
    "extract_reference_numbers_from_text",
    "extract_source_aliases",
    "force_attach_citations_to_section_body",
    "infer_public_source_url",
    "is_probably_low_value_reference",
    "resolve_citation_number",
    "score_reference_relevance",
    "should_keep_reference_entry",
    "strip_unsupported_numeric_references",
]
