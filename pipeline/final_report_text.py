"""Text helpers for final report generation.

最终报告生成的文本清洗与章节合并辅助函数。
"""

import re

def split_sources_section(text: str) -> tuple[str, str]:
    markers = [
        "### References",
        "### Reference",
        "### 参考资料",
        "### 参考文献",
        "### Sources",
        "### Source",
        "### 来源",
        "### 來源",
        "## References",
        "## Reference",
        "## References / 参考资料",
        "## References/参考资料",
        "## 参考资料",
        "## 参考文献",
        "## Sources",
        "## Source",
        "## 来源",
        "## 來源",
    ]
    last_index = -1
    for marker in markers:
        marker_index = text.rfind(marker)
        if marker_index > last_index:
            last_index = marker_index
    if last_index == -1:
        return text, ""
    return text[:last_index].rstrip(), text[last_index:].lstrip()


def contains_chinese(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", text))


def find_section_anchors(body_text: str) -> list[str]:
    """Find all second-level section anchors in the report body.

    We only expand sections that look like:
    ## ... <a id="section-N"></a>
    """
    anchors: list[str] = []
    if not body_text:
        return anchors
    pattern = re.compile(
        r'(?m)^##\s+.*?<a\s+id="(section-[^"]+)"\s*></a>\s*$'
    )
    for match in pattern.finditer(body_text):
        anchor = str(match.group(1) or "").strip()
        if anchor and anchor not in anchors:
            anchors.append(anchor)
    return anchors


def extract_second_level_sections(body_text: str) -> list[dict[str, str]]:
    """Extract second-level sections with their anchors and local text."""
    if not body_text:
        return []
    pattern = re.compile(
        r'(?m)^##\s+.*?<a\s+id="(section-[^"]+)"\s*></a>\s*$'
    )
    matches = list(pattern.finditer(body_text))
    sections: list[dict[str, str]] = []
    for idx, match in enumerate(matches):
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body_text)
        heading = str(match.group(0) or "").strip()
        anchor = str(match.group(1) or "").strip()
        section_text = body_text[start:end].strip()
        if anchor and section_text:
            sections.append(
                {
                    "anchor": anchor,
                    "heading": heading,
                    "content": section_text,
                }
            )
    return sections


def clean_section_supplement(text: str) -> str:
    """Normalize expansion content into plain body paragraphs."""
    if not text:
        return ""

    cleaned = str(text).replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(
        r'(?m)<a\s+id="section-[^"]+"\s*></a>\s*',
        "",
        cleaned,
    )
    cleaned = re.sub(r"(?im)^\s*#{1,6}\s*补充分析\s*$", "", cleaned)
    cleaned = re.sub(r"(?im)^\s*补充分析[:：]?\s*$", "", cleaned)
    cleaned = re.sub(r"(?m)^\s*#{1,6}\s*$", "", cleaned)
    cleaned = re.sub(r"(?m)^##\s+.*$", "", cleaned)
    cleaned = re.sub(r"^\s*从补充证据看，?", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(
        r"这些事实进一步提高了本节与原始证据簇之间的对应关系。?",
        "",
        cleaned,
    )
    cleaned = re.sub(
        r"结合本节直接证据，?",
        "",
        cleaned,
    )
    cleaned = re.sub(r"^\s*同时，?", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^\s*at the same time,?\s*", "", cleaned, flags=re.IGNORECASE)

    paragraphs: list[str] = []
    for block in re.split(r"\n\s*\n", cleaned):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        merged = " ".join(lines).strip()
        if not merged:
            continue
        merged = re.sub(r"^\s*(?:[-*]|\d+\.)\s+", "", merged)
        merged = re.sub(r"\s{2,}", " ", merged).strip()
        if merged:
            paragraphs.append(merged)

    return "\n\n".join(paragraphs).strip()


def strip_invalid_inline_reference_markers(body_text: str) -> tuple[str, int]:
    """Remove unsupported pseudo-citation markers such as [F4] or [QS 10-K 2025].

    只保留数字引用和正常 Markdown 链接，清除结构化事实 ID/自造来源标签。
    """
    if not body_text:
        return body_text, 0

    removed = 0

    def replace_marker(match: re.Match) -> str:
        nonlocal removed
        marker = str(match.group(1) or "").strip()
        if not marker:
            return match.group(0)
        if re.fullmatch(r"\d+", marker):
            return match.group(0)
        removed += 1
        return ""

    cleaned = re.sub(
        r"\[([A-Za-z][A-Za-z0-9\s\-_./~:]{0,80})\](?!\()",
        replace_marker,
        body_text,
    )
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip(), removed


risky_literal_patterns = [
    re.compile(r"\b20\d{2}\s*[–-]\s*20\d{2}\b"),
    re.compile(r"\b20\d{2}\b"),
    re.compile(r"\b(?:US|CN|EP|WO|JP|KR)\s*\d{6,}\b", re.IGNORECASE),
    re.compile(
        r"\d+(?:\.\d+)?\s*(?:%|％|GWh|MWh|kWh|Wh/kg|Wh/L|Ah|mAh|ppm|kg|t|吨|亿美元|亿元|万美元|万台|台|倍|个月|月|年|天|小时|工作日|℃|°C)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\$\s?\d+(?:\.\d+)?(?:\s?(?:million|billion|m|bn))?",
        re.IGNORECASE,
    ),
    re.compile(r"\b\d+(?:\.\d+)?\s*[–-]\s*\d+(?:\.\d+)?\b"),
]


def normalize_risky_literal(value: str) -> str:
    text = str(value or "").strip().lower()
    text = text.replace("–", "-").replace("—", "-").replace("％", "%")
    return re.sub(r"\s+", "", text)


def extract_risky_literals(text: str) -> set[str]:
    if not text:
        return set()
    cleaned = re.sub(r"\[(\d+)\](?:\(#ref-\d+\))?", "", str(text))
    literals: set[str] = set()
    for pattern in risky_literal_patterns:
        for match in pattern.finditer(cleaned):
            normalized = normalize_risky_literal(match.group(0))
            if normalized:
                literals.add(normalized)
    return literals


def prune_unsupported_report_paragraphs(
    body_text: str,
    *allowed_contexts: str,
) -> tuple[str, int]:
    """Drop paragraphs whose numeric/detail literals are mostly unsupported.

    删除那些包含大量未在证据上下文中出现过的数值/案号/年份的段落，
    用于抑制扩写和整稿写作阶段的“凭空补细节”。
    """
    if not body_text:
        return body_text, 0

    allowed_literals: set[str] = set()
    for context in allowed_contexts:
        allowed_literals.update(extract_risky_literals(context))
    if not allowed_literals:
        return body_text, 0

    kept_blocks: list[str] = []
    removed = 0
    for block in re.split(r"\n\s*\n", str(body_text).strip()):
        cleaned = block.strip()
        if not cleaned:
            continue
        if (
            re.match(r"^#{1,6}\s", cleaned)
            or cleaned.startswith("* [")
            or cleaned.startswith("## 目录")
            or cleaned.startswith("|")
        ):
            kept_blocks.append(cleaned)
            continue

        risky_literals = extract_risky_literals(cleaned)
        if not risky_literals:
            kept_blocks.append(cleaned)
            continue

        unsupported = [
            literal for literal in risky_literals if literal not in allowed_literals
        ]
        should_remove = False
        if risky_literals and unsupported:
            if len(risky_literals) == 1:
                should_remove = True
            elif len(unsupported) * 2 > len(risky_literals):
                should_remove = True

        if should_remove:
            removed += 1
            continue
        kept_blocks.append(cleaned)

    return "\n\n".join(kept_blocks).strip(), removed


def compose_fact_sentence(
    claim: str,
    citation_numbers: list[int],
    chinese: bool,
) -> str:
    """Render a fact as a plain report sentence without supplement tone."""
    text = str(claim or "").strip()
    if not text:
        return ""
    citation_tail = "".join(
        f"[{number}]"
        for number in citation_numbers[:3]
        if number
    )
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s*\[\d+\](?:\(#ref-\d+\))?", "", text).strip()
    text = text.rstrip("。.;； ")
    if citation_tail:
        text = f"{text}{citation_tail}"
    if chinese:
        return text + "。"
    return text + "."


def strip_report_body_artifacts(body_text: str) -> str:
    """Remove stray formatting artifacts from the assembled body."""
    if not body_text:
        return body_text
    cleaned = re.sub(r"(?m)^\s*#{1,6}[\s\-\.:：]*$", "", body_text)
    cleaned = re.sub(r"(?m)^\s*---+\s*$", "", cleaned)
    cleaned = re.sub(r"从补充证据看，?", "", cleaned)
    cleaned = re.sub(
        r"这些事实进一步提高了本节与原始证据簇之间的对应关系。?",
        "",
        cleaned,
    )
    cleaned = re.sub(r"(?m)^\s*同时，?", "", cleaned)
    cleaned = re.sub(r"(?im)^\s*at the same time,?\s*", "", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip() + "\n"


def insert_before_summary_block(section_text: str, supplement: str) -> str:
    """Insert supplement before a trailing summary block when possible."""
    if not section_text or not supplement:
        return section_text

    summary_match = re.search(
        r"(?ms)\n(小结|结论|本节小结|Summary|Takeaways)\s*\n",
        section_text,
    )
    if not summary_match:
        return section_text.rstrip() + "\n\n" + supplement.strip() + "\n"

    insert_at = summary_match.start()
    head = section_text[:insert_at].rstrip()
    tail = section_text[insert_at:].lstrip()
    if not head:
        return section_text.rstrip() + "\n\n" + supplement.strip() + "\n"
    return head + "\n\n" + supplement.strip() + "\n\n" + tail


def insert_section_supplements(body_text: str, supplements: dict[str, str]) -> str:
    """Merge expansion paragraphs back into each matching section body."""
    if not body_text or not supplements:
        return body_text

    pattern = re.compile(
        r'(?m)^##\s+.*?<a\s+id="(section-[^"]+)"\s*></a>\s*$'
    )
    matches = list(pattern.finditer(body_text))
    if not matches:
        # As a safe fallback, append all supplements at the end.
        appended = "\n\n".join(
            block.strip() for block in supplements.values() if str(block or "").strip()
        ).strip()
        if not appended:
            return body_text
        return strip_report_body_artifacts(
            body_text.rstrip() + "\n\n" + appended + "\n"
        )

    prefix = body_text[: matches[0].start()]
    parts: list[str] = []
    if prefix.strip():
        parts.append(prefix.rstrip())
    for idx, match in enumerate(matches):
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body_text)
        section_text = body_text[start:end].rstrip()
        anchor = str(match.group(1) or "").strip()
        supplement = str(supplements.get(anchor, "") or "").strip()
        if supplement:
            section_text = insert_before_summary_block(section_text, supplement)
        parts.append(section_text.rstrip())
    merged = "\n\n".join([p for p in parts if str(p or "").strip()]).rstrip() + "\n"
    return strip_report_body_artifacts(merged)
