"""Section helpers for final report generation.

最终报告生成的章节辅助函数。
"""

import re
from typing import Any

from report.citations import strip_unsupported_numeric_references
from report.contract import strip_section_title_numbering
from report.sections import build_grounded_fallback_section_body

def format_section_list(contract_sections: list[dict[str, Any]]) -> str:
    lines = []
    for section in contract_sections:
        lines.append(
            f"- {section.get('title', '')} | mode={section.get('write_mode', '')} | "
            f"target={section.get('target_chars', 0)} | purpose={section.get('purpose', '')}"
        )
    return "\n".join(lines)


def section_minimum_citations(section: dict[str, Any]) -> int:
    write_mode = str(section.get("write_mode") or "parallel").strip().lower()
    if write_mode == "summary":
        return 4
    if write_mode == "conclusion":
        return 4
    return 3


def build_section_fallback_body(
    section: dict[str, Any],
    local_evidence_pack: str,
    max_reference_number: int,
    note: str = "",
) -> str:
    """构建章节的确定性降级正文。

    Build a deterministic grounded section body for weak or failed writes.
    """
    body = build_grounded_fallback_section_body(
        section_title=str(section.get("title", "") or ""),
        section_purpose=str(section.get("purpose", "") or ""),
        local_evidence_pack=local_evidence_pack,
        max_reference_number=max_reference_number,
        evidence_gap_note=note,
    )
    body, _ = strip_unsupported_numeric_references(
        body,
        max_reference_number,
    )
    return body.strip()


def clean_heading_text(heading: str) -> str:
    text = re.sub(r"<a\s+id=\"section-[^\"]+\"\s*></a>", "", str(heading or ""))
    text = strip_section_title_numbering(text)
    return re.sub(r"\s+", " ", text)
