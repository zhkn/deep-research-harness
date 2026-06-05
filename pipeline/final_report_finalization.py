"""Final-report finalization helpers.

最终报告定稿清洗 helper。
"""

from __future__ import annotations

import re
from typing import Any

from pipeline.final_report_grounding import ensure_sources_in_report
from pipeline.final_report_sources import finalize_report_citations
from pipeline.final_report_text import (
    prune_unsupported_report_paragraphs,
    split_sources_section,
    strip_invalid_inline_reference_markers,
    strip_report_body_artifacts,
)
from report.citations import (
    count_valid_reference_numbers,
    strip_unsupported_numeric_references,
)
from report.sections import dedupe_report_paragraphs


def finalize_report_for_verification(
    *,
    final_report_content: str,
    reference_lines: list[str],
    allowed_report_context: str,
) -> dict[str, Any]:
    """Clean and finalize citations before report verification.

    在报告校验前清洗正文并完成引用定稿。
    """

    normalized_body, _ = split_sources_section(final_report_content)
    normalized_body = dedupe_report_paragraphs(
        strip_report_body_artifacts(normalized_body)
    )
    normalized_body, invalid_marker_count = strip_invalid_inline_reference_markers(
        normalized_body
    )
    normalized_body, invalid_numeric_ref_count = strip_unsupported_numeric_references(
        normalized_body,
        len(reference_lines),
    )
    removed_after_expansion = 0
    if len(reference_lines) >= 3:
        normalized_body, removed_after_expansion = prune_unsupported_report_paragraphs(
            normalized_body,
            allowed_report_context,
        )

    report_content = ensure_sources_in_report(
        normalized_body,
        reference_lines,
    )
    report_content = finalize_report_citations(
        report_content,
        reference_lines,
    )
    final_body, final_sources_section = split_sources_section(report_content)
    final_reference_count = len(
        count_valid_reference_numbers(final_body, len(reference_lines))
    )
    sources_section_line_count = len(
        [
            line
            for line in str(final_sources_section or "").splitlines()
            if re.match(r"^\[\d+\]\s+", line.strip())
        ]
    )
    return {
        "report_content": report_content,
        "final_reference_count": final_reference_count,
        "sources_section_line_count": sources_section_line_count,
        "removed_after_expansion": removed_after_expansion,
        "invalid_marker_count": invalid_marker_count,
        "invalid_numeric_ref_count": invalid_numeric_ref_count,
    }
