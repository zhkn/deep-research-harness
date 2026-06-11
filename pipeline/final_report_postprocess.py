"""Final-report post-processing helpers.

最终报告写作后的后处理 helper。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pipeline.final_report_grounding import (
    build_section_reference_supplements,
    ensure_sources_in_report,
)
from pipeline.final_report_text import split_sources_section
from pipeline.final_report_text import insert_section_supplements


def resolve_report_length_policy(
    active_report_contract: dict[str, Any],
    *,
    configured_min_chars: int,
    configured_expand_rounds: int,
) -> dict[str, int]:
    """Resolve minimum length and expansion rounds for a final report.

    根据报告契约和运行配置解析最小长度与扩写轮数。
    """

    compact_answer_contract = bool(active_report_contract.get("compact_answer"))
    target_min_chars = (
        max(0, int(active_report_contract.get("target_min_chars") or 1200))
        if compact_answer_contract
        else max(0, int(configured_min_chars or 0))
    )
    expand_rounds = (
        0
        if compact_answer_contract
        and active_report_contract.get("allow_length_expansion") is False
        else max(0, int(configured_expand_rounds or 0))
    )
    return {
        "target_min_chars": target_min_chars,
        "expand_rounds": expand_rounds,
    }


def apply_reference_supplements_to_report(
    final_report_content: str,
    *,
    used_deterministic_report: bool,
    reference_lines: list[str],
    section_cluster_packets: dict[str, list[dict[str, Any]]],
    supplement_builder: Callable[..., Any] | None = None,
    supplement_inserter: Callable[[str, Any], str] | None = None,
    source_ensurer: Callable[[str, list[str]], str] | None = None,
    max_sections: int = 5,
) -> str:
    """Add section reference supplements and restore the sources section.

    为非确定性报告补充章节引用，并恢复参考资料区。
    """

    if used_deterministic_report:
        return final_report_content

    active_supplement_builder = supplement_builder or build_section_reference_supplements
    active_supplement_inserter = supplement_inserter or insert_section_supplements
    active_source_ensurer = source_ensurer or ensure_sources_in_report
    body_before_reference_expansion, _ = split_sources_section(final_report_content)
    reference_supplements = active_supplement_builder(
        body_before_reference_expansion,
        reference_lines=reference_lines,
        section_cluster_packets=section_cluster_packets,
        max_sections=max_sections,
    )
    if not reference_supplements:
        return final_report_content

    expanded_body = active_supplement_inserter(
        body_before_reference_expansion,
        reference_supplements,
    )
    return active_source_ensurer(expanded_body, reference_lines)
