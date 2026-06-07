"""Deterministic fallback helpers for final report generation.

最终报告生成的确定性回退 helper。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pipeline.final_report_grounding import ensure_sources_in_report
from pipeline.final_report_section_packets import resolve_section_cluster_packets
from pipeline.final_report_sections import build_section_fallback_body
from pipeline.final_report_sources import (
    extract_reference_numbers,
    finalize_report_citations,
)
from pipeline.final_report_text import contains_chinese
from report.rendering import format_user_facing_report, render_report_markdown
from report.verification import report_text_looks_like_failure


def prepare_fallback_report_output(
    *,
    fallback_report: str,
    reference_lines: list[str],
) -> str | None:
    """Finalize a deterministic fallback report, or reject failure placeholders.

    定稿确定性回退报告；若是失败占位文本则返回 None。
    """

    if report_text_looks_like_failure(fallback_report):
        return None
    return format_user_facing_report(
        finalize_report_citations(
            ensure_sources_in_report(fallback_report, reference_lines),
            reference_lines,
        )
    )


def build_heuristic_terminal_section(
    section: dict[str, Any],
    rendered_middle_sections: list[dict[str, str]],
    *,
    section_cluster_packets: dict[str, list[dict[str, Any]]],
    all_section_cluster_packets: list[dict[str, Any]],
    report_title: str,
) -> str:
    """Build a deterministic fallback for summary/conclusion sections.

    为摘要或结论章节生成确定性回退正文。
    """
    section_title = str(section.get("title", "") or "").strip() or "本节"
    section_packets = resolve_section_cluster_packets(
        section,
        section_cluster_packets,
        all_section_cluster_packets,
    )
    selected_numbers: list[int] = []
    for packet in section_packets[:4]:
        for number in (packet.get("citations") or [])[:2]:
            if number and int(number) not in selected_numbers:
                selected_numbers.append(int(number))
    if not selected_numbers:
        for body in [item.get("body", "") for item in rendered_middle_sections]:
            for number in sorted(extract_reference_numbers(str(body))):
                if number not in selected_numbers:
                    selected_numbers.append(number)
                if len(selected_numbers) >= 4:
                    break
            if len(selected_numbers) >= 4:
                break
    citation_tail = "".join(f"[{number}]" for number in selected_numbers[:4])
    section_topics = "、".join(
        str(item.get("title", "") or "").strip()
        for item in rendered_middle_sections[:3]
        if str(item.get("title", "") or "").strip()
    )
    if contains_chinese(report_title):
        if "摘要" in section_title:
            return (
                f"综合已完成章节，当前公开证据主要集中在{section_topics or '技术进展、商业化节奏与风险约束'}，"
                f"可支撑的判断是量产时间、成本落点与地缘供给风险之间存在明显联动，"
                f"任何结论都必须附带良率、认证和原材料条件{citation_tail}。\n\n"
                f"同时，仍有若干关键指标缺少统一公开口径，因此本节只收束已经被章节证据直接覆盖的判断，"
                f"对缺口部分维持条件式表述，避免把未验证的项目节点写成确定结论。"
            )
        return (
            f"基于前述章节，后续决策应优先围绕{section_topics or '量产时点、成本约束与地缘风险'}展开，"
            f"把可验证证据充足的路线作为主情景，把公开数据缺口较大的路线视作备选或观察项{citation_tail}。\n\n"
            f"若后续公开披露无法补齐关键良率、低温性能和认证进度，最终判断应继续保持审慎，"
            f"并把供应链锁价、认证节奏和替代方案作为并行对冲措施。"
        )
    if "summary" in section_title.lower():
        return (
            f"The completed sections indicate that commercialization timing, cost feasibility, "
            f"and supply-chain risk must be assessed together rather than in isolation {citation_tail}.\n\n"
            f"Public evidence is still uneven, so the summary should keep conclusions conditional "
            f"where core verification data remains unavailable."
        )
    return (
        f"Taken together, the completed sections suggest that decisions should prioritize the pathways "
        f"with the strongest disclosed evidence on timing, cost, and supply risk {citation_tail}.\n\n"
        f"Where public verification is still missing, the conclusion should remain conditional and paired "
        f"with fallback options."
    )


def build_deterministic_report_from_contract(
    contract: dict[str, Any],
    *,
    local_evidence_pack_builder: Callable[[dict[str, Any], bool], str],
    hard_evidence_gap: bool,
    reference_lines: list[str],
    section_cluster_packets: dict[str, list[dict[str, Any]]],
    all_section_cluster_packets: list[dict[str, Any]],
    note: str = "",
) -> str:
    """Build a deterministic report from the contract and local evidence packs.

    使用章节契约和证据包生成确定性报告。
    """
    contract_sections = contract.get("sections") or []
    report_title = str(contract.get("title") or "").strip() or "深度研究报告"
    rendered_sections: list[dict[str, str]] = []
    for section in contract_sections:
        local_evidence_pack = local_evidence_pack_builder(section, False)
        section_note = note if hard_evidence_gap else ""
        body = build_section_fallback_body(
            section,
            local_evidence_pack,
            len(reference_lines),
            note=section_note,
        )
        if not body:
            body = build_heuristic_terminal_section(
                section,
                rendered_sections,
                section_cluster_packets=section_cluster_packets,
                all_section_cluster_packets=all_section_cluster_packets,
                report_title=report_title,
            )
        rendered_sections.append(
            {
                "title": str(section.get("title") or "").strip(),
                "body": body,
            }
        )
    report_text = render_report_markdown(report_title, rendered_sections)
    if reference_lines:
        return ensure_sources_in_report(report_text, reference_lines)
    empty_source_marker = "### 参考资料" if contains_chinese(report_title) else "### References"
    empty_source_note = (
        "暂无可核验公开来源，正文仅保留信息边界、已披露线索与待验证事项。"
        if contains_chinese(report_title)
        else "No verifiable public references were available; the report keeps only evidence boundaries, disclosed traces, and follow-up items."
    )
    return report_text.rstrip() + "\n\n" + empty_source_marker + "\n" + empty_source_note + "\n"


def build_deterministic_report(
    contract: dict[str, Any],
    *,
    local_evidence_pack_builder: Callable[[dict[str, Any], bool], str],
    hard_evidence_gap: bool,
    reference_lines: list[str],
    section_cluster_packets: dict[str, list[dict[str, Any]]],
    all_section_cluster_packets: list[dict[str, Any]],
    note: str = "",
) -> str:
    """Build a deterministic final report with bound fallback context.

    使用绑定的回退上下文生成确定性最终报告。
    """

    return build_deterministic_report_from_contract(
        contract,
        local_evidence_pack_builder=local_evidence_pack_builder,
        hard_evidence_gap=hard_evidence_gap,
        reference_lines=reference_lines,
        section_cluster_packets=section_cluster_packets,
        all_section_cluster_packets=all_section_cluster_packets,
        note=note,
    )
