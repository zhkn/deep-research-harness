"""Prompt construction helpers for final report generation.

最终报告生成的 prompt 上下文辅助函数。
"""

from core.token_utils import (
    count_tokens,
    truncate_content_by_tokens,
    truncate_content_by_tokens_preserving_urls,
    truncate_content_preserving_head_tail,
)
from pipeline.final_report_text import extract_second_level_sections, split_sources_section
from prompts.templates import final_report_generation_prompt


def build_final_report_prompt(
    *,
    research_brief: str,
    prompt_fields: dict[str, dict[str, str]],
    structured_findings_guardrails: str,
    delivery_mode: str,
    reportable_scope_text: str,
    non_reportable_scope_text: str,
    open_questions_text: str,
    findings_text: str,
    date: str,
    empty_reference_guidance: str,
    report_blueprint: str,
    final_report_min_chars: int,
) -> str:
    """Build the monolithic final-report generation prompt.

    构建整稿最终报告生成 prompt。
    """

    return final_report_generation_prompt.format(
        research_brief=research_brief,
        messages=prompt_fields["messages"]["text"],
        structured_findings=prompt_fields["structured_findings"]["text"],
        structured_findings_guardrails=structured_findings_guardrails,
        delivery_mode=delivery_mode,
        reportable_scope=reportable_scope_text or "暂无单独结构化范围说明",
        non_reportable_scope=non_reportable_scope_text or "暂无单独结构化边界说明",
        open_questions=open_questions_text or "暂无单独结构化开放问题",
        evidence_summary=prompt_fields["evidence_summary"]["text"],
        evidence_digest=prompt_fields["evidence_digest"]["text"],
        coverage_matrix=prompt_fields["coverage_matrix"]["text"],
        conflict_notes=prompt_fields["conflict_notes"]["text"],
        findings=findings_text,
        date=date,
        section_evidence_packs=prompt_fields["section_evidence_packs"]["text"],
        reference_list=prompt_fields["reference_list"]["text"] or empty_reference_guidance,
        report_blueprint=report_blueprint,
        final_report_min_chars=final_report_min_chars,
    )


def build_section_expansion_context(body_text: str, model_name: str) -> str:
    """Build compact local contexts so expansion reads like real prose."""
    sections = extract_second_level_sections(body_text)
    if not sections:
        return ""
    blocks: list[str] = []
    for section in sections:
        anchor = section.get("anchor", "")
        heading = section.get("heading", "")
        content = section.get("content", "")
        truncated_content = truncate_content_preserving_head_tail(
            content,
            1000,
            model_name,
        )
        blocks.append(
            f'<SECTION id="{anchor}">\n'
            f"<Heading>\n{heading}\n</Heading>\n"
            f"<Current Section>\n{truncated_content}\n</Current Section>\n"
            f"</SECTION>"
        )
    return "\n\n".join(blocks)


def truncate_prompt_field(
    text: str,
    token_limit: int,
    strategy: str,
    model_name: str,
) -> str:
    if token_limit <= 0:
        return ""
    if strategy == "preserve_urls":
        return truncate_content_by_tokens_preserving_urls(
            text, token_limit, model_name
        )
    if strategy == "head_tail":
        return truncate_content_preserving_head_tail(
            text, token_limit, model_name
        )
    return truncate_content_by_tokens(
        text, token_limit, model_name
    )


def truncate_findings_preserving_sources(
    text: str, token_limit: int, model_name: str
) -> str:
    if token_limit <= 0:
        return ""
    main_content, sources_section = split_sources_section(text)
    if not sources_section:
        return truncate_content_by_tokens_preserving_urls(
            text, token_limit, model_name
        )
    sources_tokens = count_tokens(sources_section, model_name)
    if sources_tokens >= token_limit:
        return truncate_content_by_tokens(sources_section, token_limit, model_name)
    main_limit = max(0, token_limit - sources_tokens)
    truncated_main = (
        truncate_content_by_tokens(main_content, main_limit, model_name)
        if main_limit > 0
        else ""
    )
    if truncated_main.strip():
        return truncated_main.rstrip() + "\n\n" + sources_section.lstrip()
    return sources_section.lstrip()
