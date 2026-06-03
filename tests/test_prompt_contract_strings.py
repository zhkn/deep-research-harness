"""Tests for prompt templates staying aligned with current state contracts."""

from prompts.templates import (
    final_report_contract_prompt,
    final_report_generation_prompt,
    lead_researcher_prompt,
    structured_findings_compact_prompt,
    transform_messages_into_research_topic_prompt,
)


def test_structured_findings_prompt_requires_scope_fields() -> None:
    assert "reportable_scope" in structured_findings_compact_prompt
    assert "non_reportable_scope" in structured_findings_compact_prompt
    assert "open_questions" in structured_findings_compact_prompt


def test_final_report_prompt_mentions_delivery_mode_and_scope_boundaries() -> None:
    assert "{delivery_mode}" in final_report_generation_prompt
    assert "{reportable_scope}" in final_report_generation_prompt
    assert "{non_reportable_scope}" in final_report_generation_prompt
    assert "{open_questions}" in final_report_generation_prompt
    assert "bounded_report" in final_report_generation_prompt


def test_supervisor_prompt_mentions_extended_conduct_research_contract() -> None:
    assert "sub_question" in lead_researcher_prompt
    assert "must_include_terms" in lead_researcher_prompt
    assert "brief_anchor_excerpt" in lead_researcher_prompt
    assert "`role`" not in lead_researcher_prompt


def test_research_brief_prompt_forbids_unrequested_scope_expansion() -> None:
    assert "不得新增用户未要求的时间窗口" in transform_messages_into_research_topic_prompt
    assert "不得新增用户未要求的分析方法" in transform_messages_into_research_topic_prompt
    assert "不得指定用户未要求的具体来源" in transform_messages_into_research_topic_prompt


def test_report_contract_prompt_avoids_commercialization_default_sections() -> None:
    assert "商业化判断" not in final_report_contract_prompt
    assert "商业化时间" not in final_report_contract_prompt
    assert "仅当用户明确要求商业化" in final_report_contract_prompt
