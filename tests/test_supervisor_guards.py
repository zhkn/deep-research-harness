"""Tests for supervisor-side topic and context guardrails."""

import pytest
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.graph import END

from core.tool_protocol import parse_tool_calls_from_content
from core.configuration import Configuration
from modules.supervisor_module import (
    build_supervisor_base_messages,
    build_supervisor_failure_handoff,
    build_supervisor_tool_message,
    ensure_supervisor_base_messages,
    normalize_conduct_research_args,
    sanitize_supervisor_handoff_text,
    supervisor,
    topic_matches_research_brief,
)


def test_build_supervisor_base_messages_keeps_brief_and_no_reask_guard() -> None:
    config = Configuration()
    brief = "请研究固态电池 2026-2035 商业化时间表、竞争格局与供应链风险。"

    messages = build_supervisor_base_messages(config, brief)

    assert len(messages) == 3
    assert "禁止再次向用户索要研究主题" in messages[1].content
    assert "不要把过程性报错" in messages[1].content
    assert messages[2].content == brief


def test_ensure_supervisor_base_messages_reinjects_brief_before_tool_history() -> None:
    config = Configuration()
    brief = "请研究固态电池 2026-2035 商业化时间表、竞争格局与供应链风险。"
    tool_trace = ToolMessage(
        content="Researcher 1 summary",
        name="ConductResearch",
        tool_call_id="call-1",
    )

    messages = ensure_supervisor_base_messages(
        config,
        brief,
        [HumanMessage(content=brief), tool_trace],
    )

    assert messages[2].content == brief
    assert messages[-1].content == "Researcher 1 summary"
    assert sum(1 for msg in messages if getattr(msg, "content", "") == brief) == 1


def test_topic_matches_research_brief_accepts_outline_subtopics() -> None:
    brief = (
        "我需要一份固态电池商业化报告，覆盖技术成熟度、竞争格局、"
        "地缘政治与原材料风险、踩坑清单。"
    )

    assert topic_matches_research_brief(brief, "技术成熟度与上车时间表")
    assert topic_matches_research_brief(brief, "地缘政治与原材料风险")


def test_normalize_conduct_research_args_repairs_topic_alias_and_wraps_brief() -> None:
    brief = "请研究固态电池商业化路线图、领先企业和主要风险。"

    normalized, error = normalize_conduct_research_args(
        {
            "topic": "领先企业与竞争格局",
            "requirements": "必须附官方公告或 DOI",
        },
        research_brief=brief,
        default_researcher_id="7",
    )

    assert error is None
    assert normalized is not None
    assert normalized["researcher_id"] == "7"
    assert "总研究任务背景" in normalized["research_topic"]
    assert "领先企业与竞争格局" in normalized["research_topic"]
    assert "必须附官方公告或 DOI" in normalized["research_topic"]


def test_normalize_conduct_research_args_rejects_out_of_brief_topic() -> None:
    brief = "请研究固态电池商业化路线图、领先企业和主要风险。"

    normalized, error = normalize_conduct_research_args(
        {
            "topic": "把一级来源与数据可追溯性六条铁律固化为可执行标准",
        },
        research_brief=brief,
        default_researcher_id="2",
    )

    assert normalized is None
    assert error is not None
    assert "明显失配" in error


def test_normalize_conduct_research_args_rejects_unsupported_scope_expansion() -> None:
    brief = (
        "研究对象：用两句话总结黄金价格通常受哪些宏观因素影响，并引用一个公开来源。\n"
        "用户原始请求：用两句话总结黄金价格通常受哪些宏观因素影响，并引用一个公开来源。"
    )

    normalized, error = normalize_conduct_research_args(
        {
            "research_topic": "伦敦现货黄金（XAU/USD）2016-2026宏观因子解释力：美元实际利率、DXY、5Y5Y通胀预期、GPR、央行购金、ETF持仓",
            "sub_question": "近10年月度数据回归模型量化前5-7因子系数，并获取世界黄金协会或FRED可直链原文引用句",
        },
        research_brief=brief,
        default_researcher_id="2",
    )

    assert normalized is None
    assert error is not None
    assert "新增了用户未要求的研究范围" in error


def test_normalize_conduct_research_args_accepts_equivalent_short_answer_subtask() -> None:
    brief = (
        "研究对象：用两句话总结黄金价格通常受哪些宏观因素影响，并引用一个公开来源。\n"
        "用户原始请求：用两句话总结黄金价格通常受哪些宏观因素影响，并引用一个公开来源。"
    )

    normalized, error = normalize_conduct_research_args(
        {
            "research_topic": "黄金价格的宏观影响因素",
            "sub_question": "基于 IMF、世界黄金协会或其他公开来源，用两句话总结黄金价格通常受哪些宏观因素影响，并引用一个公开来源",
            "brief_anchor_excerpt": "用两句话总结黄金价格通常受哪些宏观因素影响，并引用一个公开来源",
            "must_include_terms": ["黄金价格", "宏观因素", "公开来源", "两句话"],
        },
        research_brief=brief,
        default_researcher_id="1",
    )

    assert error is None
    assert normalized is not None
    assert "黄金价格的宏观影响因素" in normalized["research_topic"]


def test_normalize_conduct_research_args_accepts_active_health_subtopics() -> None:
    brief = (
        "请围绕主动健康管理产品架构开展研究，完整保留业务场景、目标对象、"
        "关键指标、渠道、AI能力、合规约束、实施路线与来源优先级要求。"
        "用户原始请求涉及健康经纬CRM平台、多渠道触达矩阵、用户粘性与GMV转化。"
    )

    normalized, error = normalize_conduct_research_args(
        {
            "research_topic": "健康行业主动健康管理的核心运营指标与行业基准（2026），覆盖留存、复购、LTV、预约转化率与GMV。",
        },
        research_brief=brief,
        default_researcher_id="1",
    )

    assert error is None
    assert normalized is not None
    assert "总研究任务背景" in normalized["research_topic"]
    assert "核心运营指标与行业基准" in normalized["research_topic"]


def test_parse_tool_calls_from_content_supports_function_style_calls() -> None:
    content = """
ConductResearch(
  research_topic="Toyota 2024-2026 固态电池量产时间表与验证节点",
  researcher_id="Q1"
)

ResearchComplete()
""".strip()

    tool_calls = parse_tool_calls_from_content(content)

    assert tool_calls[0]["name"] == "ConductResearch"
    assert tool_calls[0]["args"]["researcher_id"] == "Q1"
    assert "Toyota" in tool_calls[0]["args"]["research_topic"]
    assert tool_calls[1]["name"] == "ResearchComplete"
    assert tool_calls[1]["args"] == {}


def test_sanitize_supervisor_handoff_text_strips_process_noise() -> None:
    text = """
Maximum retries exceeded
Connection error.
未检索到官方文档，但拿到了一条供应商说明。
https://example.com/doc
""".strip()

    sanitized = sanitize_supervisor_handoff_text(text)

    assert "Maximum retries exceeded" not in sanitized
    assert "Connection error" not in sanitized
    assert "未检索到官方文档" in sanitized
    assert "https://example.com/doc" in sanitized


def test_build_supervisor_tool_message_focuses_on_findings_not_failures() -> None:
    message = build_supervisor_tool_message(
        {
            "compressed_research": (
                "Maximum retries exceeded\n"
                "未获取到官方 PDF，但找到公开新闻稿 https://example.com/release"
            ),
            "raw_notes": [],
            "evidence_facts": [],
        },
        {
            "researcher_id": "2",
            "role": "qualitative",
            "topic": "Agent harness 如何开始搭建",
        },
        "gpt-4o",
    )

    assert "Researcher 2 [QUALITATIVE]" in message
    assert "当前价值" in message
    assert "Maximum retries exceeded" not in message
    assert "https://example.com/release" in message


def test_build_supervisor_failure_handoff_stays_neutral() -> None:
    handoff = build_supervisor_failure_handoff(
        "Agent harness 如何开始搭建",
        "general",
        "timeout",
    )

    assert "整体研究失败" not in handoff
    assert "boundary signal" in handoff
    assert "Agent harness 如何开始搭建" in handoff


@pytest.mark.asyncio
async def test_supervisor_gracefully_ends_on_non_timeout_model_error(monkeypatch) -> None:
    async def _boom(*args, **kwargs):
        raise RuntimeError("404 page not found")

    monkeypatch.setattr(
        "modules.supervisor_module.invoke_with_timeout_and_retries",
        _boom,
    )

    config = {"configurable": {"research_model": "openai:demo-model"}}
    state = {
        "research_iterations": 0,
        "research_brief": "请研究 agent harness 是什么，以及如何开始搭建。",
        "supervisor_messages": [],
    }

    result = await supervisor(state, config)

    assert result.goto == END
    assert "404 page not found" in result.update["notes"]
