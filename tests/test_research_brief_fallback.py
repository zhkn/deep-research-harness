"""Tests for research-brief fallback normalization."""

from research_brief_utils import (
    build_heuristic_research_brief,
    extract_brief_anchor_terms,
    normalize_research_brief_text,
)


def test_normalize_research_brief_text_extracts_json_field() -> None:
    raw = """
{
  "research_brief": "请围绕主动健康管理产品架构开展研究，优先引用官方来源。"
}
""".strip()

    normalized = normalize_research_brief_text(raw, fallback_user_request="原始请求")

    assert normalized == "请围绕主动健康管理产品架构开展研究，优先引用官方来源。"


def test_normalize_research_brief_text_falls_back_to_heuristic_brief() -> None:
    normalized = normalize_research_brief_text(
        "请基于用户请求生成研究简报。",
        fallback_user_request="帮我研究主动健康管理的产品架构，关注渠道、AI能力和合规。",
    )

    assert "用户原始请求" in normalized
    assert "主动健康管理的产品架构" in normalized
    assert "优先官方与原始来源" in normalized


def test_normalize_research_brief_rejects_unsupported_scope_expansion() -> None:
    raw = """
{
  "research_brief": "我需要一份关于‘黄金价格通常受哪些宏观因素影响’的极简研究摘要。研究对象：伦敦现货黄金（XAU/USD）价格。目标问题：识别并量化近10年（2016-2026）对其月度均价最具解释力的5-7个宏观因子，并引用世界黄金协会、IMF、FRED、彭博公开报告。"
}
""".strip()

    normalized = normalize_research_brief_text(
        raw,
        fallback_user_request="用两句话总结黄金价格通常受哪些宏观因素影响，并引用一个公开来源。",
    )

    assert "用户原始请求" in normalized
    assert "用两句话总结黄金价格" in normalized
    assert "2016-2026" not in normalized
    assert "FRED" not in normalized
    assert "XAU/USD" not in normalized


def test_normalize_research_brief_keeps_explicit_user_scope() -> None:
    raw = """
{
  "research_brief": "研究对象：伦敦现货黄金（XAU/USD）价格。目标问题：识别并量化2016-2026年对其月度均价最具解释力的宏观因子，并引用FRED公开数据。"
}
""".strip()

    normalized = normalize_research_brief_text(
        raw,
        fallback_user_request="请量化分析2016-2026年伦敦现货黄金（XAU/USD）月度价格的宏观因子解释力，并引用FRED公开数据。",
    )

    assert "用户原始请求" not in normalized
    assert "2016-2026" in normalized
    assert "XAU/USD" in normalized
    assert "FRED" in normalized


def test_build_heuristic_research_brief_truncates_oversized_request() -> None:
    user_request = "A" * 4000

    brief = build_heuristic_research_brief(user_request)

    assert len(brief) < 3600
    assert "用户原始请求" in brief


def test_extract_brief_anchor_terms_returns_domain_terms() -> None:
    terms = extract_brief_anchor_terms(
        "研究对象：主动健康管理产品架构\n目标问题：围绕健康经纬CRM、多渠道触达矩阵、用户粘性与GMV转化开展研究。"
    )

    assert any("主动健康管理" in term for term in terms)
    assert any("健康经纬crm" in term.lower() for term in terms)
