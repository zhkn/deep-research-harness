"""Researcher review heuristics and quality score helpers."""

import logging
import re
from datetime import datetime
from typing import Any, List, Literal

from langchain_core.messages import SystemMessage, ToolMessage
from langgraph.types import Command
from pydantic import BaseModel, Field

logger = logging.getLogger("DeepResearch")


def extract_urls_from_text(text: str) -> list[str]:
    """从文本中提取唯一URL并保持顺序。

    Extract unique URLs from text while preserving order.
    """
    if not text:
        return []
    raw_urls = re.findall(r"https?://[^\s\)\]\}]+", text)
    seen = set()
    urls = []
    for url in raw_urls:
        cleaned = url.rstrip(".,;:\"'<>")
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            urls.append(cleaned)
    return urls


def sanitize_review_content(content: str) -> str:
    """Remove degraded textual tool-call markers before review prompts."""
    sanitized = re.sub(r"functions\.\w+", "[TOOL_CALL]", content)
    return sanitized


class ResearchReviewDecision(BaseModel):
    """Decision model for research quality review."""

    passes_quality_check: bool = Field(
        description="Whether research passes quality standards."
    )
    has_hallucination: bool = Field(
        description="Whether content contains hallucinated information."
    )
    is_sufficient: bool = Field(
        description="Whether content is sufficient to answer research question."
    )
    confidence_score: float = Field(
        description="Confidence score (0.0 to 1.0) in quality assessment.",
        ge=0.0,
        le=1.0,
    )
    feedback: str = Field(
        description="Detailed feedback explaining decision and any issues found."
    )
    specific_issues: List[str] = Field(
        description="List of specific issues identified (e.g., 'hallucination detected in paragraph 3')"
    )


def extract_independent_sources_from_messages(messages: list[Any]) -> set[str]:
    """从研究消息中提取独立来源（URL + 内部来源标签）。

    Extract independent sources from researcher messages.
    """
    sources: set[str] = set()
    for msg in messages:
        content = str(getattr(msg, "content", msg))
        for url in extract_urls_from_text(content):
            sources.add(url)
        for label in ["[Internal Data]"]:
            if label in content:
                sources.add(label)
    return sources


def estimate_dimension_coverage(text: str) -> int:
    """估算分析维度覆盖数量（启发式）。

    Heuristically estimate how many key analysis dimensions are covered.
    """
    if not text:
        return 0
    lower_text = text.lower()
    dimension_keywords = {
        "现状": ["现状", "current state", "status", "baseline"],
        "驱动": ["驱动", "机制", "原因", "driver", "cause", "mechanism"],
        "对比": ["对比", "比较", "竞品", "benchmark", "comparison"],
        "风险": ["风险", "不确定", "争议", "risk", "uncertainty"],
        "建议": ["建议", "行动", "优先级", "recommendation", "action"],
    }
    covered = 0
    for keywords in dimension_keywords.values():
        if any(keyword in text or keyword in lower_text for keyword in keywords):
            covered += 1
    return covered


def estimate_research_value_score(
    compressed_content: str,
    evidence_facts: list[dict],
    independent_sources: set[str],
) -> dict:
    """估算研究价值评分（相关性/时效性/信息密度的启发式代理）。

    Estimate a research value score with heuristic proxies for
    relevance, recency, and information density.
    """
    text = compressed_content or ""
    lower_text = text.lower()

    fact_count = len(evidence_facts)
    source_count = len(independent_sources)
    dimension_count = estimate_dimension_coverage(text)

    year_hits = re.findall(r"\b(20\d{2})\b", text)
    recency_years = [int(year) for year in year_hits if 2000 <= int(year) <= 2100]
    recency_score = 0.4
    if recency_years:
        latest_year = max(recency_years)
        now_year = datetime.now().year
        if latest_year >= now_year - 1:
            recency_score = 1.0
        elif latest_year >= now_year - 3:
            recency_score = 0.8
        elif latest_year >= now_year - 5:
            recency_score = 0.6

    numeric_hits = re.findall(r"\d+(?:\.\d+)?%?|\$\d+(?:\.\d+)?", text)
    info_density_score = min(1.0, (len(numeric_hits) / 25.0) + (fact_count / 40.0))

    authority_keywords = [
        "官方",
        "年报",
        "财报",
        "white paper",
        "peer-reviewed",
        "regulator",
        "政府",
        "协会",
        "标准",
    ]
    authority_hits = sum(1 for kw in authority_keywords if kw in text or kw in lower_text)
    authority_score = min(1.0, (authority_hits / 6.0) + (source_count / 10.0))

    relevance_score = min(1.0, (dimension_count / 5.0) + (fact_count / 30.0))

    composite = (
        0.6 * relevance_score
        + 0.2 * authority_score
        + 0.1 * recency_score
        + 0.1 * info_density_score
    )

    return {
        "relevance": round(relevance_score, 3),
        "authority": round(authority_score, 3),
        "recency": round(recency_score, 3),
        "info_density": round(info_density_score, 3),
        "composite": round(composite, 3),
        "fact_count": fact_count,
        "source_count": source_count,
        "dimension_count": dimension_count,
    }


def build_professional_quality_block(
    compressed_content: str,
    evidence_facts: list[dict],
    urls: list[str],
) -> str:
    """构建研究质量增强块，提升报告专业性与可追溯性。

    Build a professional quality enhancement block to improve
    report richness and evidence traceability.
    """
    unique_sources = {
        str(fact.get("source", "")).strip()
        for fact in evidence_facts
        if str(fact.get("source", "")).strip()
    }
    value_score = estimate_research_value_score(
        compressed_content,
        evidence_facts,
        unique_sources,
    )

    uncertainty_lines: list[str] = []
    if value_score["source_count"] < 2:
        uncertainty_lines.append(
            "- 证据来源较少（<2），关键结论需补充交叉验证来源。"
        )
    if value_score["dimension_count"] < 4:
        uncertainty_lines.append(
            "- 维度覆盖不足（<4），建议补充现状/驱动/对比/风险等分析视角。"
        )
    if value_score["fact_count"] == 0:
        uncertainty_lines.append(
            "- 未抽取到结构化事实，需补充可验证的时间/数值/主体证据。"
        )
    if value_score["recency"] < 0.6:
        uncertainty_lines.append(
            "- 时效性偏弱，建议补充最近1-3年的来源与数据更新。"
        )

    if not uncertainty_lines:
        uncertainty_lines = ["- 当前研究满足基础覆盖要求，建议在最终报告中补充反证说明。"]

    lines = [
        "### Professional Analysis Matrix",
        f"- 结构化事实数: {value_score['fact_count']}",
        f"- 独立来源数: {value_score['source_count']}",
        f"- URL来源数: {len(urls)}",
        f"- 估算维度覆盖: {value_score['dimension_count']}",
        "- 目标门槛: 独立来源>=2，维度覆盖>=4",
        "",
        "### Research Value Score (Heuristic)",
        f"- relevance: {value_score['relevance']}",
        f"- authority: {value_score['authority']}",
        f"- recency: {value_score['recency']}",
        f"- info_density: {value_score['info_density']}",
        f"- composite: {value_score['composite']}",
        "",
        "### Uncertainties & Boundary Conditions",
        *uncertainty_lines,
    ]
    return "\n".join(lines)


def handle_review_failure(
    review_result: ResearchReviewDecision,
    *,
    review_count: int,
    max_attempts: int,
    in_repair_mode: bool,
    main_budget_exhausted: bool,
    repair_tool_calls_used: int,
    max_repair_tool_calls: int,
    preserve_failed_research: bool,
    researcher_id: str,
) -> Command[Literal["researcher", "compress_research"]]:
    """Handle routing when the research review fails.

    处理审查失败时的路由逻辑。
    """
    next_repair_mode = in_repair_mode or main_budget_exhausted
    repair_budget_exhausted = (
        next_repair_mode and repair_tool_calls_used >= max_repair_tool_calls
    )
    no_review_budget_left = review_count + 1 >= max_attempts
    if next_repair_mode and not in_repair_mode:
        logger.info(
            f"researcher[{researcher_id}] 进入修复模式，额外工具调用预算: {max_repair_tool_calls}"
        )

    if not repair_budget_exhausted and not no_review_budget_left:
        feedback_message = f"""根据质量审查，你的研究内容需要改进。

审查反馈：
{review_result.feedback}

具体问题：
{chr(10).join(f"- {issue}" for issue in review_result.specific_issues)}

请根据以上反馈继续研究，解决指出的问题。
 """

        return Command(
            goto="researcher",
            update={
                "researcher_messages": [SystemMessage(content=feedback_message)],
                "review_feedback": review_result.feedback,
                "last_review_decision": "fail",
                "review_count": review_count + 1,
                "in_repair_mode": next_repair_mode,
            },
        )

    if no_review_budget_left:
        logger.info(
            f"researcher[{researcher_id}] 审查预算已用尽，直接收敛到压缩阶段"
        )
    elif repair_budget_exhausted:
        logger.warning(
            f"researcher[{researcher_id}] 修复预算已耗尽，直接进入压缩阶段"
        )

    if preserve_failed_research:
        feedback_lines = "\n".join(
            [f"- {issue}" for issue in review_result.specific_issues]
        )
        review_note = (
            "【审查未通过】以下研究内容可能不完整或存在问题，请谨慎使用。\n"
            f"审查反馈：{review_result.feedback}\n"
            f"具体问题：\n{feedback_lines}"
        )
        return Command(
            goto="compress_research",
            update={
                "researcher_messages": [
                    ToolMessage(
                        content=review_note,
                        name="review_feedback",
                        tool_call_id=f"review_feedback_{review_count + 1}",
                    )
                ],
                "last_review_decision": "fail",
                "review_feedback": review_result.feedback,
                "review_count": review_count + 1,
                "in_repair_mode": False,
            },
        )

    return Command(
        goto="compress_research",
        update={
            "last_review_decision": "fail",
            "review_feedback": review_result.feedback,
            "review_count": review_count + 1,
            "in_repair_mode": False,
        },
    )


__all__ = [
    "ResearchReviewDecision",
    "build_professional_quality_block",
    "estimate_dimension_coverage",
    "estimate_research_value_score",
    "extract_independent_sources_from_messages",
    "extract_urls_from_text",
    "handle_review_failure",
    "sanitize_review_content",
]
