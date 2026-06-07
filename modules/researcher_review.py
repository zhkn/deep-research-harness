"""Researcher review heuristics and quality score helpers."""

import json
import logging
import re
from datetime import datetime
from typing import Any, List, Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from pydantic import BaseModel, Field

from core.configuration import Configuration
from core.model_clients import get_api_key_for_model
from core.shared_utils import extract_json_object_from_text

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


def build_review_prompt(
    *,
    research_topic: str,
    researcher_id: str,
    review_count: int,
    max_attempts: int,
) -> str:
    """构建研究质量审查系统提示词。

    Build the system prompt used by the research quality reviewer.
    """
    review_prompt = """你是一名研究质量审查员，负责评估研究内容的质量和完整性。

你的工作是评估研究员生成的研究内容是否满足质量标准，并决定是否需要重新进行研究。
你需要检查：
1. 幻觉检测 - 内容是否包含无依据的编造信息
2. 内容充分性 - 是否足以回答研究问题
3. 证据质量 - 声明是否有工具调用结果支持

<Research Context>
研究主题：{research_topic}
研究员ID：{researcher_id}
当前是第 {review_count} 次审查（最多 {max_attempts} 次）
</Research Context>

<Evaluation Criteria>

**1. 幻觉检测**
- 检查是否有无证据支持的声明
- 验证所有声称的事实是否有工具调用结果支持
- 识别编造的URL或来源
- 检测数值不一致或矛盾

**2. 内容充分性**
- 评估是否充分回答了研究问题
- 检查是否遗漏关键信息
- 评估研究深度和完整性
- 检查是否覆盖至少4个关键分析维度（可按主题自适配）
 - **信息缺口说明**：若研究员已明确列出检索范围并说明“无公开资料/未检索到”，可视为尽责完成该子任务，不因缺失而直接判定不通过

**3. 来源引用**
- 验证所有引用是否真实存在
- 无 URL 的内部数据可用 [Internal Data]
- 确保没有编造虚假URL

</Evaluation Criteria>

<Decision Guidelines>

**通过审查的情况（passes_quality_check = True）**：
- 无明显幻觉
- 内容充分回答了研究问题
- 所有重要声明都有证据支持
- 来源引用正确且真实
- confidence_score >= 0.7
 - **若明确声明“无公开资料”且列出检索范围与来源，也可通过审查（但需在反馈中标注信息缺口）**

**未通过审查的情况（passes_quality_check = False）**：
- 检测到幻觉或编造信息
- 内容严重不足以回答问题
- 缺少关键信息
- 来源引用错误或虚构
- confidence_score < 0.7

**补充说明（公开信息缺失）**：
- 若研究员已明确说明检索范围、来源类型与缺失项，**不得**仅因公开信息缺失而判定不通过。
- 仅当研究员编造事实、隐瞒缺失或编造来源时，才可据此判定不通过。

</Decision Guidelines>

<Output Requirements>
请严格遵守以下要求：
1. 禁止调用任何工具或函数
2. 禁止输出 functions 或 tool_calls 相关格式
3. 只输出一个JSON对象，不要添加多余文字或代码块
</Output Requirements>

 请以JSON格式返回评估结果，包含以下字段：
{{
    "passes_quality_check": boolean,
    "has_hallucination": boolean,
    "is_sufficient": boolean,
    "confidence_score": float (0.0-1.0),
    "feedback": "详细反馈说明",
    "specific_issues": ["具体问题1", "具体问题2"]
}}
 """
    return review_prompt.format(
        research_topic=research_topic,
        researcher_id=researcher_id,
        review_count=review_count,
        max_attempts=max_attempts,
    )


def build_review_messages(
    *,
    researcher_messages: list[Any],
    research_topic: str,
    researcher_id: str,
    review_count: int,
    max_attempts: int,
) -> tuple[list[SystemMessage | HumanMessage], int, int]:
    """构建审查模型输入消息和自动质量指标。

    Build review model messages plus source and dimension metrics.
    """
    review_context_lines = []
    for msg in researcher_messages:
        if isinstance(msg, ToolMessage):
            tool_name = getattr(msg, "name", "tool")
            if tool_name == "think_tool":
                continue
            sanitized_content = sanitize_review_content(str(msg.content))
            review_context_lines.append(f"[Tool:{tool_name}] {sanitized_content}")
        elif isinstance(msg, AIMessage):
            sanitized_content = sanitize_review_content(str(msg.content))
            review_context_lines.append(f"[AI] {sanitized_content}")
        elif isinstance(msg, HumanMessage):
            review_context_lines.append(f"[Human] {str(msg.content)}")
        elif isinstance(msg, SystemMessage):
            review_context_lines.append(f"[System] {str(msg.content)}")
        else:
            sanitized_content = sanitize_review_content(str(msg))
            review_context_lines.append(sanitized_content)

    review_context = "\n".join(review_context_lines).strip()
    if not review_context:
        review_context = "无研究内容可供审查。"

    independent_sources = extract_independent_sources_from_messages(researcher_messages)
    estimated_dimensions = estimate_dimension_coverage(review_context)
    source_count = len(independent_sources)

    review_context = (
        f"{review_context}\n\n"
        "<Auto Quality Metrics>\n"
        f"- independent_sources_count: {source_count}\n"
        f"- estimated_dimension_coverage: {estimated_dimensions}\n"
        "- target_independent_sources_per_key_conclusion: >= 2\n"
        "- target_dimensions: >= 4\n"
        "</Auto Quality Metrics>"
    )

    return (
        [
            SystemMessage(
                content=build_review_prompt(
                    research_topic=research_topic,
                    researcher_id=researcher_id,
                    review_count=review_count,
                    max_attempts=max_attempts,
                )
            ),
            HumanMessage(content=f"<Research Notes>\n{review_context}\n</Research Notes>"),
        ],
        source_count,
        estimated_dimensions,
    )


def build_review_model_config(
    configurable: Configuration,
    config: RunnableConfig,
) -> dict[str, Any]:
    """构建审查模型运行配置。

    Build runtime config for the review model call.
    """
    return {
        "model": configurable.research_model,
        "max_tokens": configurable.research_model_max_tokens,
        "api_key": get_api_key_for_model(configurable.research_model, config),
        "tags": ["langsmith:nostream"],
        "streaming": False,
        "temperature": 0.1,
    }


def build_structured_review_model(
    *,
    configurable_model: Any,
    configurable: Configuration,
    config: RunnableConfig,
) -> Any:
    """装配结构化研究审查模型。

    Assemble the structured research review model.
    """
    return (
        configurable_model.with_structured_output(ResearchReviewDecision)
        .with_retry(stop_after_attempt=configurable.max_structured_output_retries)
        .with_config(build_review_model_config(configurable, config))
    )


def build_review_failure_context(
    *,
    review_count: int,
    max_attempts: int,
    in_repair_mode: bool,
    main_budget_exhausted: bool,
    repair_tool_calls_used: int,
    max_repair_tool_calls: int,
    configurable: Configuration,
    researcher_id: str,
) -> dict[str, Any]:
    """构建审查失败路由所需上下文。

    Build routing context for failed review decisions.
    """
    return {
        "review_count": review_count,
        "max_attempts": max_attempts,
        "in_repair_mode": in_repair_mode,
        "main_budget_exhausted": main_budget_exhausted,
        "repair_tool_calls_used": repair_tool_calls_used,
        "max_repair_tool_calls": max_repair_tool_calls,
        "preserve_failed_research": configurable.preserve_failed_research,
        "researcher_id": researcher_id,
    }


def parse_review_decision_from_fallback_response(
    fallback_response: Any,
) -> ResearchReviewDecision | None:
    """从非结构化 fallback 响应中解析研究审查结果。

    Parse a research review decision from an unstructured fallback response.
    """
    if isinstance(fallback_response, str):
        response_str = fallback_response
    elif hasattr(fallback_response, "content"):
        response_str = str(fallback_response.content)
    else:
        return None

    json_str = extract_json_object_from_text(
        response_str,
        marker="passes_quality_check",
    )
    if not json_str:
        return None

    try:
        fallback_data = json.loads(json_str)
    except json.JSONDecodeError as exc:
        logger.warning("回退模式: JSON对象解析失败: %s", exc)
        return None

    return ResearchReviewDecision(
        passes_quality_check=fallback_data.get("passes_quality_check", True),
        has_hallucination=fallback_data.get("has_hallucination", False),
        is_sufficient=fallback_data.get("is_sufficient", True),
        confidence_score=fallback_data.get("confidence_score", 0.8),
        feedback=fallback_data.get(
            "feedback",
            "Review completed via fallback parsing",
        ),
        specific_issues=fallback_data.get("specific_issues", []),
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
    "build_review_failure_context",
    "build_review_messages",
    "build_review_model_config",
    "build_review_prompt",
    "build_structured_review_model",
    "estimate_dimension_coverage",
    "estimate_research_value_score",
    "extract_independent_sources_from_messages",
    "extract_urls_from_text",
    "handle_review_failure",
    "parse_review_decision_from_fallback_response",
    "sanitize_review_content",
]
