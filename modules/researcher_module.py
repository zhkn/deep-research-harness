"""Researcher module with quality review gate."""

import asyncio
import math
import json
import logging
import re
from contextvars import ContextVar
from datetime import datetime
from typing import Any, Literal, Optional, List

from langchain.chat_models import init_chat_model
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    get_buffer_string,
    filter_messages,
)
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field

from core.configuration import Configuration
from core.state import (
    EvidenceFactBatch,
    ResearcherOutputState,
    ResearcherState,
)
from core.utils import (
    count_tokens,
    compute_compact_fact_limit,
    compute_fact_extraction_chunk_budget,
    compute_map_reduce_threshold,
    extract_partial_array_objects,
    extract_json_object_from_text,
    extract_tool_calls_with_llm,
    get_all_tools,
    get_api_key_for_model,
    get_model_input_token_limit,
    get_model_token_limit,
    get_today_str,
    invoke_with_timeout_and_retries,
    is_output_length_error,
    is_transient_model_error,
    is_token_limit_exceeded,
    load_json_relaxed,
    normalize_search_tool_args,
    normalize_think_tool_args,
    parse_tool_calls_from_content,
    recover_tool_calls_from_invalid,
    remove_up_to_last_ai_message,
    sanitize_text_for_evidence_extraction,
    split_content_by_tokens,
    split_content_by_tokens_with_overlap,
    truncate_content_preserving_head_tail,
    truncate_content_by_tokens_preserving_urls,
)
from prompts.templates import (
    compress_research_map_human_message,
    compress_research_map_system_prompt,
    compress_research_reduce_human_message,
    compress_research_reduce_system_prompt,
    compress_research_simple_human_message,
    compress_research_system_prompt,
    evidence_fact_extraction_prompt,
    research_system_prompt,
)
from researcher_loop_utils import (
    build_compact_timeout_handoff,
    build_low_signal_research_summary,
    is_low_signal_search_observation,
    is_search_tool_name,
    looks_like_planning_only_response,
    merge_raw_note_fragments,
    observation_signal_snapshot,
    summarize_search_observation,
)

logger = logging.getLogger("DeepResearch")

TRACE_RESEARCHER_PREFIX = "TRACE_RESEARCHER"
TRACE_TOOL_CALL_PREFIX = "TRACE_TOOL_CALL"
TRACE_TASK_ID_CTX: ContextVar[str] = ContextVar("trace_task_id", default="")

configurable_model = init_chat_model(
    configurable_fields=("model", "max_tokens", "api_key"),
)


def _emit_trace(prefix: str, payload: dict[str, Any]) -> None:
    """Emit compact structured trace lines for benchmark reconstruction."""
    current_task_id = TRACE_TASK_ID_CTX.get().strip()
    safe_payload = {}
    if current_task_id and "task_id" not in payload:
        safe_payload["task_id"] = current_task_id[:120]
    for key, value in payload.items():
        if value is None:
            continue
        if isinstance(value, str):
            safe_payload[key] = value[:400]
        elif isinstance(value, list):
            safe_payload[key] = value[:12]
        else:
            safe_payload[key] = value
    logger.info("%s %s", prefix, json.dumps(safe_payload, ensure_ascii=False, sort_keys=True))


def set_trace_task_id_from_config(config: RunnableConfig) -> str:
    """Bind the current top-level task id into trace context for async child spans."""
    configurable = {}
    if isinstance(config, dict):
        configurable = config.get("configurable", {}) or {}
    task_id = str(
        configurable.get("thread_id")
        or configurable.get("task_id")
        or ""
    ).strip()
    TRACE_TASK_ID_CTX.set(task_id)
    return task_id


def emit_researcher_trace(
    researcher_id: str,
    role: str,
    phase: str,
    **extra: Any,
) -> None:
    payload = {
        "researcher_id": str(researcher_id or "N/A"),
        "role": str(role or "general").lower(),
        "phase": phase,
        **extra,
    }
    _emit_trace(TRACE_RESEARCHER_PREFIX, payload)


def emit_tool_call_trace(
    researcher_id: str,
    role: str,
    tool_name: str,
    tool_call_id: str,
    tool_index: int,
    iteration: int,
    event: str,
    **extra: Any,
) -> None:
    payload = {
        "researcher_id": str(researcher_id or "N/A"),
        "role": str(role or "general").lower(),
        "tool_name": str(tool_name or "unknown_tool"),
        "tool_call_id": str(tool_call_id or f"missing_id_{tool_index}"),
        "tool_index": int(tool_index),
        "iteration": int(iteration),
        "event": event,
        **extra,
    }
    _emit_trace(TRACE_TOOL_CALL_PREFIX, payload)


def classify_tool_trace_status(tool_name: str, observation_text: str) -> str:
    """Map tool observation text to a compact trace status.

    Only explicit tool wrapper failures should become error states; generic search
    result text may legitimately contain words like "error" or "rate limit".
    """
    obs_str = str(observation_text or "")
    normalized_obs = obs_str.lower()
    explicit_timeout_markers = [
        f"工具 {tool_name} 调用超时",
        "timed out",
    ]
    if any(marker in obs_str or marker in normalized_obs for marker in explicit_timeout_markers):
        return "timeout"

    explicit_error_prefixes = [
        f"工具 {tool_name} 执行失败:",
        f"工具 {tool_name} 调用失败:",
    ]
    if any(obs_str.startswith(prefix) for prefix in explicit_error_prefixes):
        return "error"
    return "ok"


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
    sanitized = re.sub(r"functions\.\w+", "[TOOL_CALL]", content)
    return sanitized


def truncate_tool_observation(
    content: str,
    model_name: str,
    hard_limit_tokens: int = 6000,
) -> str:
    """截断工具原始输出，避免研究循环上下文膨胀导致模型超长。

    Keep source links while aggressively truncating oversized tool outputs.
    """
    text = str(content or "")
    if not text.strip():
        return text
    if count_tokens(text, model_name) <= hard_limit_tokens:
        return text
    truncated = truncate_content_preserving_head_tail(
        text, hard_limit_tokens, model_name
    )
    return (
        truncated.rstrip()
        + "\n\n[Truncated] 工具输出过长，已截断以防止上下文超限；请基于保留证据继续分析。"
    )


def extend_researcher_raw_notes(
    existing_raw_notes: Optional[List[str]],
    messages: Optional[List[Any]],
) -> list[str]:
    """Preserve researcher evidence across loop iterations without bloating prompts."""
    return merge_raw_note_fragments(existing_raw_notes, messages, max_fragments=80)


def should_retry_missing_tool_calls(
    retry_count: int,
    max_retries: int,
    tool_call_iterations: int,
    in_repair_mode: bool,
    response_content: str,
) -> bool:
    """决定无 tool call 时是否值得再追问一次模型。

    Avoid burning extra rounds when the model has already had enough chances
    or is producing prose instead of actionable tool calls.
    """
    if max_retries <= 0 or retry_count >= max_retries:
        return False
    if in_repair_mode or tool_call_iterations > 0:
        return False
    content = str(response_content or "").strip()
    if looks_like_planning_only_response(content):
        return True
    if content and len(content) >= 24:
        return False
    return True


def compute_context_input_budget(
    input_limit: int,
    output_buffer: int,
) -> int:
    """Cap usable context budget to keep researcher/supervisor calls responsive."""
    remaining_budget = max(24000, input_limit - output_buffer - 4000)
    hard_cap = max(32000, int(input_limit * 0.35))
    return min(remaining_budget, hard_cap)


def compute_local_evidence_chunk_limit(raw_notes_tokens: int) -> int:
    """Return how many representative chunks local evidence extraction may inspect."""
    if raw_notes_tokens < 800:
        return 0
    if raw_notes_tokens >= 12000:
        return 0
    if raw_notes_tokens >= 8000:
        return 2
    if raw_notes_tokens >= 4000:
        return 3
    return 4


def select_representative_chunk_indexes(
    total_chunks: int,
    max_chunks: int,
) -> list[int]:
    """Pick a small set of evenly spaced chunks for budgeted local extraction."""
    if total_chunks <= 0 or max_chunks <= 0:
        return []
    if total_chunks <= max_chunks:
        return list(range(total_chunks))
    if max_chunks == 1:
        return [total_chunks - 1]

    step = (total_chunks - 1) / max(max_chunks - 1, 1)
    indexes = {0, total_chunks - 1}
    for idx in range(1, max_chunks - 1):
        indexes.add(int(round(idx * step)))
    return sorted(index for index in indexes if 0 <= index < total_chunks)[:max_chunks]


def _tool_display_name(tool: Any) -> str:
    """获取工具的名称。

    Get the tool name from tool objects or dicts.
    """
    if hasattr(tool, "name"):
        return getattr(tool, "name", "")
    if isinstance(tool, dict):
        name = tool.get("name", "")
        if name:
            return name
        return tool.get("type", "")
    return ""


def _is_search_tool(tool: Any) -> bool:
    """判断工具是否为搜索工具（统一白名单口径）。"""
    name = _tool_display_name(tool)
    if name in {
        "enhanced_search",
        "tavily_search",
        "web_search",
        "web_search_preview",
        "web_search_20250305",
    }:
        return True
    metadata = getattr(tool, "metadata", {}) or {}
    return metadata.get("type") == "search"


def filter_tools_for_role(
    tools: list[Any],
    role: str,
) -> list[Any]:
    """根据研究员角色过滤可用工具（统一白名单）。

    Filter available tools based on researcher role with a unified whitelist.
    """
    allowed_names = {"think_tool", "ResearchComplete"}
    search_names = {
        _tool_display_name(tool)
        for tool in tools
        if _is_search_tool(tool) and _tool_display_name(tool)
    }
    allowed_names.update(search_names)
    return [tool for tool in tools if _tool_display_name(tool) in allowed_names]


def build_available_tools_block(
    tools: list[Any],
) -> str:
    """构建研究员提示中的可用工具描述。

    Build the available tools block for the researcher prompt.
    """
    descriptions = {
        "tavily_search": "网络搜索工具，用于获取公开资料与证据。",
        "web_search": "网络搜索工具，用于获取公开资料与证据。",
        "web_search_preview": "网络搜索工具，用于获取公开资料与证据。",
        "web_search_20250305": "网络搜索工具，用于获取公开资料与证据。",
        "think_tool": "研究反思与策略规划工具，仅在需要调整检索策略或决定降级时调用。",
        "ResearchComplete": "研究完成信号，用于结束当前研究任务。",
    }
    lines = [
        "你当前可用工具如下（仅可调用此列表中的工具）：",
    ]
    for tool in tools:
        name = _tool_display_name(tool)
        if not name:
            continue
        description = descriptions.get(name, "MCP/自定义工具，用于补充专业信息。")
        lines.append(f"- **{name}**：{description}")

    return "\n".join(lines)


def derive_topic_subquestions(research_topic: str, max_items: int = 5) -> list[str]:
    """从研究主题中提取可执行子问题。

    Derive executable sub-questions from the research topic.
    """
    topic = (research_topic or "").strip()
    if not topic:
        return []

    normalized = topic.replace("；", "。")
    normalized = normalized.replace(";", ".")
    normalized = normalized.replace("？", "。")
    normalized = normalized.replace("?", ".")
    chunks = [chunk.strip(" -\t\n") for chunk in normalized.split("。") if chunk.strip()]

    extracted: list[str] = []
    for chunk in chunks:
        if len(chunk) < 6:
            continue
        extracted.append(chunk)
        if len(extracted) >= max_items:
            break

    return extracted


def build_subquestion_plan(research_topic: str, role: str) -> str:
    """基于研究主题生成子问题计划，提升覆盖度与专业性。

    Build a sub-question plan from topic to improve richness and professionalism.
    """
    topic = (research_topic or "").strip()
    if not topic:
        return ""

    common_dimensions = [
        "定义与范围：核心概念边界、研究对象与时间窗口是什么？",
        "现状与关键事实：目前已知事实、关键数据、主要参与方是什么？",
        "驱动因素：造成当前状态的主要机制、变量和约束是什么？",
        "对比分析：与替代方案/竞品/行业基准相比差异在哪里？",
        "边界与不确定性：有哪些争议、反例、限制条件或证据不足点？",
        "行动建议：在不同前提下应采取什么行动，优先级如何？",
    ]

    focus_line = "综合重点：围绕子任务平衡事实覆盖、机制解释、对比分析、边界说明与可执行结论。"

    topic_subquestions = derive_topic_subquestions(topic)
    lines = [
        "<Subquestion Plan>",
        f"研究主题：{topic}",
        focus_line,
        "请围绕以下子问题进行检索与证据构建：",
    ]
    for idx, dim in enumerate(common_dimensions, start=1):
        lines.append(f"{idx}. {dim}")

    if topic_subquestions:
        lines.append("从用户主题自动提取的子问题（优先执行）：")
        for idx, subq in enumerate(topic_subquestions, start=1):
            lines.append(f"- T{idx}: {subq}")

    lines.append("增强子问题：")
    lines.append("- Q1: 如涉及数据，请补充关键指标、时间范围、样本口径与基准线。")
    lines.append("- Q2: 如涉及机制，请解释关键事件、驱动因素与影响路径。")
    lines.append("- Q3: 如涉及选择或判断，请补充横向对比、适用场景与限制条件。")

    lines.append(
        "要求：每个核心结论尽量有2条独立证据；若不足请明确标注证据缺口与检索范围。"
    )
    lines.append("</Subquestion Plan>")
    return "\n".join(lines)


def build_query_variants_hint(research_topic: str, role: str) -> str:
    """生成检索查询变体提示，提升召回覆盖与证据多样性。

    Build query variant hints to improve retrieval recall and source diversity.
    """
    topic = (research_topic or "").strip()
    if not topic:
        return ""

    role_suffix = "兼顾事实、机制、对比、边界和建议词汇"

    return (
        "<Query Variants Hint>\n"
        f"主题：{topic}\n"
        "请至少构造 3 组检索query变体并分别检索：\n"
        "1) 中文主问题 + 关键实体 + 时间范围；\n"
        "2) 英文术语或同义词版本；\n"
        "3) 反向验证查询（加入 争议/风险/失败/limitations 等词）；\n"
        f"角色增强要求：{role_suffix}\n"
        "当检索失败或需要调整策略时可调用 think_tool，总结缺口并缩小下一轮查询。\n"
        "</Query Variants Hint>"
    )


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
        for label in ["[财务数据库]", "[Internal Data]", "[Internal Financial Data]"]:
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


async def researcher(
    state: ResearcherState, config: RunnableConfig
) -> Command[Literal["researcher_tools"]]:
    """个体研究员，对特定主题进行聚焦研究。

    该研究员从监督器接收特定研究主题，并使用可用工具
    (搜索、think_tool、MCP工具)收集全面信息。
    可以在搜索之间使用think_tool进行战略规划。

    Args:
        state: 包含消息和主题上下文的当前研究员状态
        config: 运行时配置，包含模型设置和工具可用性

    Returns:
        Command: 返回命令，继续到researcher_tools进行工具执行
    """

    set_trace_task_id_from_config(config)

    role = state.get("role", "general")
    researcher_id = state.get("researcher_id", "N/A")
    research_topic = state.get("research_topic", "Unknown")
    topic_excerpt = research_topic[:180]
    logger.info(
        f"=== 进入子节点: researcher (Topic: {research_topic}, ID: {researcher_id}, Role: {role}) ==="
    )
    emit_researcher_trace(
        researcher_id,
        role,
        "enter",
        topic_excerpt=topic_excerpt,
        tool_call_iterations=int(state.get("tool_call_iterations", 0)),
        review_count=int(state.get("review_count", 0)),
        in_repair_mode=bool(state.get("in_repair_mode", False)),
    )

    configurable = Configuration.from_runnable_config(config)
    researcher_messages = state.get("researcher_messages", [])

    tools = filter_tools_for_role(await get_all_tools(config), role)
    if len(tools) == 0:
        raise ValueError(
            "No tools found to conduct research: Please configure either your "
            "search API or add MCP tools to your configuration."
        )

    research_model_config = {
        "model": configurable.research_model,
        "max_tokens": configurable.research_model_max_tokens,
        "api_key": get_api_key_for_model(configurable.research_model, config),
        "tags": ["langsmith:nostream"],
        "streaming": False,
        "temperature": 0.1,
        "top_p": 1,
    }

    now = datetime.now()
    current_year = now.year
    recent_five_years_range = f"{current_year - 4}-{current_year}"
    recent_five_years_list = ", ".join(
        str(year) for year in range(current_year - 4, current_year + 1)
    )
    recent_three_years_range = f"{current_year - 2}-{current_year}"

    available_tools_block = build_available_tools_block(tools)
    base_researcher_prompt = research_system_prompt.format(
        mcp_prompt=configurable.mcp_prompt or "",
        date=get_today_str(),
        current_year=current_year,
        recent_five_years_range=recent_five_years_range,
        recent_five_years_list=recent_five_years_list,
        recent_three_years_range=recent_three_years_range,
        available_tools_block=available_tools_block,
    )
    research_topic = state.get("research_topic", "")
    subquestion_plan = build_subquestion_plan(
        research_topic,
        role,
    )
    query_variants_hint = build_query_variants_hint(
        research_topic,
        role,
    )
    quality_constraints = (
        "<Quality Constraints>\n"
        "1) 先做检索再下结论，禁止无依据断言；\n"
        "2) 区分事实与判断；\n"
        "3) 尽量提供反证或冲突信息；\n"
        "4) 每个关键结论优先提供2条独立来源，若不足需明确说明；\n"
        "5) 输出中保留来源线索与关键原句，便于最终报告引用闭环；\n"
        "6) 当主题包含比较/选型/评估时，必须输出横向对比维度与适用边界；\n"
        "7) 优先抽取可验证硬信息：时间、数值、机构、样本口径；\n"
        "8) 仅在检索失败、需要调整策略或准备降级时调用 think_tool；\n"
        "9) 结论应包含适用条件，避免绝对化表达；\n"
        "10) 内容应覆盖至少4个关键分析维度（如现状/驱动/对比/风险）。\n"
        "</Quality Constraints>"
    )
    researcher_prompt = "\n\n".join(
        [
            base_researcher_prompt,
            subquestion_plan,
            query_variants_hint,
            quality_constraints,
        ]
    )

    role_completion_guidance = (
        "<Role-specific Completion Gate>\n"
        "在调用 ResearchComplete 前，必须先在 think_tool 中自检并确认：\n"
        "1) 至少覆盖4个关键分析维度（可按主题自适配）；\n"
        "2) 关键结论尽量具备2条独立来源，若不足需说明检索缺口；\n"
        "3) 至少1条反证/争议/限制条件（若无，需说明检索范围）；\n"
        "4) 至少1处横向对比（竞品/方案/行业基准）或说明无法获取。\n"
        "若未满足上述要求，不要调用 ResearchComplete。\n"
        "</Role-specific Completion Gate>"
    )
    messages = [
        SystemMessage(content=researcher_prompt),
        SystemMessage(content=role_completion_guidance),
    ] + researcher_messages

    research_model = (
        configurable_model.bind_tools(tools, parallel_tool_calls=True, tool_choice="any")
        .with_retry(stop_after_attempt=configurable.max_structured_output_retries)
        .with_config(research_model_config)
    )

    # Context optimization: trim context to fit model input budget
    if configurable.enable_context_pruning:
        try:
            from core.context_manager import optimize_researcher_context
            
            # Calculate safe input budget
            input_limit = (
                get_model_input_token_limit(configurable.research_model)
                or configurable.max_input_tokens
                or 240000
            )
            output_buffer = max(configurable.research_model_max_tokens, 8000)
            safe_input_budget = compute_context_input_budget(
                input_limit,
                output_buffer,
            )
            
            original_count = len(messages)
            
            # Optimize context using research_topic as current_query
            messages = optimize_researcher_context(
                messages=messages,
                max_tokens=safe_input_budget,
                current_query=state.get("research_topic", ""),
                model_name=configurable.research_model,
                hot_size=configurable.context_hot_size,
                prune_threshold=configurable.context_prune_threshold,
            )
            # 二次保护：若仍然过大，仅保留系统提示 + 最近若干消息
            if len(messages) > 32:
                messages = messages[:2] + messages[-30:]
            
            optimized_count = len(messages)
            logger.info(
                f"[Context Optimization] Researcher context optimized: "
                f"{original_count} → {optimized_count} messages, "
                f"budget={safe_input_budget} tokens"
            )
        except Exception as e:
            logger.warning(
                f"⚠️  [Context Optimization] Failed to optimize researcher context, "
                f"using unoptimized context: {e}"
            )

    logger.debug("子研究员正在规划工具调用...")
    try:
        response = await invoke_with_timeout_and_retries(
            lambda: research_model.ainvoke(messages),
            timeout_seconds=configurable.llm_request_timeout_seconds,
            max_retries=configurable.llm_request_timeout_retries,
            log_label=f"研究员[{state.get('researcher_id', 'N/A')}] 模型调用",
        )
    except asyncio.TimeoutError:
        logger.error("子研究员模型调用超时，进入审查阶段")
        emit_researcher_trace(
            researcher_id,
            role,
            "model_timeout_handoff",
            topic_excerpt=topic_excerpt,
        )
        return Command(
            goto="review_research",
            update={
                "researcher_messages": researcher_messages,
                "researcher_retry_count": 0,
            },
        )

    if not response.tool_calls and isinstance(response.content, str):
        parsed_tool_calls = parse_tool_calls_from_content(response.content)
        allowed_tool_names = {
            tool.name if hasattr(tool, "name") else tool.get("name", "")
            for tool in tools
        }
        parsed_tool_calls = [
            tc for tc in parsed_tool_calls if tc.get("name") in allowed_tool_names
        ]
        if not parsed_tool_calls:
            parsed_tool_calls = await extract_tool_calls_with_llm(
                content=response.content,
                allowed_tools=allowed_tool_names,
                model_name=configurable.research_model,
                api_key=get_api_key_for_model(configurable.research_model, config),
                max_retries=configurable.max_structured_output_retries,
                timeout_seconds=configurable.llm_request_timeout_seconds,
            )

        if parsed_tool_calls:
            logger.warning(
                f"researcher[{state.get('researcher_id', 'N/A')}] 未返回 tool_calls，已从文本抽取到 {len(parsed_tool_calls)} 个工具调用"
            )
            response = AIMessage(
                content=response.content,
                tool_calls=parsed_tool_calls,
                additional_kwargs=response.additional_kwargs,
                response_metadata=response.response_metadata,
                id=response.id,
            )

    if not response.tool_calls and getattr(response, "invalid_tool_calls", None):
        recovered_calls = recover_tool_calls_from_invalid(
            response.invalid_tool_calls
        )
        allowed_tool_names = {
            tool.name if hasattr(tool, "name") else tool.get("name", "")
            for tool in tools
        }
        recovered_calls = [
            tc for tc in recovered_calls if tc.get("name") in allowed_tool_names
        ]
        if recovered_calls:
            logger.warning(
                "researcher[%s] 从 invalid_tool_calls 中恢复了 %d 个工具调用",
                state.get("researcher_id", "N/A"),
                len(recovered_calls),
            )
            response = AIMessage(
                content=response.content,
                tool_calls=recovered_calls,
                additional_kwargs=response.additional_kwargs,
                response_metadata=response.response_metadata,
                id=response.id,
            )

    if response.tool_calls:
        tool_names = [tc["name"] for tc in response.tool_calls]
        logger.info(f"子研究员调用工具: {tool_names}")
        logger.info(f"子研究员 Called: {tool_names}")
        emit_researcher_trace(
            researcher_id,
            role,
            "model_response",
            topic_excerpt=topic_excerpt,
            tool_names=tool_names,
            tool_call_count=len(tool_names),
            response_chars=len(str(getattr(response, "content", "") or "")),
        )
    else:
        emit_researcher_trace(
            researcher_id,
            role,
            "model_response",
            topic_excerpt=topic_excerpt,
            tool_names=[],
            tool_call_count=0,
            response_chars=len(str(getattr(response, "content", "") or "")),
        )

    return Command(
        goto="researcher_tools",
        update={
            # 只追加当前轮的模型响应，reducer 会与历史消息相加
            "researcher_messages": [response],
            "tool_call_iterations": state.get("tool_call_iterations", 0) + 1,
        },
    )


async def execute_tool_safely(
    tool: BaseTool, args: dict, config: RunnableConfig
) -> Any:
    """安全执行工具，包含超时与重试。

    Safe tool execution with timeout and retry handling.
    """
    configurable = Configuration.from_runnable_config(config)
    tool_name = getattr(tool, "name", "tool")
    tool_metadata = getattr(tool, "metadata", {}) or {}
    if tool_name == "tavily_search":
        args = normalize_search_tool_args(args)
    timeout_seconds = configurable.tool_call_timeout_seconds
    if tool_metadata.get("type") == "search" or tool_name in {"tavily_search", "web_search"}:
        timeout_seconds = configurable.search_tool_timeout_seconds

    try:
        logger.debug(f"执行工具 {tool_name}，参数: {str(args)}...")
        return await invoke_with_timeout_and_retries(
            lambda: tool.ainvoke(args, config),
            timeout_seconds=timeout_seconds,
            max_retries=configurable.tool_call_timeout_retries,
            log_label=f"工具 {tool_name}",
        )
    except asyncio.TimeoutError:
        error_msg = (
            f"工具 {tool_name} 调用超时（{timeout_seconds}秒），"
            "已超过最大重试次数"
        )
        logger.error(error_msg)
        return error_msg
    except Exception as e:
        logger.error(f"工具 {tool_name} 执行失败: {e}")
        return f"工具 {tool_name} 执行失败: {e}"


async def researcher_tools(
    state: ResearcherState, config: RunnableConfig
) -> Command[Literal["researcher", "review_research", "compress_research"]]:
    """执行研究员调用的工具，包括搜索工具和战略思考。

    此函数处理各种类型的研究员工具调用：
    1. think_tool - 战略反思，继续研究对话
    2. 搜索工具 (tavily_search, web_search) - 信息收集
    3. MCP工具 - 外部工具集成
    4. ResearchComplete - 表示单个研究任务完成

    Args:
        state: 包含消息和迭代次数的当前研究员状态
        config: 运行时配置，包含研究限制和工具设置

    Returns:
        Command: 返回命令，要么继续研究循环，要么进入压缩阶段
    """

    set_trace_task_id_from_config(config)

    logger.info("=== 进入子节点: researcher_tools ===")

    configurable = Configuration.from_runnable_config(config)
    researcher_messages = state.get("researcher_messages", [])
    most_recent_message = researcher_messages[-1]

    logger.debug(f"researcher 最近的response : {str(most_recent_message)}")
    logger.debug(f"researcher 最近的消息内容 : {str(most_recent_message.content)}")
    if most_recent_message.tool_calls:
        logger.debug(f"researcher 包含的工具调用: {most_recent_message.tool_calls}")

    has_tool_calls = bool(most_recent_message.tool_calls)

    researcher_id = state.get("researcher_id", "N/A")
    role = state.get("role", "general")
    research_topic = state.get("research_topic", "Unknown")
    current_iteration = int(state.get("tool_call_iterations", 0))
    topic_summary = (
        research_topic[:50] if len(research_topic) > 50 else research_topic
    )
    in_repair_mode = state.get("in_repair_mode", False)
    repair_tool_calls_used = state.get("repair_tool_calls_used", 0)
    max_repair_tool_calls = configurable.max_repair_tool_calls

    if in_repair_mode and repair_tool_calls_used >= max_repair_tool_calls:
        logger.warning(
            f"researcher[{researcher_id} - {role.upper()}] 修复预算已耗尽，强制进入压缩阶段"
        )
        return Command(
            goto="compress_research",
            update={
                "last_review_decision": "fail",
                "review_feedback": "修复预算已耗尽",
                "in_repair_mode": False,
            },
        )

    if not has_tool_calls:
        retry_count = state.get("researcher_retry_count", 0)
        max_retries = configurable.max_researcher_tool_call_retries

        logger.warning(
            f"researcher[{researcher_id} - {role.upper()}] 未返回 tool calls (第{retry_count + 1}次尝试, 最多{max_retries}次)"
        )

        if should_retry_missing_tool_calls(
            retry_count=retry_count,
            max_retries=max_retries,
            tool_call_iterations=state.get("tool_call_iterations", 0),
            in_repair_mode=in_repair_mode,
            response_content=str(getattr(most_recent_message, "content", "") or ""),
        ):
            logger.info(
                f"researcher[{researcher_id} - {role.upper()}] 将重试 (重试次数: {retry_count + 1}/{max_retries}) 主题: {topic_summary}..."
            )
            emit_researcher_trace(
                researcher_id,
                role,
                "retry_no_tool_calls",
                tool_call_iterations=current_iteration,
                retry_count=retry_count + 1,
                topic_excerpt=research_topic[:180],
            )
            return Command(
                goto="researcher",
                update={
                    "researcher_retry_count": retry_count + 1,
                    "researcher_messages": [
                        SystemMessage(
                            content=(
                                "上一轮你输出了研究计划或说明文字，但没有实际执行工具。"
                                "下一条回复必须直接调用搜索工具或返回 ResearchComplete；"
                                "禁止再次输出“研究启动声明”“第一步计划”之类的铺垫文本。"
                            )
                        )
                    ],
                    "research_topic": state.get("research_topic", ""),
                    "researcher_id": researcher_id,
                    "tool_call_iterations": state.get("tool_call_iterations", 0),
                },
            )
        else:
            logger.error(
                f"researcher[{researcher_id}] 已重试{max_retries}次仍未返回 tool calls, 进入压缩阶段"
            )
            emit_researcher_trace(
                researcher_id,
                role,
                "handoff_review_no_tool_calls",
                tool_call_iterations=current_iteration,
                retry_count=retry_count,
                topic_excerpt=research_topic[:180],
            )
            return Command(
                goto="review_research",
                update={
                    "researcher_messages": researcher_messages,
                    "researcher_retry_count": 0,
                },
            )

    if state.get("researcher_retry_count", 0) > 0:
        logger.info(
            f"researcher[{researcher_id} - {role.upper()}] 重试成功，重置重试计数器"
        )

    tools = filter_tools_for_role(await get_all_tools(config), role)
    tools_by_name = {
        _tool_display_name(tool): tool
        for tool in tools
        if _tool_display_name(tool)
    }

    tool_calls = most_recent_message.tool_calls or []
    observations = []
    tool_outputs = []
    review_seed_messages = []
    if str(getattr(most_recent_message, "content", "") or "").strip():
        review_seed_messages.append(most_recent_message)
    search_tool_calls_this_round = 0
    low_signal_search_calls_this_round = 0
    search_observation_summaries = []
    executed_tool_call = False
    for idx, tool_call in enumerate(tool_calls, start=1):
        tool_name = tool_call.get("name", "unknown_tool")
        tool_call_id = tool_call.get("id", f"missing_id_{idx}")
        tool_instance = tools_by_name.get(tool_name)

        if tool_instance is None:
            error_msg = f"未找到工具: {tool_name}"
            logger.error(f"researcher[{researcher_id} - {idx}] {error_msg}")
            observations.append(error_msg)
            tool_outputs.append(
                ToolMessage(
                    content=error_msg,
                    name=tool_name,
                    tool_call_id=tool_call_id,
                )
            )
            emit_tool_call_trace(
                researcher_id,
                role,
                tool_name,
                tool_call_id,
                idx,
                current_iteration,
                "finish",
                status="missing_tool",
                error=error_msg,
            )
            continue

        args = tool_call.get("args") or {}
        if not isinstance(args, dict):
            logger.warning(
                f"researcher[{researcher_id} - {role.upper()} - {idx}] 工具参数格式异常: {type(args)}"
            )
            args = {"input": str(args)}
        if tool_name == "think_tool":
            args = normalize_think_tool_args(args)

        try:
            logger.info(
                f"researcher[{researcher_id} - {role.upper()} - {idx}] 工具 {tool_name} Called"
            )
            emit_tool_call_trace(
                researcher_id,
                role,
                tool_name,
                tool_call_id,
                idx,
                current_iteration,
                "start",
            )
            observation = await execute_tool_safely(tool_instance, args, config)
            obs_str = str(observation)
            obs_str = truncate_tool_observation(
                obs_str,
                configurable.research_model,
                hard_limit_tokens=5000,
            )
            logger.info(
                f"researcher[{researcher_id} - {role.upper()} - {idx}] 工具 {tool_name} 返回结果长度: {len(obs_str)}"
            )
            search_summary = None
            if is_search_tool_name(tool_name):
                search_tool_calls_this_round += 1
                search_summary = summarize_search_observation(tool_name, obs_str)
                search_observation_summaries.append(search_summary)
                if bool(search_summary.get("low_signal")):
                    low_signal_search_calls_this_round += 1
            observations.append(obs_str)
            tool_outputs.append(
                ToolMessage(
                    content=obs_str,
                    name=tool_name,
                    tool_call_id=tool_call_id,
                )
            )
            status = classify_tool_trace_status(tool_name, obs_str)
            emit_tool_call_trace(
                researcher_id,
                role,
                tool_name,
                tool_call_id,
                idx,
                current_iteration,
                "finish",
                status=status,
                result_length=len(obs_str),
                url_count=int(search_summary.get("url_count", 0) or 0)
                if search_summary
                else 0,
                source_count=int(search_summary.get("source_count", 0) or 0)
                if search_summary
                else 0,
                query_count=int(search_summary.get("query_count", 0) or 0)
                if search_summary
                else 0,
                low_signal=bool(search_summary.get("low_signal", False))
                if search_summary
                else False,
                domains=list(search_summary.get("domains", []) or [])
                if search_summary
                else [],
                titles_preview=list(search_summary.get("titles_preview", []) or [])
                if search_summary
                else [],
                result_preview=str(search_summary.get("result_preview", "") or "")
                if search_summary
                else "",
            )
            executed_tool_call = True
        except Exception as e:
            error_msg = f"工具 {tool_name} 执行失败: {str(e)}"
            logger.error(
                f"researcher[{researcher_id} - {role.upper()} - {idx}] {error_msg}"
            )
            observations.append(error_msg)
            tool_outputs.append(
                ToolMessage(
                    content=error_msg,
                    name=tool_name,
                    tool_call_id=tool_call_id,
                )
            )
            emit_tool_call_trace(
                researcher_id,
                role,
                tool_name,
                tool_call_id,
                idx,
                current_iteration,
                "finish",
                status="error",
                error=error_msg,
            )
            executed_tool_call = True

    exceeded_iterations = (
        state.get("tool_call_iterations", 0) >= configurable.max_react_tool_calls
    )
    research_complete_called = any(
        tool_call["name"] == "ResearchComplete"
        for tool_call in most_recent_message.tool_calls
    )

    if exceeded_iterations:
        logger.warning(
            f"子研究员达到最大工具调用次数 ({configurable.max_react_tool_calls})"
        )

    update_repair_state = {}
    if in_repair_mode and has_tool_calls:
        update_repair_state["repair_tool_calls_used"] = repair_tool_calls_used + 1
        update_repair_state["in_repair_mode"] = True

    previous_low_signal_streak = int(state.get("low_signal_search_streak", 0) or 0)
    if search_tool_calls_this_round > 0:
        next_low_signal_streak = (
            previous_low_signal_streak + 1
            if low_signal_search_calls_this_round == search_tool_calls_this_round
            else 0
        )
    else:
        next_low_signal_streak = previous_low_signal_streak
    update_repair_state["low_signal_search_streak"] = next_low_signal_streak
    accumulated_raw_notes = extend_researcher_raw_notes(
        state.get("raw_notes", []),
        review_seed_messages + tool_outputs,
    )

    def emit_search_observation_assessment(next_action: str) -> None:
        if search_tool_calls_this_round <= 0:
            return
        total_urls = 0
        total_sources = 0
        domains = []
        titles = []
        seen_domains = set()
        seen_titles = set()
        for item in search_observation_summaries:
            if not isinstance(item, dict):
                continue
            total_urls += int(item.get("url_count", 0) or 0)
            total_sources += int(item.get("source_count", 0) or 0)
            for domain in item.get("domains", []) or []:
                domain = str(domain or "").strip()
                if not domain or domain in seen_domains:
                    continue
                seen_domains.add(domain)
                domains.append(domain)
                if len(domains) >= 6:
                    break
            for title in item.get("titles_preview", []) or []:
                title = str(title or "").strip()
                if not title or title in seen_titles:
                    continue
                seen_titles.add(title)
                titles.append(title)
                if len(titles) >= 4:
                    break
        emit_researcher_trace(
            researcher_id,
            role,
            "search_observation_assessment",
            search_tool_calls=search_tool_calls_this_round,
            low_signal_calls=low_signal_search_calls_this_round,
            url_count=total_urls,
            source_count=total_sources,
            top_domains=domains,
            source_titles=titles,
            next_action=next_action,
        )

    if exceeded_iterations or research_complete_called:
        logger.info(f"[{role.upper()}] {topic_summary}... - 完成，准备进入审查")
        emit_search_observation_assessment("review")
        emit_researcher_trace(
            researcher_id,
            role,
            "handoff_review",
            reason="max_iterations" if exceeded_iterations else "research_complete",
            tool_call_iterations=current_iteration,
        )

        return Command(
            goto="review_research",
            update={
                "researcher_messages": review_seed_messages + tool_outputs,
                "raw_notes": accumulated_raw_notes,
                **update_repair_state,
            },
        )

    if next_low_signal_streak >= 2:
        gap_message = (
            f"连续 {next_low_signal_streak} 轮搜索未获得可用外部来源或有效证据，"
            "为避免 researcher 空转，提前结束检索并直接进入轻量压缩。"
        )
        logger.info(
            f"researcher[{researcher_id} - {role.upper()}] {gap_message}"
        )
        emit_search_observation_assessment("compress")
        emit_researcher_trace(
            researcher_id,
            role,
            "handoff_compress",
            reason="low_signal_search_streak",
            tool_call_iterations=current_iteration,
            low_signal_search_streak=next_low_signal_streak,
        )
        return Command(
            goto="compress_research",
            update={
                "researcher_messages": review_seed_messages
                + tool_outputs
                + [SystemMessage(content=gap_message)],
                "raw_notes": extend_researcher_raw_notes(
                    accumulated_raw_notes,
                    [SystemMessage(content=gap_message)],
                ),
                "researcher_retry_count": 0,
                "skip_review_due_to_low_signal": True,
                **update_repair_state,
            },
        )

    logger.info(f"[{role.upper()}] {topic_summary}... - 继续研究，已完成工具执行")
    emit_search_observation_assessment("continue")
    emit_researcher_trace(
        researcher_id,
        role,
        "loop_continue",
        tool_call_iterations=current_iteration,
        tool_call_count=len(tool_calls),
    )

    return Command(
        goto="researcher",
        update={
            "researcher_messages": tool_outputs,
            "raw_notes": accumulated_raw_notes,
            "researcher_retry_count": 0,
            **update_repair_state,
        },
    )


async def review_research(
    state: ResearcherState, config: RunnableConfig
) -> Command[Literal["researcher", "compress_research"]]:
    """审查研究内容质量，决定是否需要重新研究。

    此函数评估研究的质量和完整性，检测幻觉和内容不足。
    如果质量不达标，提供反馈并路由回研究员进行补充研究。

    Args:
        state: 包含研究消息和审查状态的当前研究员状态
        config: 运行时配置，包含审查设置

    Returns:
        Command: 返回命令，要么重新研究（researcher），要么进入压缩（compress_research）
    """

    set_trace_task_id_from_config(config)

    logger.info("=== 进入子节点: review_research ===")

    configurable = Configuration.from_runnable_config(config)

    if not configurable.enable_research_review:
        logger.info("研究审查已禁用，直接进入压缩阶段")
        return Command(goto="compress_research")

    review_count = state.get("review_count", 0)
    max_attempts = configurable.max_research_review_attempts
    in_repair_mode = state.get("in_repair_mode", False)
    repair_tool_calls_used = state.get("repair_tool_calls_used", 0)
    max_repair_tool_calls = configurable.max_repair_tool_calls
    main_budget_exhausted = (
        state.get("tool_call_iterations", 0) >= configurable.max_react_tool_calls
    )

    if review_count >= max_attempts:
        logger.warning(f"已达到最大审查次数 ({max_attempts})，进入压缩阶段")
        return Command(
            goto="compress_research",
            update={
                "last_review_decision": "fail",
                "review_feedback": "已达到最大审查次数",
                "review_count": review_count + 1,
                "in_repair_mode": False,
            },
        )

    researcher_messages = state.get("researcher_messages", [])
    research_topic = state.get("research_topic", "Unknown")
    researcher_id = state.get("researcher_id", "N/A")
    role = state.get("role", "general")

    emit_researcher_trace(
        researcher_id,
        role,
        "review_start",
        review_count=review_count + 1,
        max_attempts=max_attempts,
        topic_excerpt=str(research_topic)[:180],
    )

    logger.info(
        f"开始审查研究内容（第 {review_count + 1}/{max_attempts} 次），"
        f"主题: {research_topic[:50]}..."
    )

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

    formatted_review_prompt = review_prompt.format(
        research_topic=research_topic,
        researcher_id=researcher_id,
        review_count=review_count,
        max_attempts=max_attempts,
    )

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

    review_messages = [
        SystemMessage(content=formatted_review_prompt),
        HumanMessage(content=f"<Research Notes>\n{review_context}\n</Research Notes>"),
    ]

    review_model_config = {
        "model": configurable.research_model,
        "max_tokens": configurable.research_model_max_tokens,
        "api_key": get_api_key_for_model(configurable.research_model, config),
        "tags": ["langsmith:nostream"],
        "streaming": False,
        "temperature": 0.1,
    }

    review_model = (
        configurable_model.with_structured_output(ResearchReviewDecision)
        .with_retry(stop_after_attempt=configurable.max_structured_output_retries)
        .with_config(review_model_config)
    )

    def handle_review_failure(
        review_result: ResearchReviewDecision,
    ) -> Command[Literal["researcher", "compress_research"]]:
        """处理审查失败时的路由逻辑。

        Handle routing when the review fails.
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

        if configurable.preserve_failed_research:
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

    try:
        logger.debug("正在调用审查模型...")
        review_result = await invoke_with_timeout_and_retries(
            lambda: review_model.ainvoke(review_messages),
            timeout_seconds=configurable.llm_request_timeout_seconds,
            max_retries=configurable.llm_request_timeout_retries,
            log_label=f"审查模型[{researcher_id}]",
        )
        logger.debug(f"审查模型返回类型: {type(review_result)}")

        logger.info(
            f"审查结果: passes={review_result.passes_quality_check}, "
            f"hallucination={review_result.has_hallucination}, "
            f"confidence={review_result.confidence_score:.2f}, "
            f"sources={source_count}, dimensions={estimated_dimensions}"
        )

        soft_fail_issues: list[str] = []
        if source_count < 2:
            soft_fail_issues.append("独立来源不足（<2），建议补充更多交叉验证来源")
        if estimated_dimensions < 4:
            soft_fail_issues.append("分析维度覆盖不足（<4），建议补充现状/驱动/对比/风险等维度")

        confidence_threshold = configurable.research_review_confidence_threshold
        soft_fail_round_cap = max(configurable.review_soft_fail_max_rounds, 0)
        soft_fail_rounds_used = max(review_count - 1, 0)
        repair_budget_exhausted_now = in_repair_mode and repair_tool_calls_used >= max_repair_tool_calls

        if review_result.passes_quality_check and review_result.confidence_score >= confidence_threshold:
            allow_soft_fail = (
                bool(soft_fail_issues)
                and soft_fail_round_cap > 0
                and soft_fail_rounds_used < soft_fail_round_cap
                and review_count + 1 < max_attempts
                and not repair_budget_exhausted_now
            )
            if allow_soft_fail:
                merged_feedback = (
                    f"{review_result.feedback}\n\n质量增强建议：\n"
                    + "\n".join(f"- {issue}" for issue in soft_fail_issues)
                )
                guidance_message = (
                    "请继续补充研究以提升报告效果（准确性/丰富性/专业性）：\n"
                    + "\n".join(f"- {issue}" for issue in soft_fail_issues)
                    + "\n仅允许本轮补证，完成后再调用 ResearchComplete。"
                )
                logger.info(
                    "审查软失败：进入补证轮次（%s/%s）",
                    soft_fail_rounds_used + 1,
                    soft_fail_round_cap,
                )
                emit_researcher_trace(
                    researcher_id,
                    role,
                    "review_result",
                    status="soft_fail",
                    confidence=review_result.confidence_score,
                    review_count=review_count + 1,
                )
                return Command(
                    goto="researcher",
                    update={
                        "researcher_messages": [SystemMessage(content=guidance_message)],
                        "review_feedback": merged_feedback,
                        "last_review_decision": "fail",
                        "review_count": review_count + 1,
                        "in_repair_mode": in_repair_mode or main_budget_exhausted,
                    },
                )

            if soft_fail_issues:
                logger.info(
                    "审查通过但存在软失败建议，因阈值/预算限制直接收敛：issues=%s",
                    len(soft_fail_issues),
                )

            logger.info("审查通过，进入压缩阶段")
            emit_researcher_trace(
                researcher_id,
                role,
                "review_result",
                status="pass",
                confidence=review_result.confidence_score,
                review_count=review_count + 1,
            )
            return Command(
                goto="compress_research",
                update={
                    "last_review_decision": "pass",
                    "review_count": review_count + 1,
                    "in_repair_mode": False,
                },
            )
        else:
            logger.info(f"审查未通过: {review_result.feedback}")
            logger.info(f"具体问题: {', '.join(review_result.specific_issues)}")
            emit_researcher_trace(
                researcher_id,
                role,
                "review_result",
                status="fail",
                confidence=review_result.confidence_score,
                review_count=review_count + 1,
            )
            return handle_review_failure(review_result)

    except Exception as e:
        if isinstance(e, asyncio.TimeoutError):
            logger.error("审查模型调用超时，进入回退模式")
        else:
            logger.exception(f"审查过程中发生错误: {e}")

        try:
            fallback_model = configurable_model.with_config(review_model_config)
            fallback_response = await invoke_with_timeout_and_retries(
                lambda: fallback_model.ainvoke(review_messages),
                timeout_seconds=configurable.llm_request_timeout_seconds,
                max_retries=configurable.llm_request_timeout_retries,
                log_label=f"审查回退模型[{researcher_id}]",
            )

            logger.debug(f"回退模式: 模型响应类型: {type(fallback_response)}")

            if isinstance(fallback_response, str):
                response_str = fallback_response
                logger.debug(f"回退模式: 原始响应长度: {len(response_str)}")
                logger.debug(f"回退模式: 响应内容(前300字): {response_str[:300]}...")

                json_str = extract_json_object_from_text(
                    response_str, marker="passes_quality_check"
                )

                if json_str:
                    logger.debug(f"回退模式: 成功提取JSON对象")

                    try:
                        logger.debug(f"回退模式: 尝试解析JSON对象")
                        fallback_data = json.loads(json_str)
                        review_result = ResearchReviewDecision(
                            passes_quality_check=fallback_data.get(
                                "passes_quality_check", True
                            ),
                            has_hallucination=fallback_data.get(
                                "has_hallucination", False
                            ),
                            is_sufficient=fallback_data.get("is_sufficient", True),
                            confidence_score=fallback_data.get("confidence_score", 0.8),
                            feedback=fallback_data.get(
                                "feedback", "Review completed via fallback parsing"
                            ),
                            specific_issues=fallback_data.get("specific_issues", []),
                        )
                        logger.info("回退模式: 成功解析审查结果")

                        if (
                            review_result.passes_quality_check
                            and review_result.confidence_score >= 0.7
                        ):
                            emit_researcher_trace(
                                researcher_id,
                                role,
                                "review_result",
                                status="pass_fallback",
                                confidence=review_result.confidence_score,
                                review_count=review_count + 1,
                            )
                            return Command(
                                goto="compress_research",
                                update={
                                    "last_review_decision": "pass",
                                    "review_count": review_count + 1,
                                    "in_repair_mode": False,
                                },
                            )
                        else:
                            emit_researcher_trace(
                                researcher_id,
                                role,
                                "review_result",
                                status="fail_fallback",
                                confidence=review_result.confidence_score,
                                review_count=review_count + 1,
                            )
                            return handle_review_failure(review_result)
                    except json.JSONDecodeError as json_e:
                        logger.warning(f"回退模式: JSON对象解析失败: {json_e}")
                else:
                    logger.warning("回退模式: 未找到有效JSON对象")
            elif hasattr(fallback_response, "content"):
                response_str = str(fallback_response.content)
                logger.debug(
                    f"回退模式: 响应包含content属性，长度: {len(response_str)}"
                )

                json_str = extract_json_object_from_text(
                    response_str, marker="passes_quality_check"
                )

                if json_str:
                    try:
                        logger.debug(f"回退模式: 尝试解析JSON对象")
                        fallback_data = json.loads(json_str)
                        review_result = ResearchReviewDecision(
                            passes_quality_check=fallback_data.get(
                                "passes_quality_check", True
                            ),
                            has_hallucination=fallback_data.get(
                                "has_hallucination", False
                            ),
                            is_sufficient=fallback_data.get("is_sufficient", True),
                            confidence_score=fallback_data.get("confidence_score", 0.8),
                            feedback=fallback_data.get(
                                "feedback", "Review completed via fallback parsing"
                            ),
                            specific_issues=fallback_data.get("specific_issues", []),
                        )
                        logger.info("回退模式: 成功解析审查结果")

                        if (
                            review_result.passes_quality_check
                            and review_result.confidence_score >= 0.7
                        ):
                            emit_researcher_trace(
                                researcher_id,
                                role,
                                "review_result",
                                status="pass_fallback",
                                confidence=review_result.confidence_score,
                                review_count=review_count + 1,
                            )
                            return Command(
                                goto="compress_research",
                                update={
                                    "last_review_decision": "pass",
                                    "review_count": review_count + 1,
                                    "in_repair_mode": False,
                                },
                            )
                        else:
                            emit_researcher_trace(
                                researcher_id,
                                role,
                                "review_result",
                                status="fail_fallback",
                                confidence=review_result.confidence_score,
                                review_count=review_count + 1,
                            )
                            return handle_review_failure(review_result)
                    except json.JSONDecodeError as json_e:
                        logger.warning(f"回退模式: JSON对象解析失败: {json_e}")
                else:
                    logger.warning("回退模式: 未找到有效JSON对象")
            else:
                logger.warning(f"回退模式: 未处理的响应类型 {type(fallback_response)}")

        except Exception as fallback_e:
            logger.exception(f"回退模式执行失败: {fallback_e}")
            logger.debug(f"回退模式异常类型: {type(fallback_e)}")

        logger.info("审查失败，进入压缩阶段")
        emit_researcher_trace(
            researcher_id,
            role,
            "review_result",
            status="error",
            review_count=review_count + 1,
        )
        return Command(
            goto="compress_research",
            update={
                "last_review_decision": "fail",
                "review_feedback": "审查失败，进入压缩阶段",
                "review_count": review_count + 1,
                "in_repair_mode": False,
            },
        )


async def compress_research(state: ResearcherState, config: RunnableConfig):
    """压缩和综合研究发现，生成简洁、结构化的摘要。

    此函数获取研究员工作的所有研究发现、工具输出和AI消息，
    并将它们提炼成一个清晰、全面的摘要，同时保留所有重要信息和发现。

    Args:
        state: 包含累积研究消息的当前研究员状态
        config: 运行时配置，包含压缩模型设置

    Returns:
        dict: 包含压缩研究摘要和原始笔记的字典
    """

    set_trace_task_id_from_config(config)

    logger.info("=== 进入子节点: compress_research ===")
    researcher_id = state.get("researcher_id", "N/A")
    role = state.get("role", "general")
    emit_researcher_trace(
        researcher_id,
        role,
        "compress_start",
        last_review_decision=str(state.get("last_review_decision", "") or ""),
    )

    configurable = Configuration.from_runnable_config(config)

    def build_signal_snapshot(
        compressed_research: str,
        raw_notes: list[str],
        evidence_facts: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return observation_signal_snapshot(
            {
                "compressed_research": compressed_research,
                "raw_notes": raw_notes,
                "evidence_facts": evidence_facts,
            }
        )

    if state.get("skip_review_due_to_low_signal"):
        researcher_messages = state.get("researcher_messages", [])
        accumulated_raw_notes = state.get("raw_notes", []) or []
        raw_notes_snapshot = "\n\n".join(
            str(item or "").strip() for item in accumulated_raw_notes if str(item or "").strip()
        )
        if not raw_notes_snapshot:
            raw_notes_snapshot = "\n".join(
                [
                    str(message.content)
                    for message in filter_messages(
                        researcher_messages, include_types=["tool", "ai", "system"]
                    )
                ]
            )
        compressed_content = build_low_signal_research_summary(
            state.get("research_topic", ""),
            raw_notes_snapshot,
            role=role,
        )
        emit_researcher_trace(
            researcher_id,
            role,
            "compress_end",
            status="low_signal_fast_path",
            summary_length=len(compressed_content),
            evidence_fact_count=0,
        )
        return {
            "compressed_research": compressed_content,
            "raw_notes": [raw_notes_snapshot] if raw_notes_snapshot else [],
            "evidence_facts": [],
            "signal_snapshot": build_signal_snapshot(
                compressed_content,
                [raw_notes_snapshot] if raw_notes_snapshot else [],
                [],
            ),
        }

    if (
        state.get("last_review_decision") == "fail"
        and not configurable.preserve_failed_research
    ):
        review_feedback = str(state.get("review_feedback", "")).strip()
        placeholder = "未获取到有效研究内容。"
        if review_feedback:
            placeholder = f"{placeholder}审查未通过：{review_feedback}"
        logger.warning("审查未通过且未保留失败内容，返回占位结果")
        emit_researcher_trace(
            researcher_id,
            role,
            "compress_end",
            status="placeholder",
            summary_length=len(placeholder),
        )
        return {
            "compressed_research": placeholder,
            "raw_notes": [],
            "evidence_facts": [],
            "signal_snapshot": build_signal_snapshot(placeholder, [], []),
        }

    synthesizer_model = configurable_model.with_config(
        {
            "model": configurable.compression_model,
            "max_tokens": configurable.compression_model_max_tokens,
            "api_key": get_api_key_for_model(configurable.compression_model, config),
            "tags": ["langsmith:nostream"],
            "temperature": 0.1,
            "top_p": 1,
        }
    )

    researcher_messages = state.get("researcher_messages", [])

    researcher_messages.append(
        HumanMessage(content=compress_research_simple_human_message)
    )

    def split_text_by_tokens(
        text: str, max_tokens: int, model_name: str
    ) -> list[str]:
        paragraphs = [p for p in text.split("\n\n") if p.strip()]
        chunks = []
        current_parts = []
        current_tokens = 0
        for paragraph in paragraphs:
            paragraph_tokens = count_tokens(paragraph, model_name)
            if paragraph_tokens > max_tokens:
                paragraph_parts = split_content_by_tokens(
                    paragraph, max_tokens, model_name
                )
            else:
                paragraph_parts = [paragraph]
            for part in paragraph_parts:
                part_tokens = count_tokens(part, model_name)
                if current_parts and current_tokens + part_tokens > max_tokens:
                    chunks.append("\n\n".join(current_parts))
                    current_parts = [part]
                    current_tokens = part_tokens
                    continue
                current_parts.append(part)
                current_tokens += part_tokens
        if current_parts:
            chunks.append("\n\n".join(current_parts))
        return chunks or [text]

    def format_source_link(source: str) -> str:
        if not source:
            return ""
        if source.startswith("http"):
            return f"[{source}]({source})"
        return source

    def build_evidence_context(
        facts: list[dict], model_name: str, max_tokens: int
    ) -> Optional[HumanMessage]:
        if not facts:
            return None
        lines = []
        for fact in facts:
            claim = str(fact.get("claim", "")).strip()
            if not claim:
                continue
            source = str(fact.get("source", "")).strip()
            citation = format_source_link(source)
            line = f"- {claim} {citation}".strip()
            lines.append(line)
        if not lines:
            return None
        context_text = (
            "以下是从原始记录抽取的事实清单，仅用于检查是否遗漏（不新增信息）：\n"
            + "\n".join(lines)
        )
        if count_tokens(context_text, model_name) > max_tokens:
            context_text = truncate_content_by_tokens_preserving_urls(
                context_text, max_tokens, model_name
            )
            context_text = context_text.rstrip() + "\n\n（仅展示部分事实清单）"
        return HumanMessage(content=context_text)

    async def extract_local_evidence(raw_text: str) -> list[dict]:
        if not raw_text.strip():
            return []
        raw_notes_tokens = count_tokens(raw_text, configurable.compression_model)
        max_chunks = compute_local_evidence_chunk_limit(raw_notes_tokens)
        if max_chunks <= 0:
            logger.info(
                "压缩阶段跳过局部证据抽取: raw_notes_tokens=%s 超出快速预算",
                raw_notes_tokens,
            )
            return []
        model_name = configurable.evidence_synthesis_model
        fact_max_tokens = min(
            configurable.evidence_synthesis_model_max_tokens,
            configurable.evidence_synthesis_fact_max_tokens,
        )
        fallback_fact_max_tokens = max(256, fact_max_tokens // 2)
        main_max_facts = compute_compact_fact_limit(
            configurable.evidence_synthesis_max_facts_per_chunk,
            fact_max_tokens,
        )
        fallback_max_facts = compute_compact_fact_limit(
            configurable.evidence_synthesis_max_facts_per_chunk,
            fallback_fact_max_tokens,
        )
        model_config = {
            "model": configurable.evidence_synthesis_model,
            "api_key": get_api_key_for_model(configurable.evidence_synthesis_model, config),
            "tags": ["langsmith:nostream"],
            "temperature": 0.1,
            "top_p": 1,
        }
        fact_model = (
            configurable_model.with_structured_output(EvidenceFactBatch)
            .with_retry(stop_after_attempt=configurable.max_structured_output_retries)
            .with_config({**model_config, "max_tokens": fact_max_tokens})
        )
        fallback_fact_model = (
            configurable_model.with_structured_output(EvidenceFactBatch)
            .with_retry(stop_after_attempt=configurable.max_structured_output_retries)
            .with_config({**model_config, "max_tokens": fallback_fact_max_tokens})
        )
        fact_raw_model = configurable_model.with_config(
            {**model_config, "max_tokens": fact_max_tokens}
        )
        fallback_fact_raw_model = configurable_model.with_config(
            {**model_config, "max_tokens": fallback_fact_max_tokens}
        )
        max_chunk_tokens = compute_fact_extraction_chunk_budget(
            configurable.evidence_synthesis_chunk_tokens,
            model_name,
            fact_max_tokens,
        )
        max_chunk_tokens = min(max_chunk_tokens, 1800)
        min_chunk_tokens = 600
        extraction_timeout_seconds = min(
            configurable.evidence_synthesis_timeout_seconds,
            max(20, configurable.compression_timeout_seconds // 2 or 20),
        )
        cleaned_raw_text = sanitize_text_for_evidence_extraction(raw_text) or raw_text
        raw_chunks = split_text_by_tokens(
            cleaned_raw_text, max_chunk_tokens, model_name
        )
        researcher_tag = state.get("researcher_id", "") or "R0"
        evidence = []

        class EvidenceExtractionNeedsSplitError(Exception):
            """Raised when a chunk should be retried with smaller slices."""

        def normalize_fact_entries(
            fact_items: list[object], chunk_id: str, max_items: int
        ) -> list[dict]:
            facts: list[dict] = []
            for fact_idx, fact in enumerate(fact_items[:max_items], start=1):
                if isinstance(fact, dict):
                    if not fact.get("fact_id"):
                        fact["fact_id"] = f"F{chunk_id}-{fact_idx:03d}"
                    facts.append(fact)
                    continue
                if not getattr(fact, "fact_id", None):
                    fact.fact_id = f"F{chunk_id}-{fact_idx:03d}"
                facts.append(fact.model_dump())
            return facts

        def parse_fact_response(
            raw_content: str, chunk_id: str, max_items: int
        ) -> list[dict]:
            json_str = extract_json_object_from_text(raw_content, marker="facts")
            if json_str:
                data = load_json_relaxed(json_str)
                if isinstance(data, dict):
                    fact_items = data.get("facts", [])
                    if isinstance(fact_items, list):
                        return normalize_fact_entries(fact_items, chunk_id, max_items)
            partial_items = extract_partial_array_objects(
                raw_content,
                field_name="facts",
                max_items=max_items,
            )
            if partial_items:
                return normalize_fact_entries(partial_items, chunk_id, max_items)
            return []

        async def run_fact_extraction(
            chunk_text: str,
            chunk_id: str,
            model: object,
            raw_model: object,
            log_label: str,
            max_facts_for_call: int,
            max_retries: int,
        ) -> list[dict]:
            prompt = evidence_fact_extraction_prompt.format(
                chunk_id=chunk_id,
                date=get_today_str(),
                raw_notes=chunk_text,
                max_facts=max_facts_for_call,
            )
            try:
                response = await invoke_with_timeout_and_retries(
                    lambda: model.ainvoke([HumanMessage(content=prompt)]),
                    timeout_seconds=extraction_timeout_seconds,
                    max_retries=max_retries,
                    log_label=log_label,
                )
                return normalize_fact_entries(
                    response.facts, chunk_id, max_facts_for_call
                )
            except Exception as e:
                logger.warning(f"{log_label} 结构化解析失败，回退解析: {e}")
                should_split = is_output_length_error(e)
                try:
                    fallback_response = await invoke_with_timeout_and_retries(
                        lambda: raw_model.ainvoke([HumanMessage(content=prompt)]),
                        timeout_seconds=extraction_timeout_seconds,
                        max_retries=max_retries,
                        log_label=f"{log_label}-fallback",
                    )
                    raw_content = (
                        fallback_response
                        if isinstance(fallback_response, str)
                        else str(getattr(fallback_response, "content", ""))
                    )
                    parsed = parse_fact_response(
                        raw_content, chunk_id, max_facts_for_call
                    )
                    if parsed:
                        return parsed
                    logger.warning(f"{log_label} 回退解析失败，未找到有效JSON")
                    should_split = True
                except Exception as fallback_error:
                    should_split = should_split or is_output_length_error(
                        fallback_error
                    ) or is_transient_model_error(fallback_error)
                    if should_split:
                        logger.warning(
                            f"{log_label} 回退解析暂时失败，准备降级分块: "
                            f"{fallback_error}"
                        )
                    else:
                        logger.exception(
                            f"{log_label} 回退解析失败: {fallback_error}"
                        )
                if should_split:
                    raise EvidenceExtractionNeedsSplitError(log_label)
                return []

        async def extract_chunk_with_backoff(
            chunk_text: str,
            chunk_id: str,
            chunk_budget: int,
            use_fallback_models: bool = False,
            split_depth: int = 0,
        ) -> list[dict]:
            log_label = f"局部证据抽取[{chunk_id}]"
            model = fallback_fact_model if use_fallback_models else fact_model
            raw_model = (
                fallback_fact_raw_model if use_fallback_models else fact_raw_model
            )
            max_facts_for_call = (
                fallback_max_facts if use_fallback_models else main_max_facts
            )
            max_retries = 0
            try:
                return await run_fact_extraction(
                    chunk_text,
                    chunk_id,
                    model,
                    raw_model,
                    log_label,
                    max_facts_for_call,
                    max_retries,
                )
            except asyncio.TimeoutError:
                split_reason = "超时"
            except EvidenceExtractionNeedsSplitError:
                split_reason = "解析失败"

            if split_depth >= 1:
                logger.warning(f"{log_label} {split_reason}，达到快速失败拆分上限")
                return []

            current_tokens = count_tokens(chunk_text, model_name)
            next_budget = max(min_chunk_tokens, min(chunk_budget // 2, current_tokens // 2))
            if current_tokens <= min_chunk_tokens or next_budget >= current_tokens:
                logger.warning(f"{log_label} {split_reason}，已降至最小分块仍失败")
                return []

            sub_chunks = split_text_by_tokens(chunk_text, next_budget, model_name)
            if len(sub_chunks) <= 1:
                logger.warning(f"{log_label} {split_reason}，无法继续拆分")
                return []

            logger.warning(
                f"{log_label} {split_reason}，启用降级分块 ({len(sub_chunks)} 段)"
            )
            facts: list[dict] = []
            for sub_idx, sub_chunk in enumerate(sub_chunks, start=1):
                sub_id = f"{chunk_id}.{sub_idx}"
                try:
                    facts.extend(
                        await extract_chunk_with_backoff(
                            sub_chunk,
                            sub_id,
                            next_budget,
                            use_fallback_models=True,
                            split_depth=split_depth + 1,
                        )
                    )
                except Exception as e:
                    logger.exception(f"局部证据抽取失败（Chunk {sub_id}）: {e}")
                    continue
            return facts

        selected_chunk_indexes = select_representative_chunk_indexes(
            len(raw_chunks),
            max_chunks,
        )
        if len(selected_chunk_indexes) < len(raw_chunks):
            logger.info(
                "压缩阶段局部证据抽取启用代表性采样: total_chunks=%s sampled=%s",
                len(raw_chunks),
                len(selected_chunk_indexes),
            )

        for chunk_index in selected_chunk_indexes:
            chunk = raw_chunks[chunk_index]
            chunk_id = f"{researcher_tag}-{chunk_index + 1}"
            try:
                evidence.extend(
                    await extract_chunk_with_backoff(
                        chunk,
                        chunk_id,
                        max_chunk_tokens,
                    )
                )
            except Exception as e:
                logger.exception(f"局部证据抽取失败（Chunk {chunk_id}）: {e}")
                continue
        return evidence

    def build_raw_notes_snapshot(
        current_messages: list[SystemMessage],
    ) -> str:
        accumulated_raw_notes = [
            str(item or "").strip()
            for item in (state.get("raw_notes", []) or [])
            if str(item or "").strip()
        ]
        if accumulated_raw_notes:
            return "\n\n".join(accumulated_raw_notes)
        return "\n".join(
            [
                str(message.content)
                for message in filter_messages(
                    current_messages, include_types=["tool", "ai"]
                )
            ]
        )

    async def prepare_compression_inputs(
        current_messages: list[SystemMessage],
    ) -> tuple[str, list[dict], Optional[HumanMessage]]:
        raw_notes_snapshot = build_raw_notes_snapshot(current_messages)
        evidence_facts: list[dict] = []
        evidence_context_message: Optional[HumanMessage] = None
        if not raw_notes_snapshot.strip():
            return raw_notes_snapshot, evidence_facts, evidence_context_message
        try:
            local_evidence_timeout = min(
                45,
                max(15, configurable.compression_timeout_seconds // 2 or 15),
            )
            evidence_facts = await asyncio.wait_for(
                extract_local_evidence(raw_notes_snapshot),
                timeout=local_evidence_timeout,
            )
            input_limit = get_model_input_token_limit(configurable.compression_model) or 0
            context_limit = get_model_token_limit(configurable.compression_model) or 0
            model_limit = input_limit or context_limit
            max_context_tokens = 4000
            if model_limit:
                target_tokens = int(model_limit * 0.05)
                max_context_tokens = max(500, min(20000, target_tokens))
            evidence_context_message = build_evidence_context(
                evidence_facts, configurable.compression_model, max_context_tokens
            )
        except asyncio.TimeoutError:
            logger.warning("局部证据抽取超过快速预算，直接跳过")
        except Exception as e:
            logger.exception(f"局部证据抽取失败: {e}")
        return raw_notes_snapshot, evidence_facts, evidence_context_message

    async def run_map_compression(
        chunk_text: str, chunk_id: int, total_chunks: int
    ) -> str:
        map_prompt = compress_research_map_system_prompt.format(
            date=get_today_str()
        )
        map_human = compress_research_map_human_message.format(
            chunk_id=chunk_id,
            total_chunks=total_chunks,
            raw_notes=chunk_text,
        )
        messages = [SystemMessage(content=map_prompt)]
        if evidence_context_message:
            messages.append(evidence_context_message)
        messages.append(HumanMessage(content=map_human))
        response = await invoke_with_timeout_and_retries(
            lambda: synthesizer_model.ainvoke(messages),
            timeout_seconds=configurable.compression_timeout_seconds,
            max_retries=configurable.llm_request_timeout_retries,
            log_label=f"map压缩[{chunk_id}/{total_chunks}]",
        )
        return str(getattr(response, "content", response))

    async def run_reduce_compression(
        summaries: list[str], batch_id: int, total_batches: int
    ) -> str:
        reduce_prompt = compress_research_reduce_system_prompt.format(
            date=get_today_str()
        )
        reduce_human = compress_research_reduce_human_message.format(
            batch_id=batch_id,
            total_batches=total_batches,
            summaries="\n\n".join(summaries),
        )
        messages = [SystemMessage(content=reduce_prompt)]
        messages.append(HumanMessage(content=reduce_human))
        response = await invoke_with_timeout_and_retries(
            lambda: synthesizer_model.ainvoke(messages),
            timeout_seconds=configurable.compression_timeout_seconds,
            max_retries=configurable.llm_request_timeout_retries,
            log_label=f"reduce合并[{batch_id}/{total_batches}]",
        )
        return str(getattr(response, "content", response))

    synthesis_attempts = 0
    max_attempts = 2
    last_raw_notes_snapshot = ""
    last_evidence_facts: list[dict] = []
    prepared_inputs_cache: Optional[
        tuple[str, list[dict], Optional[HumanMessage]]
    ] = None

    while synthesis_attempts < max_attempts:
        try:
            logger.debug(f"尝试压缩研究内容 (Attempt {synthesis_attempts + 1})...")
            if prepared_inputs_cache is None:
                prepared_inputs_cache = await prepare_compression_inputs(
                    researcher_messages
                )
            (
                raw_notes_snapshot,
                evidence_facts,
                evidence_context_message,
            ) = prepared_inputs_cache
            last_raw_notes_snapshot = raw_notes_snapshot
            last_evidence_facts = evidence_facts
            input_limit = get_model_input_token_limit(configurable.compression_model)
            context_limit = get_model_token_limit(configurable.compression_model)
            model_limit = input_limit or context_limit
            threshold_tokens = compute_map_reduce_threshold(
                configurable.compression_map_reduce_threshold_tokens,
                model_limit,
            )
            raw_notes_tokens = count_tokens(
                raw_notes_snapshot, configurable.compression_model
            )
            logger.info(
                "压缩阶段token统计: raw_notes_tokens=%s, map_reduce_threshold=%s",
                raw_notes_tokens,
                threshold_tokens,
            )

            use_map_reduce = (
                threshold_tokens > 0 and raw_notes_tokens > threshold_tokens
            )
            raw_notes_content = raw_notes_snapshot

            if use_map_reduce:
                chunk_limit = configurable.compression_map_reduce_chunk_tokens
                if model_limit:
                    hard_cap = max(4000, int(model_limit * 0.15))
                    chunk_limit = min(chunk_limit, hard_cap)
                overlap_ratio = max(
                    configurable.compression_map_reduce_overlap_ratio, 0.0
                )
                logger.info(
                    "压缩阶段启用Map-Reduce: chunk_tokens=%s overlap_ratio=%.2f",
                    chunk_limit,
                    overlap_ratio,
                )

                map_chunks = split_content_by_tokens_with_overlap(
                    raw_notes_snapshot,
                    chunk_limit,
                    overlap_ratio,
                    configurable.compression_model,
                )
                if not map_chunks:
                    map_chunks = [raw_notes_snapshot]

                map_summaries: list[str] = []
                for idx, chunk in enumerate(map_chunks, start=1):
                    try:
                        map_summaries.append(
                            await run_map_compression(
                                chunk, idx, len(map_chunks)
                            )
                        )
                    except Exception as e:
                        logger.exception(
                            f"Map压缩失败（Chunk {idx}）: {e}"
                        )
                        fallback_chunk = truncate_content_by_tokens_preserving_urls(
                            chunk,
                            max(1000, chunk_limit // 2),
                            configurable.compression_model,
                        )
                        map_summaries.append(fallback_chunk)

                merge_batch_size = max(
                    configurable.compression_map_reduce_merge_batch_size, 2
                )
                current_summaries = map_summaries
                pass_idx = 1
                while len(current_summaries) > 1:
                    total_batches = math.ceil(
                        len(current_summaries) / merge_batch_size
                    )
                    next_round: list[str] = []
                    for batch_idx in range(total_batches):
                        start = batch_idx * merge_batch_size
                        batch = current_summaries[
                            start : start + merge_batch_size
                        ]
                        try:
                            merged = await run_reduce_compression(
                                batch, batch_idx + 1, total_batches
                            )
                            next_round.append(merged)
                        except Exception as e:
                            logger.exception(
                                "Reduce合并失败 (Pass %s Batch %s): %s",
                                pass_idx,
                                batch_idx + 1,
                                e,
                            )
                            if merge_batch_size > 2:
                                merge_batch_size = max(2, merge_batch_size - 1)
                                logger.warning(
                                    "Reduce合并失败，降低批次大小至 %s",
                                    merge_batch_size,
                                )
                            fallback_batch = "\n\n".join(batch)
                            fallback_batch = truncate_content_by_tokens_preserving_urls(
                                fallback_batch,
                                max(2000, chunk_limit // 2),
                                configurable.compression_model,
                            )
                            next_round.append(fallback_batch)
                    current_summaries = next_round
                    pass_idx += 1
                compressed_content = current_summaries[0] if current_summaries else ""
            else:
                compression_prompt = compress_research_system_prompt.format(
                    date=get_today_str()
                )
                messages = [SystemMessage(content=compression_prompt)]
                if evidence_context_message:
                    messages.append(evidence_context_message)
                messages += researcher_messages

                response = await asyncio.wait_for(
                    synthesizer_model.ainvoke(messages),
                    timeout=configurable.compression_timeout_seconds,
                )
                compressed_content = str(response.content)

            logger.info(
                f"压缩成功，生成摘要长度: {len(str(compressed_content))}"
            )

            urls = extract_urls_from_text(raw_notes_snapshot)
            logger.info(f"压缩阶段URL统计: raw_notes_urls={len(urls)}")
            if urls:
                missing_urls = [url for url in urls if url not in compressed_content]
                if missing_urls:
                    logger.info(
                        f"压缩阶段补齐Sources: missing_urls={len(missing_urls)}"
                    )
                    if (
                        "### Sources" not in compressed_content
                        and "### 来源" not in compressed_content
                        and "Sources" not in compressed_content
                    ):
                        compressed_content += "\n\n### Sources\n"
                    else:
                        compressed_content += "\n"
                    for url in missing_urls:
                        compressed_content += f"- [{url}]({url})\n"

            scorecard_text = build_professional_quality_block(
                compressed_content,
                evidence_facts,
                urls,
            )
            logger.info("压缩阶段质量诊断:\n%s", scorecard_text)
            emit_researcher_trace(
                researcher_id,
                role,
                "compress_end",
                status="ok",
                summary_length=len(str(compressed_content)),
                evidence_fact_count=len(evidence_facts),
            )

            return {
                "compressed_research": compressed_content,
                "raw_notes": [raw_notes_content],
                "evidence_facts": evidence_facts,
                "signal_snapshot": build_signal_snapshot(
                    compressed_content,
                    [raw_notes_content],
                    evidence_facts,
                ),
            }

        except asyncio.TimeoutError:
            synthesis_attempts += 1
            logger.warning(
                f"压缩超时（{configurable.compression_timeout_seconds}秒），正在重试..."
            )
            continue
        except Exception as e:
            synthesis_attempts += 1
            logger.warning(f"压缩失败: {e}. Retrying...")
            if is_token_limit_exceeded(e, configurable.compression_model):
                researcher_messages = remove_up_to_last_ai_message(researcher_messages)
                prepared_inputs_cache = None
                continue
            continue

    logger.warning("压缩研究内容未能在预算内完成，回退到短摘要与精简来源线索。")
    raw_notes_content = last_raw_notes_snapshot or "\n".join(
        [
            str(item or "").strip()
            for item in (state.get("raw_notes", []) or [])
            if str(item or "").strip()
        ]
    )
    if not raw_notes_content:
        raw_notes_content = "\n".join(
            [
                str(message.content)
                for message in filter_messages(
                    researcher_messages, include_types=["tool", "ai"]
                )
            ]
        )

    fallback_summary = build_low_signal_research_summary(
        state.get("research_topic", ""),
        raw_notes_content,
        role=role,
    )
    if not str(fallback_summary or "").strip():
        fallback_summary = "未能完成结构化压缩，以下保留原始研究线索供后续整合。"

    compact_handoff = build_compact_timeout_handoff(
        state.get("research_topic", ""),
        raw_notes_content,
        role=role,
    )
    compact_handoff = truncate_content_by_tokens_preserving_urls(
        compact_handoff or fallback_summary,
        max_tokens=700,
        model_name=configurable.compression_model,
    )

    emit_researcher_trace(
        researcher_id,
        role,
        "compress_end",
        status="fallback",
        summary_length=len(str(fallback_summary)),
        evidence_fact_count=len(last_evidence_facts),
    )
    return {
        "compressed_research": fallback_summary,
        "raw_notes": [compact_handoff] if compact_handoff else [],
        "evidence_facts": last_evidence_facts,
        "signal_snapshot": build_signal_snapshot(
            fallback_summary,
            [compact_handoff] if compact_handoff else [],
            last_evidence_facts,
        ),
    }


researcher_builder = StateGraph(
    ResearcherState,
    output_schema=ResearcherOutputState,
    context_schema=Configuration,
)

researcher_builder.add_node("researcher", researcher)
researcher_builder.add_node("researcher_tools", researcher_tools)
researcher_builder.add_node("review_research", review_research)
researcher_builder.add_node("compress_research", compress_research)

researcher_builder.add_edge(START, "researcher")
researcher_builder.add_edge("compress_research", END)

researcher_subgraph = researcher_builder.compile()
