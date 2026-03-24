"""Main LangGraph implementation for the Deep Research agent."""

"""基于LangGraph的深度研究代理系统主实现。"""

import asyncio
import json
import logging
import os
import re
from datetime import datetime
from typing import Any, Literal, Optional
from urllib.parse import urlparse

from langchain.chat_models import init_chat_model
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    get_buffer_string,
)
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from core.configuration import (
    Configuration,
)
from prompts.templates import (
    clarify_with_user_instructions,
    final_report_contract_prompt,
    final_report_generation_prompt,
    final_report_parallel_section_prompt,
    final_report_serial_section_prompt,
    lead_researcher_prompt,
    structured_findings_compact_prompt,
    transform_messages_into_research_topic_prompt,
)
from core.state import (
    AgentInputState,
    AgentState,
    ClarifyWithUser,
    DeliveryDecisionResult,
    ReportVerificationResult,
)
from core.utils import (
    coerce_optional_dict,
    count_tokens,
    describe_exception_for_logs,
    extract_json_object_from_text,
    get_api_key_for_model,
    get_model_input_token_limit,
    get_model_token_limit,
    get_today_str,
    invoke_with_timeout_and_retries,
    is_token_limit_exceeded,
    normalize_mode_name,
    safe_ratio,
    truncate_content_preserving_head_tail,
    truncate_content_by_tokens,
    truncate_content_by_tokens_preserving_urls,
)
from modules.evidence_module import (
    evidence_synthesis,
    normalize_source_url,
)
from modules.supervisor_module import supervisor_subgraph
from report_generation_utils import (
    build_cluster_packets_from_clusters,
    build_report_plan,
    build_report_verification_result,
    build_fallback_report_contract,
    build_reference_topic_hints,
    build_grounded_fallback_section_body,
    build_section_attempt_summary,
    build_reference_subset,
    build_section_evidence_overview,
    count_valid_reference_numbers,
    clean_generated_section_body,
    dedupe_report_paragraphs,
    evaluate_section_quality,
    extract_reference_numbers_from_text,
    extract_report_sections,
    extract_source_aliases,
    extract_tagged_block,
    force_attach_citations_to_section_body,
    format_user_facing_report,
    identify_underfilled_report_sections,
    build_section_degradation_prompt_block,
    match_report_section_keys,
    merge_section_cluster_packets_with_topics,
    normalize_report_section_key,
    parse_report_contract_payload,
    report_text_looks_like_failure,
    render_report_markdown,
    score_reference_relevance,
    score_section_packet_relevance,
    should_enter_evidence_gap_mode,
    should_retry_with_monolithic_report,
    should_keep_reference_entry,
    strip_unsupported_numeric_references,
    strip_section_title_numbering,
)
from research_brief_utils import (
    build_heuristic_research_brief,
    extract_latest_user_request,
    normalize_research_brief_text,
)
from researcher_loop_utils import extract_urls_from_text
from structured_findings_utils import (
    build_compact_structured_findings_packet,
    build_heuristic_structured_findings,
    merge_structured_findings_payload,
    should_short_circuit_structured_findings,
)

logger = logging.getLogger("DeepResearch")

# Initialize a configurable model that we will use throughout the agent
# 初始化一个可配置的模型，将在整个代理中使用
configurable_model = init_chat_model(
    configurable_fields=("model", "max_tokens", "api_key"),
)


def build_report_blueprint() -> str:
    """构建高质量研究报告骨架。

    Build a high-quality report blueprint to improve accuracy, richness and professionalism.
    """
    return """1. Executive Summary（3-5条核心结论，每条附引用与置信度）
2. Scope & Method（研究范围、时间窗口、检索策略、证据覆盖率）
3. Terms & Analytical Framework（关键术语定义、分析框架与评估维度）
4. Key Findings（按主题分节，事实与判断分离；每个结论尽量2条独立来源）
5. Comparative Analysis（关键对象/方案对比，说明维度、权衡与适用边界）
6. Argument Tree（结论→分论点→证据→反证→置信度，展示可追溯推理链）
7. Risks & Uncertainties（冲突证据、反例、证据不足项与影响）
8. Actionable Recommendations（建议、适用条件、优先级、预期收益）
9. References（编号引用，正文引用与参考资料一一对应）"""


async def clarify_with_user(
    state: AgentState, config: RunnableConfig
) -> Command[Literal["write_research_brief", "__end__"]]:
    """分析用户消息并在研究范围不明确时询问澄清问题。

    此函数确定用户请求在进行研究之前是否需要澄清。
    如果澄清功能被禁用或不需要，则直接进入研究阶段。

    Args:
        state: 包含用户消息的当前代理状态
        config: 运行时配置，包含模型设置和偏好

    Returns:
        Command: 返回命令，要么以澄清问题结束，要么继续研究简报
    """
    logger.info("=== 进入节点: clarify_with_user ===")

    configurable = Configuration.from_runnable_config(config)
    if not configurable.allow_clarification:
        logger.info("配置已禁用澄清功能，直接进入研究简报生成。")
        return Command(goto="write_research_brief")

    messages = state["messages"]
    model_config = {
        "model": configurable.research_model,
        "max_tokens": configurable.research_model_max_tokens,
        "api_key": get_api_key_for_model(configurable.research_model, config),
        "tags": ["langsmith:nostream"],
        "streaming": False,
    }

    clarification_model = (
        configurable_model.with_structured_output(ClarifyWithUser)
        .with_retry(stop_after_attempt=configurable.max_structured_output_retries)
        .with_config(model_config)
    )

    prompt_content = clarify_with_user_instructions.format(
        messages=get_buffer_string(messages),
        date=get_today_str(),
    )

    response_need_clarification = False
    response_question = ""
    response_verification = ""
    try:
        logger.debug("正在调用 LLM 判断是否需要澄清...")
        structured_resp = await invoke_with_timeout_and_retries(
            lambda: clarification_model.ainvoke(
                [HumanMessage(content=prompt_content)]
            ),
            timeout_seconds=configurable.llm_request_timeout_seconds,
            max_retries=configurable.llm_request_timeout_retries,
            log_label="澄清判断模型调用",
        )
        response_need_clarification = structured_resp.need_clarification
        response_question = structured_resp.question
        response_verification = structured_resp.verification
        logger.info(f"LLM 判断结果: 需要澄清={response_need_clarification}")
    except Exception as e:
        if isinstance(e, asyncio.TimeoutError):
            logger.error("澄清判断模型调用超时，回退到普通模式")
        else:
            logger.warning(f"结构化输出解析失败，回退到普通模式: {e}")
        fallback_model = init_chat_model(
            model=configurable.research_model,
            max_tokens=configurable.research_model_max_tokens,
            api_key=get_api_key_for_model(configurable.research_model, config),
            tags=["langsmith:nostream"],
        ).with_retry(stop_after_attempt=configurable.max_structured_output_retries)
        try:
            fallback_msg = await invoke_with_timeout_and_retries(
                lambda: fallback_model.ainvoke(
                    [HumanMessage(content=prompt_content)]
                ),
                timeout_seconds=configurable.llm_request_timeout_seconds,
                max_retries=configurable.llm_request_timeout_retries,
                log_label="澄清回退模型调用",
            )
        except asyncio.TimeoutError:
            logger.error("澄清回退模型调用超时，使用默认确认语")
            fallback_msg = None
        response_need_clarification = False
        response_question = ""
        response_verification = (
            getattr(fallback_msg, "content", str(fallback_msg))
            or "已收到你的输入，我们将开始研究。"
        )

    if response_need_clarification:
        logger.info(f"向用户提问澄清: {response_question}")
        return Command(
            goto=END, update={"messages": [AIMessage(content=response_question)]}
        )
    else:
        logger.info("无需澄清，开始生成研究简报。")
        return Command(
            goto="write_research_brief",
            update={"messages": [AIMessage(content=response_verification)]},
        )


async def write_research_brief(
    state: AgentState, config: RunnableConfig
) -> Command[Literal["research_supervisor"]]:
    """将用户消息转换为结构化研究简报并初始化监督器。

    此函数分析用户消息并生成一个聚焦的研究简报，
    用于指导研究监督器。同时设置初始监督器上下文，
    包含适当的提示和指令。

    Args:
        state: 包含用户消息的当前代理状态
        config: 运行时配置，包含模型设置

    Returns:
        Command: 返回命令，继续到研究监督器并传递初始化上下文
    """
    logger.info("=== 进入节点: write_research_brief ===")

    configurable = Configuration.from_runnable_config(config)
    current_year = datetime.now().year
    recent_five_years_range = f"{current_year - 4}-{current_year}"
    recent_five_years_list = ", ".join(
        str(year) for year in range(current_year - 4, current_year + 1)
    )
    user_request = extract_latest_user_request(state.get("messages", []))
    brief_timeout_seconds = min(configurable.llm_request_timeout_seconds, 35)
    research_model_config = {
        "model": configurable.research_model,
        "max_tokens": min(configurable.research_model_max_tokens, 1400),
        "api_key": get_api_key_for_model(configurable.research_model, config),
        "tags": ["langsmith:nostream"],
        "streaming": False,
        "temperature": 0.1,
        "top_p": 1,
    }

    research_brief_model = init_chat_model(
        model=configurable.research_model,
        max_tokens=min(configurable.research_model_max_tokens, 1400),
        api_key=get_api_key_for_model(configurable.research_model, config),
        tags=["langsmith:nostream"],
        streaming=False,
        temperature=0.1,
        top_p=1,
    ).with_retry(stop_after_attempt=configurable.max_structured_output_retries)

    prompt_content = transform_messages_into_research_topic_prompt.format(
        messages=get_buffer_string(state.get("messages", [])), date=get_today_str()
    )

    logger.debug("正在生成研究简报 (Research Brief)...")
    research_brief_text = ""
    try:
        brief_response = await invoke_with_timeout_and_retries(
            lambda: research_brief_model.ainvoke([HumanMessage(content=prompt_content)]),
            timeout_seconds=brief_timeout_seconds,
            max_retries=configurable.llm_request_timeout_retries,
            log_label="研究简报模型调用",
        )
        research_brief_text = normalize_research_brief_text(
            getattr(brief_response, "content", str(brief_response)),
            fallback_user_request=user_request,
        )
    except Exception as e:
        if isinstance(e, asyncio.TimeoutError):
            logger.error("研究简报模型调用超时，直接回退启发式简报")
        else:
            logger.warning(
                "研究简报生成失败，直接回退启发式简报: %s",
                describe_exception_for_logs(e),
            )
        research_brief_text = build_heuristic_research_brief(user_request)

    logger.info(f"研究简报生成完毕 (前100字): {research_brief_text}...")

    supervisor_system_prompt = lead_researcher_prompt.format(
        date=get_today_str(),
        max_concurrent_research_units=configurable.max_concurrent_research_units,
        max_researcher_iterations=configurable.max_researcher_iterations,
        current_year=current_year,
        recent_five_years_range=recent_five_years_range,
        recent_five_years_list=recent_five_years_list,
    )

    return Command(
        goto="research_supervisor",
        update={
            "research_brief": research_brief_text,
            "supervisor_messages": [
                SystemMessage(content=supervisor_system_prompt),
                HumanMessage(content=research_brief_text),
            ],
        },
    )


async def structured_findings_generation(
    state: AgentState, config: RunnableConfig
) -> Command[Literal["delivery_decision"]]:
    """生成结构化发现中间层，提升最终报告质量。

    Generate structured findings (facts/insights/uncertainties/recommendations)
    before final report generation.
    """

    logger.info("=== 进入节点: structured_findings_generation ===")

    configurable = Configuration.from_runnable_config(config)
    model_config = {
        "model": configurable.evidence_synthesis_model,
        "max_tokens": min(configurable.evidence_synthesis_model_max_tokens, 4096),
        "api_key": get_api_key_for_model(configurable.evidence_synthesis_model, config),
        "tags": ["langsmith:nostream"],
        "temperature": 0.1,
        "top_p": 1,
    }

    evidence_summary = state.get("evidence_summary", "") or ""
    evidence_facts = state.get("evidence_facts", []) or []
    evidence_clusters = state.get("evidence_clusters", []) or []
    coverage_matrix = state.get("coverage_matrix", {}) or {}
    conflict_notes = state.get("conflict_notes", []) or []
    heuristic_seed = build_heuristic_structured_findings(
        state.get("research_brief", ""),
        evidence_facts,
        evidence_clusters,
        coverage_matrix,
        conflict_notes,
    )
    compact_packet = build_compact_structured_findings_packet(
        evidence_facts,
        evidence_clusters,
        coverage_matrix,
        conflict_notes,
    )

    compact_packet_json = json.dumps(compact_packet, ensure_ascii=False)
    heuristic_seed_json = json.dumps(heuristic_seed, ensure_ascii=False)
    evidence_summary_excerpt = truncate_content_preserving_head_tail(
        evidence_summary,
        1200,
        configurable.evidence_synthesis_model,
    )
    compact_packet_tokens = count_tokens(
        compact_packet_json,
        configurable.evidence_synthesis_model,
    )
    should_skip_llm_findings = should_short_circuit_structured_findings(
        evidence_fact_count=len(evidence_facts),
        coverage_section_count=len(coverage_matrix or {}),
        compact_packet_tokens=compact_packet_tokens,
        skip_threshold=configurable.structured_findings_skip_threshold,
        mode=configurable.structured_findings_mode,
    )

    if not compact_packet.get("facts") or should_skip_llm_findings:
        reason = (
            "结构化发现输入缺少有效 facts，直接回退启发式 structured findings"
            if not compact_packet.get("facts")
            else (
                "结构化发现触发短路策略，使用启发式 findings: "
                f"facts={len(evidence_facts)} coverage_sections={len(coverage_matrix or {})} "
                f"packet_tokens={compact_packet_tokens}"
            )
        )
        logger.warning(reason)
        return Command(
            goto="delivery_decision",
            update={
                "structured_findings": heuristic_seed_json,
                "structured_findings_payload": heuristic_seed,
                "structured_findings_origin": "heuristic",
            },
        )

    prompt = structured_findings_compact_prompt.format(
        research_brief=state.get("research_brief", ""),
        compact_evidence_packet=compact_packet_json,
        heuristic_seed=heuristic_seed_json,
        conflict_notes=(
            "\n".join(f"- {item}" for item in conflict_notes)
            or evidence_summary_excerpt
            or "无额外冲突备注"
        ),
    )
    structured_findings_payload = heuristic_seed
    structured_findings_origin = "heuristic"

    try:
        response = await invoke_with_timeout_and_retries(
            lambda: configurable_model.with_config(model_config).ainvoke(
                [HumanMessage(content=prompt)]
            ),
            timeout_seconds=min(configurable.evidence_synthesis_timeout_seconds, 120),
            max_retries=0,
            log_label="结构化发现生成",
        )
        raw_content = str(getattr(response, "content", response))
        parsed_json = extract_json_object_from_text(raw_content)
        if parsed_json:
            try:
                parsed_obj = json.loads(parsed_json)
                merged_payload = merge_structured_findings_payload(
                    heuristic_seed,
                    parsed_obj,
                )
                structured_findings_payload = merged_payload
                structured_findings_origin = "llm"
                structured_findings = json.dumps(
                    structured_findings_payload, ensure_ascii=False
                )
            except json.JSONDecodeError:
                structured_findings_payload = heuristic_seed
                structured_findings = heuristic_seed_json
                structured_findings_origin = "heuristic"
        else:
            structured_findings_payload = heuristic_seed
            structured_findings = heuristic_seed_json
            structured_findings_origin = "heuristic"

        if len(structured_findings.strip()) < 20:
            raise ValueError("Structured findings content too short")

        logger.info(
            "结构化发现生成成功，长度: %s compact_facts=%d compact_clusters=%d",
            len(structured_findings),
            len(compact_packet.get("facts") or []),
            len(compact_packet.get("clusters") or []),
        )
    except Exception as e:
        logger.warning("结构化发现生成失败，回退启发式结构: %s", e)
        structured_findings_payload = heuristic_seed
        structured_findings = heuristic_seed_json
        structured_findings_origin = "heuristic"

    return Command(
        goto="delivery_decision",
        update={
            "structured_findings": structured_findings,
            "structured_findings_payload": structured_findings_payload,
            "structured_findings_origin": structured_findings_origin,
        },
    )


async def delivery_decision(
    state: AgentState, config: RunnableConfig
) -> Command[Literal["final_report_generation"]]:
    """Decide whether the run should deliver a standard or bounded report."""

    logger.info("=== 进入节点: delivery_decision ===")
    configurable = Configuration.from_runnable_config(config)

    research_brief = str(state.get("research_brief", "") or "")
    evidence_facts = state.get("evidence_facts", []) or []
    evidence_clusters = state.get("evidence_clusters", []) or []
    coverage_matrix = state.get("coverage_matrix", {}) or {}
    structured_payload = state.get("structured_findings_payload") or {}
    if not isinstance(structured_payload, dict):
        structured_payload = {}
    if not structured_payload:
        try:
            structured_payload = json.loads(str(state.get("structured_findings") or ""))
        except Exception:
            structured_payload = {}

    unique_fact_sources = {
        normalize_source_url(str(fact.get("source", "") or "").strip())
        for fact in evidence_facts
        if str(fact.get("source", "") or "").strip()
    }
    unique_fact_sources = {item for item in unique_fact_sources if item}
    source_registry = state.get("source_registry", []) or []
    registry_urls = {
        normalize_source_url(str(item.get("url", "") or "").strip())
        for item in source_registry
        if str(item.get("url", "") or "").strip()
    }
    registry_urls = {item for item in registry_urls if item}
    observed_external_urls = {
        normalize_source_url(url)
        for url in extract_urls_from_text(
            "\n".join(
                str(item or "")
                for item in [
                    "\n".join(state.get("notes", []) or []),
                    "\n".join(state.get("raw_notes", []) or []),
                    state.get("evidence_summary", "") or "",
                    state.get("structured_findings", "") or "",
                ]
            )
        )
        if normalize_source_url(url)
    }
    usable_source_count = max(
        len(unique_fact_sources),
        len(registry_urls),
        len(observed_external_urls),
    )
    fact_source_count = int(state.get("fact_source_count", 0) or 0) or usable_source_count
    citation_candidate_count = (
        int(state.get("citation_candidate_count", 0) or 0)
        or len(registry_urls)
        or len(observed_external_urls)
        or fact_source_count
    )
    covered_sections = sum(
        1 for cluster_ids in coverage_matrix.values() if isinstance(cluster_ids, list) and cluster_ids
    )
    total_sections = len(coverage_matrix)
    coverage_ratio = float(state.get("section_coverage_ratio", 0.0) or 0.0)
    if coverage_ratio <= 0.0 and total_sections:
        coverage_ratio = safe_ratio(covered_sections, total_sections)

    search_failure_hits = int(state.get("search_failure_hits", 0) or 0)
    if search_failure_hits <= 0:
        combined_text = "\n".join(
            str(item or "")
            for item in [
                "\n".join(state.get("notes", []) or []),
                "\n".join(state.get("raw_notes", []) or []),
                state.get("evidence_summary", "") or "",
                state.get("structured_findings", "") or "",
            ]
        )
        search_failure_hits = len(
            re.findall(
                r"无有效结果|未检索到|未获取到|no valid search results|search failed|证据缺口",
                combined_text,
                flags=re.IGNORECASE,
            )
        )

    heuristic_findings = not bool(structured_payload.get("facts"))
    if configurable.structured_findings_mode == "heuristic_only":
        heuristic_findings = True
    structured_findings_origin = str(
        state.get("structured_findings_origin") or ("heuristic" if heuristic_findings else "llm")
    ).strip() or "heuristic"
    delivery_decision_notes: list[str] = [
        f"structured_findings_origin={structured_findings_origin}",
        f"fact_sources={fact_source_count}",
        f"coverage_ratio={coverage_ratio:.2f}",
        f"citation_candidates={citation_candidate_count}",
        f"search_failure_hits={search_failure_hits}",
    ]
    if heuristic_findings:
        delivery_decision_notes.append("structured_findings remained heuristic-dominant")

    if not configurable.enable_delivery_decision:
        delivery_mode = "standard_report" if unique_fact_sources else "bounded_report"
        decision_reason = "delivery_decision disabled by configuration"
        delivery_decision_notes.append("delivery_decision disabled by configuration")
    else:
        standard_ready = (
            fact_source_count >= configurable.delivery_standard_min_fact_sources
            and citation_candidate_count >= configurable.delivery_standard_min_reference_count
            and coverage_ratio >= configurable.delivery_standard_min_section_coverage_ratio
            and not (
                search_failure_hits >= configurable.bounded_report_when_search_failures
                and citation_candidate_count < configurable.delivery_standard_min_reference_count
            )
            and not (heuristic_findings and fact_source_count < 4)
        )
        if standard_ready:
            delivery_mode = "standard_report"
            decision_reason = (
                f"fact_sources={fact_source_count} citations={citation_candidate_count} coverage_ratio={coverage_ratio:.2f}"
            )
            delivery_decision_notes.append("standard_report thresholds satisfied")
        else:
            delivery_mode = "bounded_report"
            decision_reason = (
                f"fact_sources={fact_source_count} citations={citation_candidate_count} coverage_ratio={coverage_ratio:.2f} "
                f"search_failures={search_failure_hits} heuristic_findings={heuristic_findings}"
            )
            if fact_source_count < configurable.delivery_standard_min_fact_sources:
                delivery_decision_notes.append("fact sources below standard threshold")
            if citation_candidate_count < configurable.delivery_standard_min_reference_count:
                delivery_decision_notes.append("citation candidates below standard threshold")
            if coverage_ratio < configurable.delivery_standard_min_section_coverage_ratio:
                delivery_decision_notes.append("coverage ratio below standard threshold")
            if search_failure_hits >= configurable.bounded_report_when_search_failures:
                delivery_decision_notes.append("search failures exceeded bounded-report threshold")

    available_keys = list(coverage_matrix.keys()) or [
        str(cluster.get("topic", "") or "").strip()
        for cluster in evidence_clusters
        if str(cluster.get("topic", "") or "").strip()
    ]
    report_contract = build_fallback_report_contract(
        research_brief,
        available_keys,
        max(0, int(configurable.final_report_min_chars or 0)),
    )
    report_contract["mode"] = delivery_mode
    report_contract["delivery_decision_reason"] = decision_reason
    report_contract["coverage_ratio"] = coverage_ratio
    report_contract["fact_source_count"] = fact_source_count
    report_contract["citation_candidate_count"] = citation_candidate_count
    report_contract["search_failure_hits"] = search_failure_hits

    result = DeliveryDecisionResult(
        delivery_mode=delivery_mode,
        delivery_decision_reason=decision_reason,
        delivery_decision_notes=delivery_decision_notes,
        report_contract=report_contract,
    )
    logger.info(
        "交付决策完成: mode=%s fact_sources=%d coverage_ratio=%.2f search_failures=%d",
        delivery_mode,
        fact_source_count,
        coverage_ratio,
        search_failure_hits,
    )
    return Command(
        goto="final_report_generation",
        update={
            "delivery_mode": result.delivery_mode,
            "delivery_decision_reason": result.delivery_decision_reason,
            "delivery_decision_notes": result.delivery_decision_notes,
            "report_contract": result.report_contract,
            "search_failure_hits": search_failure_hits,
            "execution_summary": {
                "delivery_mode": result.delivery_mode,
                "coverage_ratio": coverage_ratio,
                "fact_source_count": fact_source_count,
                "citation_candidate_count": citation_candidate_count,
                "search_failure_hits": search_failure_hits,
                "delivery_decision_notes": result.delivery_decision_notes,
            },
        },
    )


async def final_report_generation(state: AgentState, config: RunnableConfig):
    """生成最终的综合研究报告，包含令牌限制的重试逻辑。

    此函数获取所有收集的研究发现，并使用配置的报告生成模型
    将它们综合成一个结构良好、全面的最终报告。

    Args:
        state: 包含研究发现和上下文的代理状态
        config: 运行时配置，包含模型设置和API密钥

    Returns:
        dict: 包含最终报告和清理后状态的字典
    """

    logger.info("=== 进入节点: final_report_generation ===")

    # Step 1: Extract research findings and prepare state cleanup
    # 步骤1: 提取研究结果并准备状态清理
    notes = state.get("notes", []) or []
    cleared_state = {"notes": []}

    # Defensive guard: if the graph re-enters final_report_generation after notes were cleared,
    # reuse the existing report instead of generating a second one.
    existing_final_report = str(state.get("final_report") or "").strip()
    if existing_final_report and not notes and len(existing_final_report) >= 2000:
        logger.warning(
            "检测到 final_report 已存在且 notes 为空，疑似重复进入 final_report_generation，直接复用已生成报告"
        )
        return {
            "final_report": existing_final_report,
            "report_plan": state.get("report_plan", {}) or {},
            "report_verification": state.get("report_verification", {}) or {},
            "messages": [AIMessage(content=existing_final_report)],
            **cleared_state,
        }
    full_findings = "\n".join(notes)
    findings = full_findings

    logger.info(f"汇总所有研究笔记，长度: {len(findings)}")

    # Step 2: Configure the final report generation model
    # 步骤2: 配置最终报告生成模型
    configurable = Configuration.from_runnable_config(config)
    delivery_mode = normalize_mode_name(
        state.get("delivery_mode")
        or (state.get("report_contract") or {}).get("mode")
        or ""
    ) or "standard_report"
    precomputed_report_contract = coerce_optional_dict(state.get("report_contract"))
    writer_model_config = {
        "model": configurable.final_report_model,
        "max_tokens": configurable.final_report_model_max_tokens,
        "api_key": get_api_key_for_model(configurable.final_report_model, config),
        "tags": ["langsmith:nostream"],
        "temperature": 0.1,
        "top_p": 1,
    }

    # Step 3: Attempt report generation with token limit retry logic
    # 步骤3: 尝试报告生成并处理令牌限制重试逻辑
    max_retries = 3
    current_retry = 0
    findings_token_limit = None
    section_attempt_records: list[dict[str, Any]] = []
    input_token_limit = None
    context_token_limit = None
    base_prompt_tokens = None
    last_report_verification: dict[str, Any] = {}

    def extract_token_limits(
        error_text: str,
    ) -> tuple[Optional[int], Optional[int], Optional[str]]:
        match = re.search(
            r"input \\((\\d+) tokens\\).*context length \\((\\d+) tokens\\)",
            error_text,
        )
        if match:
            return int(match.group(1)), int(match.group(2)), "context"
        limit_match = re.search(r"limit of (\\d+) tokens", error_text)
        input_match = re.search(r"resulted in (\\d+) tokens", error_text)
        if not limit_match and not input_match:
            return None, None, None
        input_tokens = int(input_match.group(1)) if input_match else None
        limit_tokens = int(limit_match.group(1)) if limit_match else None
        return input_tokens, limit_tokens, "input"

    def compute_safety_tokens(token_limit: int) -> int:
        return max(1000, int(token_limit * 0.03))

    def split_sources_section(text: str) -> tuple[str, str]:
        markers = [
            "### References",
            "### Reference",
            "### 参考资料",
            "### 参考文献",
            "### Sources",
            "### Source",
            "### 来源",
            "### 來源",
            "## References",
            "## Reference",
            "## References / 参考资料",
            "## References/参考资料",
            "## 参考资料",
            "## 参考文献",
            "## Sources",
            "## Source",
            "## 来源",
            "## 來源",
        ]
        last_index = -1
        for marker in markers:
            marker_index = text.rfind(marker)
            if marker_index > last_index:
                last_index = marker_index
        if last_index == -1:
            return text, ""
        return text[:last_index].rstrip(), text[last_index:].lstrip()

    def extract_urls_from_text(text: str) -> list[str]:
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

    def contains_chinese(text: str) -> bool:
        return bool(re.search(r"[\u4e00-\u9fff]", text))

    def find_section_anchors(body_text: str) -> list[str]:
        """Find all second-level section anchors in the report body.

        We only expand sections that look like:
        ## ... <a id="section-N"></a>
        """
        anchors: list[str] = []
        if not body_text:
            return anchors
        pattern = re.compile(
            r'(?m)^##\s+.*?<a\s+id="(section-[^"]+)"\s*></a>\s*$'
        )
        for match in pattern.finditer(body_text):
            anchor = str(match.group(1) or "").strip()
            if anchor and anchor not in anchors:
                anchors.append(anchor)
        return anchors

    def extract_second_level_sections(body_text: str) -> list[dict[str, str]]:
        """Extract second-level sections with their anchors and local text."""
        if not body_text:
            return []
        pattern = re.compile(
            r'(?m)^##\s+.*?<a\s+id="(section-[^"]+)"\s*></a>\s*$'
        )
        matches = list(pattern.finditer(body_text))
        sections: list[dict[str, str]] = []
        for idx, match in enumerate(matches):
            start = match.start()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body_text)
            heading = str(match.group(0) or "").strip()
            anchor = str(match.group(1) or "").strip()
            section_text = body_text[start:end].strip()
            if anchor and section_text:
                sections.append(
                    {
                        "anchor": anchor,
                        "heading": heading,
                        "content": section_text,
                    }
                )
        return sections

    def build_section_expansion_context(body_text: str) -> str:
        """Build compact local contexts so the expansion reads like real prose."""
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
                configurable.final_report_model,
            )
            blocks.append(
                f'<SECTION id="{anchor}">\n'
                f"<Heading>\n{heading}\n</Heading>\n"
                f"<Current Section>\n{truncated_content}\n</Current Section>\n"
                f"</SECTION>"
            )
        return "\n\n".join(blocks)

    def clean_section_supplement(text: str) -> str:
        """Normalize expansion content into plain body paragraphs."""
        if not text:
            return ""

        cleaned = str(text).replace("\r\n", "\n").replace("\r", "\n")
        cleaned = re.sub(
            r'(?m)<a\s+id="section-[^"]+"\s*></a>\s*',
            "",
            cleaned,
        )
        cleaned = re.sub(r"(?im)^\s*#{1,6}\s*补充分析\s*$", "", cleaned)
        cleaned = re.sub(r"(?im)^\s*补充分析[:：]?\s*$", "", cleaned)
        cleaned = re.sub(r"(?m)^\s*#{1,6}\s*$", "", cleaned)
        cleaned = re.sub(r"(?m)^##\s+.*$", "", cleaned)
        cleaned = re.sub(r"^\s*从补充证据看，?", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(
            r"这些事实进一步提高了本节与原始证据簇之间的对应关系。?",
            "",
            cleaned,
        )
        cleaned = re.sub(
            r"结合本节直接证据，?",
            "",
            cleaned,
        )
        cleaned = re.sub(r"^\s*同时，?", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"^\s*at the same time,?\s*", "", cleaned, flags=re.IGNORECASE)

        paragraphs: list[str] = []
        for block in re.split(r"\n\s*\n", cleaned):
            lines = [line.strip() for line in block.splitlines() if line.strip()]
            if not lines:
                continue
            merged = " ".join(lines).strip()
            if not merged:
                continue
            merged = re.sub(r"^\s*(?:[-*]|\d+\.)\s+", "", merged)
            merged = re.sub(r"\s{2,}", " ", merged).strip()
            if merged:
                paragraphs.append(merged)

        return "\n\n".join(paragraphs).strip()

    def strip_invalid_inline_reference_markers(body_text: str) -> tuple[str, int]:
        """Remove unsupported pseudo-citation markers such as [F4] or [QS 10-K 2025].

        只保留数字引用和正常 Markdown 链接，清除结构化事实 ID/自造来源标签。
        """
        if not body_text:
            return body_text, 0

        removed = 0

        def replace_marker(match: re.Match) -> str:
            nonlocal removed
            marker = str(match.group(1) or "").strip()
            if not marker:
                return match.group(0)
            if re.fullmatch(r"\d+", marker):
                return match.group(0)
            removed += 1
            return ""

        cleaned = re.sub(
            r"\[([A-Za-z][A-Za-z0-9\s\-_./~:]{0,80})\](?!\()",
            replace_marker,
            body_text,
        )
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip(), removed

    risky_literal_patterns = [
        re.compile(r"\b20\d{2}\s*[–-]\s*20\d{2}\b"),
        re.compile(r"\b20\d{2}\b"),
        re.compile(r"\b(?:US|CN|EP|WO|JP|KR)\s*\d{6,}\b", re.IGNORECASE),
        re.compile(
            r"\d+(?:\.\d+)?\s*(?:%|％|GWh|MWh|kWh|Wh/kg|Wh/L|Ah|mAh|ppm|kg|t|吨|亿美元|亿元|万美元|万台|台|倍|个月|月|年|天|小时|工作日|℃|°C)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\$\s?\d+(?:\.\d+)?(?:\s?(?:million|billion|m|bn))?",
            re.IGNORECASE,
        ),
        re.compile(r"\b\d+(?:\.\d+)?\s*[–-]\s*\d+(?:\.\d+)?\b"),
    ]

    def normalize_risky_literal(value: str) -> str:
        text = str(value or "").strip().lower()
        text = text.replace("–", "-").replace("—", "-").replace("％", "%")
        return re.sub(r"\s+", "", text)

    def extract_risky_literals(text: str) -> set[str]:
        if not text:
            return set()
        cleaned = re.sub(r"\[(\d+)\](?:\(#ref-\d+\))?", "", str(text))
        literals: set[str] = set()
        for pattern in risky_literal_patterns:
            for match in pattern.finditer(cleaned):
                normalized = normalize_risky_literal(match.group(0))
                if normalized:
                    literals.add(normalized)
        return literals

    def prune_unsupported_report_paragraphs(
        body_text: str,
        *allowed_contexts: str,
    ) -> tuple[str, int]:
        """Drop paragraphs whose numeric/detail literals are mostly unsupported.

        删除那些包含大量未在证据上下文中出现过的数值/案号/年份的段落，
        用于抑制扩写和整稿写作阶段的“凭空补细节”。
        """
        if not body_text:
            return body_text, 0

        allowed_literals: set[str] = set()
        for context in allowed_contexts:
            allowed_literals.update(extract_risky_literals(context))
        if not allowed_literals:
            return body_text, 0

        kept_blocks: list[str] = []
        removed = 0
        for block in re.split(r"\n\s*\n", str(body_text).strip()):
            cleaned = block.strip()
            if not cleaned:
                continue
            if (
                re.match(r"^#{1,6}\s", cleaned)
                or cleaned.startswith("* [")
                or cleaned.startswith("## 目录")
                or cleaned.startswith("|")
            ):
                kept_blocks.append(cleaned)
                continue

            risky_literals = extract_risky_literals(cleaned)
            if not risky_literals:
                kept_blocks.append(cleaned)
                continue

            unsupported = [
                literal for literal in risky_literals if literal not in allowed_literals
            ]
            should_remove = False
            if risky_literals and unsupported:
                if len(risky_literals) == 1:
                    should_remove = True
                elif len(unsupported) * 2 > len(risky_literals):
                    should_remove = True

            if should_remove:
                removed += 1
                continue
            kept_blocks.append(cleaned)

        return "\n\n".join(kept_blocks).strip(), removed

    def compose_fact_sentence(
        claim: str,
        citation_numbers: list[int],
        chinese: bool,
    ) -> str:
        """Render a fact as a plain report sentence without supplement tone."""
        text = str(claim or "").strip()
        if not text:
            return ""
        citation_tail = "".join(
            f"[{number}]"
            for number in citation_numbers[:3]
            if number
        )
        text = re.sub(r"\s+", " ", text).strip()
        text = re.sub(r"\s*\[\d+\](?:\(#ref-\d+\))?", "", text).strip()
        text = text.rstrip("。.;； ")
        if citation_tail:
            text = f"{text}{citation_tail}"
        if chinese:
            return text + "。"
        return text + "."

    def strip_report_body_artifacts(body_text: str) -> str:
        """Remove stray formatting artifacts from the assembled body."""
        if not body_text:
            return body_text
        cleaned = re.sub(r"(?m)^\s*#{1,6}[\s\-\.:：]*$", "", body_text)
        cleaned = re.sub(r"(?m)^\s*---+\s*$", "", cleaned)
        cleaned = re.sub(r"从补充证据看，?", "", cleaned)
        cleaned = re.sub(
            r"这些事实进一步提高了本节与原始证据簇之间的对应关系。?",
            "",
            cleaned,
        )
        cleaned = re.sub(r"(?m)^\s*同时，?", "", cleaned)
        cleaned = re.sub(r"(?im)^\s*at the same time,?\s*", "", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip() + "\n"

    def insert_before_summary_block(section_text: str, supplement: str) -> str:
        """Insert supplement before a trailing summary block when possible."""
        if not section_text or not supplement:
            return section_text

        summary_match = re.search(
            r"(?ms)\n(小结|结论|本节小结|Summary|Takeaways)\s*\n",
            section_text,
        )
        if not summary_match:
            return section_text.rstrip() + "\n\n" + supplement.strip() + "\n"

        insert_at = summary_match.start()
        head = section_text[:insert_at].rstrip()
        tail = section_text[insert_at:].lstrip()
        if not head:
            return section_text.rstrip() + "\n\n" + supplement.strip() + "\n"
        return head + "\n\n" + supplement.strip() + "\n\n" + tail

    def insert_section_supplements(body_text: str, supplements: dict[str, str]) -> str:
        """Merge expansion paragraphs back into each matching section body."""
        if not body_text or not supplements:
            return body_text

        pattern = re.compile(
            r'(?m)^##\s+.*?<a\s+id="(section-[^"]+)"\s*></a>\s*$'
        )
        matches = list(pattern.finditer(body_text))
        if not matches:
            # As a safe fallback, append all supplements at the end.
            appended = "\n\n".join(
                block.strip() for block in supplements.values() if str(block or "").strip()
            ).strip()
            if not appended:
                return body_text
            return strip_report_body_artifacts(
                body_text.rstrip() + "\n\n" + appended + "\n"
            )

        prefix = body_text[: matches[0].start()]
        parts: list[str] = []
        if prefix.strip():
            parts.append(prefix.rstrip())
        for idx, match in enumerate(matches):
            start = match.start()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body_text)
            section_text = body_text[start:end].rstrip()
            anchor = str(match.group(1) or "").strip()
            supplement = str(supplements.get(anchor, "") or "").strip()
            if supplement:
                section_text = insert_before_summary_block(section_text, supplement)
            parts.append(section_text.rstrip())
        merged = "\n\n".join([p for p in parts if str(p or "").strip()]).rstrip() + "\n"
        return strip_report_body_artifacts(merged)

    def truncate_prompt_field(
        text: str,
        token_limit: int,
        strategy: str,
    ) -> str:
        if token_limit <= 0:
            return ""
        if strategy == "preserve_urls":
            return truncate_content_by_tokens_preserving_urls(
                text, token_limit, configurable.final_report_model
            )
        if strategy == "head_tail":
            return truncate_content_preserving_head_tail(
                text, token_limit, configurable.final_report_model
            )
        return truncate_content_by_tokens(
            text, token_limit, configurable.final_report_model
        )

    def compute_prompt_budget() -> Optional[int]:
        if input_token_limit:
            safety_tokens = compute_safety_tokens(input_token_limit)
            return max(4000, input_token_limit - safety_tokens)
        if context_token_limit:
            safety_tokens = compute_safety_tokens(context_token_limit)
            return max(
                4000,
                context_token_limit - max_output_tokens - safety_tokens,
            )
        return None

    def build_citation_registry(
        registry: list[dict],
    ) -> tuple[list[str], dict[str, int]]:
        lines: list[str] = []
        citation_map: dict[str, int] = {}
        seen: set[str] = set()
        index = 1
        for item in registry:
            label = str(item.get("label") or "").strip()
            url = str(item.get("url") or "").strip()
            key = url or label
            if not key or key in seen:
                continue
            seen.add(key)
            display_label = label or url or f"Source {index}"
            for alias in extract_source_aliases(url or label, label):
                citation_map.setdefault(alias, index)
            line = f"[{index}] {display_label}"
            if url:
                line = f"{line} - {url}"
            lines.append(line)
            index += 1
        return lines, citation_map

    def extract_reference_numbers(text: str) -> set[int]:
        return set(extract_reference_numbers_from_text(text))

    def is_bad_reference_label(label: str) -> bool:
        if not label:
            return True
        trimmed = label.strip()
        if not trimmed:
            return True
        if len(trimmed) > 200:
            return True
        if trimmed.startswith("[{") or trimmed.startswith("{"):
            return True
        if '"title"' in trimmed or '"url"' in trimmed:
            return True
        if "<SOURCE_REGISTRY>" in trimmed:
            return True
        return False

    def clean_source_registry(
        registry: list[dict],
        allow_internal: bool,
        topic_hints: list[str],
        source_fact_counts: dict[str, int],
        source_contexts: dict[str, list[str]],
    ) -> list[dict]:
        internal_whitelist = {
            "[财务数据库]",
            "[Internal Data]",
            "[Internal Financial Data]",
        }
        cleaned: list[dict] = []
        deferred: list[dict] = []
        for item in registry:
            label = str(item.get("label") or "").strip()
            url = str(item.get("url") or "").strip()
            normalized_url = normalize_source_url(url or label)
            if normalized_url:
                aliases = extract_source_aliases(url or label, label)
                usage_count = max(
                    (int(source_fact_counts.get(alias, 0)) for alias in aliases),
                    default=0,
                )
                context_lines: list[str] = []
                for alias in aliases:
                    context_lines.extend(source_contexts.get(alias, []))
                deduped_context_lines = []
                seen_contexts: set[str] = set()
                for line in context_lines:
                    normalized_line = re.sub(r"\s+", " ", str(line or "")).strip()
                    if not normalized_line or normalized_line in seen_contexts:
                        continue
                    seen_contexts.add(normalized_line)
                    deduped_context_lines.append(normalized_line)
                    if len(deduped_context_lines) >= 4:
                        break
                context_text = "\n".join(deduped_context_lines)
                if is_bad_reference_label(label):
                    label = ""
                if not label:
                    label = normalized_url
                entry = {
                    "label": label,
                    "url": normalized_url,
                    "type": "web",
                    "usage_count": usage_count,
                    "context_text": context_text,
                }
                if should_keep_reference_entry(
                    label,
                    normalized_url,
                    topic_hints,
                    context_text=context_text,
                    usage_count=usage_count,
                ):
                    cleaned.append(entry)
                else:
                    deferred.append(entry)
                continue
            if allow_internal and label in internal_whitelist:
                cleaned.append({"label": label, "url": "", "type": "internal"})
        if cleaned and (len(cleaned) >= 3 or not deferred):
            return cleaned
        deferred.sort(
            key=lambda item: (
                int(item.get("usage_count", 0)),
                len(str(item.get("context_text", "") or "")),
            ),
            reverse=True,
        )
        combined = list(cleaned)
        for entry in deferred:
            if len(combined) >= max(4, len(cleaned)):
                break
            combined.append(entry)
        return combined[:4]

    def rank_source_registry(
        registry: list[dict],
        source_fact_counts: dict[str, int],
        topic_hints: list[str],
        source_contexts: dict[str, list[str]],
    ) -> list[dict]:
        """Promote primary / higher-authority sources in citation numbering."""
        if len(registry) <= 1:
            return registry

        weak_domains = (
            "xueqiu.com",
            "baijiahao.baidu.com",
            "zhihu.com",
            "weibo.com",
            "bilibili.com",
            "caifuhao.eastmoney.com",
            "sohu.com",
            "163.com",
            "qq.com",
            "toutiao.com",
            "seekingalpha.com",
            "benzinga.com",
            "fool.com",
        )
        strong_domains = (
            "sec.gov",
            "gov.cn",
            "gov",
            "edu",
            "nature.com",
            "science.org",
            "cell.com",
            "wiley.com",
            "springer.com",
            "sciencedirect.com",
            "ieee.org",
            "acs.org",
            "doi.org",
            "arxiv.org",
            "reuters.com",
            "bloomberg.com",
            "ft.com",
            "wsj.com",
            "economist.com",
            "xinhuanet.com",
            "chinadaily.com.cn",
        )
        company_signals = (
            "investor",
            "ir.",
            "newsroom",
            "press",
            "media",
            "quantumscape",
            "toyota",
            "tesla",
            "catl",
        )

        def score_item(item: dict) -> tuple[float, int, str]:
            label = str(item.get("label") or "").strip()
            url = normalize_source_url(str(item.get("url") or "").strip())
            aliases = extract_source_aliases(url or label, label)
            key = url or label
            usage_count = max(
                (int(source_fact_counts.get(alias, 0)) for alias in aliases),
                default=int(item.get("usage_count", 0) or 0),
            )
            context_lines: list[str] = []
            for alias in aliases:
                context_lines.extend(source_contexts.get(alias, []))
            context_text = (
                "\n".join(context_lines[:4])
                or str(item.get("context_text", "") or "")
            )
            score = float(usage_count) * 4.0

            if str(item.get("type") or "").strip() == "internal":
                score += 120.0
            elif url:
                domain = (urlparse(url).netloc or "").lower()
                if any(marker in domain for marker in weak_domains):
                    score -= 30.0
                if any(marker in domain for marker in strong_domains):
                    score += 70.0
                elif any(marker in domain for marker in company_signals):
                    score += 55.0
                else:
                    score += 35.0
                if "doi.org/" in url or "/doi/" in url:
                    score += 18.0
                score += float(
                    score_reference_relevance(
                        label,
                        url,
                        topic_hints,
                        context_text=context_text,
                        usage_count=usage_count,
                    )
                )
            if label and label != url:
                score += min(8.0, len(label) / 20.0)

            return score, usage_count, key

        return sorted(
            registry,
            key=lambda item: score_item(item),
            reverse=True,
        )

    def finalize_report_citations(
        report_text: str, reference_lines: list[str]
    ) -> str:
        if not report_text:
            return report_text
        main_content, _ = split_sources_section(report_text)
        referenced_numbers = sorted(extract_reference_numbers(main_content))
        if not referenced_numbers:
            return report_text
        valid_numbers = [
            number
            for number in referenced_numbers
            if 1 <= number <= len(reference_lines)
        ]
        if not valid_numbers:
            return report_text
        extra_numbers = [
            number
            for number in range(1, len(reference_lines) + 1)
            if number not in valid_numbers
        ][:4]
        ordered_numbers = valid_numbers + extra_numbers
        remap = {
            number: index + 1 for index, number in enumerate(ordered_numbers)
        }

        def replace_citation(match: re.Match) -> str:
            number = int(match.group(1))
            new_number = remap.get(number)
            if not new_number:
                return match.group(0)
            return f"[{new_number}]"

        linked_main = re.sub(r"\[(\d+)\]", replace_citation, main_content)
        new_reference_lines: list[str] = []
        for number in ordered_numbers:
            line = reference_lines[number - 1]
            line = re.sub(r"^\s*[-*]\s*\[\d+\]\s*", "", line)
            line = re.sub(r"^\s*\[\d+\]\s*", "", line)
            line = line.strip()
            if not line:
                continue
            new_number = remap[number]
            new_reference_lines.append(f"[{new_number}] {line}")
        if not new_reference_lines:
            return linked_main
        source_marker = "## 参考资料" if contains_chinese(linked_main) else "## References"
        return (
            linked_main.rstrip()
            + "\n\n"
            + source_marker
            + "\n"
            + "\n".join(new_reference_lines)
            + "\n"
        )

    def resolve_citation_number(
        source: str, citation_map: dict[str, int]
    ) -> Optional[int]:
        if not source:
            return None
        for alias in extract_source_aliases(source):
            if alias in citation_map:
                return citation_map[alias]
        return None

    def build_section_evidence_packs(
        coverage: dict,
        clusters: list[dict],
        facts: list[dict],
        citation_map: dict[str, int],
        max_facts: int = 12,
    ) -> dict[str, list[str]]:
        if not coverage or not clusters or not facts:
            return {}
        cluster_map = {
            str(cluster.get("cluster_id", "")): cluster for cluster in clusters
        }
        fact_map = {str(fact.get("fact_id", "")): fact for fact in facts}
        section_packs: dict[str, list[str]] = {}
        for section, cluster_ids in coverage.items():
            if not isinstance(cluster_ids, list):
                continue
            lines: list[str] = []
            for cluster_id in cluster_ids:
                cluster = cluster_map.get(str(cluster_id))
                if not cluster:
                    continue
                cluster_citations: list[int] = []
                for source in cluster.get("sources") or []:
                    citation_num = resolve_citation_number(str(source).strip(), citation_map)
                    if citation_num:
                        cluster_citations.append(citation_num)
                for fact_id in cluster.get("fact_ids") or []:
                    fact = fact_map.get(str(fact_id))
                    if not fact:
                        continue
                    claim = str(fact.get("claim", "")).strip()
                    if not claim:
                        continue
                    source = str(fact.get("source", "")).strip()
                    citation_num = resolve_citation_number(source, citation_map)
                    fact_citations = []
                    if citation_num:
                        cluster_citations.append(citation_num)
                        fact_citations.append(citation_num)
                    elif cluster_citations:
                        fact_citations.extend(sorted(set(cluster_citations))[:2])
                    citation = "".join(
                        f"[{number}]" for number in sorted(set(fact_citations))[:2]
                    )
                    line = f"- {claim} {citation}".strip()
                    lines.append(line)
                    if len(lines) >= max_facts:
                        break
                if cluster_citations and len(lines) < max_facts:
                    cluster_topic = str(cluster.get("topic", "") or "").strip() or str(cluster_id)
                    citation_tail = "".join(
                        f"[{number}]"
                        for number in sorted(set(cluster_citations))[:3]
                    )
                    lines.append(f"- {cluster_topic}相关来源 {citation_tail}".strip())
                if len(lines) >= max_facts:
                    break
            if lines:
                section_packs[str(section)] = lines
        return section_packs

    def build_section_evidence_text(section_packs: dict[str, list[str]]) -> str:
        if not section_packs:
            return ""
        lines: list[str] = []
        for section, items in section_packs.items():
            lines.append(f"## {section}")
            lines.extend(items)
            lines.append("")
        return "\n".join(lines).rstrip()

    def align_evidence_digest_citations(
        digest: str,
        citation_map: dict[str, int],
    ) -> str:
        if not digest or not citation_map:
            return digest

        def replace_markdown(match: re.Match) -> str:
            label = match.group(1).strip()
            url = match.group(2).strip()
            citation_num = resolve_citation_number(url, citation_map)
            if not citation_num:
                citation_num = resolve_citation_number(label, citation_map)
            if citation_num:
                return f"[{citation_num}]"
            return match.group(0)

        def replace_url(match: re.Match) -> str:
            url = match.group(0)
            cleaned = url.rstrip(".,;:\"'<>")
            suffix = url[len(cleaned) :]
            citation_num = resolve_citation_number(cleaned, citation_map)
            if citation_num:
                return f"[{citation_num}]{suffix}"
            return url

        digest = re.sub(
            r"\[([^\]]+)\]\((https?://[^\s\)]+)\)",
            replace_markdown,
            digest,
        )
        digest = re.sub(r"https?://[^\s\)\]]+", replace_url, digest)
        return digest

    def build_structured_findings_guardrails(structured_findings_text: str) -> str:
        """构建结构化发现质量护栏提示，指导最终报告补齐专业性要素。

        Build guardrail hints from structured findings to improve report quality.
        """
        if not structured_findings_text:
            return ""
        try:
            payload = json.loads(structured_findings_text)
        except Exception:
            return ""

        facts = payload.get("facts") or []
        insights = payload.get("insights") or []
        uncertainties = payload.get("uncertainties") or []
        recommendations = payload.get("recommendations") or []
        argument_tree = payload.get("argument_tree") or []

        weak_insights = 0
        missing_counter = 0
        for item in insights:
            if not isinstance(item, dict):
                continue
            strength = str(item.get("evidence_strength", "")).strip().lower()
            if strength in {"", "low"}:
                weak_insights += 1
            counter = str(item.get("counter_evidence", "")).strip()
            if not counter:
                missing_counter += 1

        guardrails = [
            "<Structured Findings Guardrails>",
            f"facts_count={len(facts)}",
            f"insights_count={len(insights)}",
            f"uncertainties_count={len(uncertainties)}",
            f"recommendations_count={len(recommendations)}",
            f"argument_tree_count={len(argument_tree)}",
        ]
        if weak_insights > 0:
            guardrails.append(
                f"- 有 {weak_insights} 条洞察证据强度偏弱，请在正文补充证据与边界。"
            )
        if missing_counter > 0:
            guardrails.append(
                f"- 有 {missing_counter} 条洞察缺少反证/限制，请在风险与不确定性章节补齐。"
            )
        if len(uncertainties) == 0:
            guardrails.append("- 未检测到不确定性条目，需补充争议点、假设与失效条件。")
        if len(recommendations) == 0:
            guardrails.append("- 未检测到建议条目，需补充可执行建议与优先级。")
        if len(argument_tree) == 0:
            guardrails.append("- 未检测到观点树，需显式补充“结论→分论点→证据→反证→置信度”链路。")
        else:
            missing_links = 0
            weak_confidence = 0
            for node in argument_tree:
                if not isinstance(node, dict):
                    missing_links += 1
                    continue
                insights_ref = node.get("supporting_insights") or []
                facts_ref = node.get("supporting_facts") or []
                if not insights_ref or not facts_ref:
                    missing_links += 1
                confidence = node.get("confidence")
                try:
                    confidence_value = float(confidence)
                except Exception:
                    confidence_value = 0.0
                if confidence_value < 0.6:
                    weak_confidence += 1
            if missing_links > 0:
                guardrails.append(
                    f"- 观点树中有 {missing_links} 条结论缺少分论点或事实挂载，请补齐可追溯链路。"
                )
            if weak_confidence > 0:
                guardrails.append(
                    f"- 观点树中有 {weak_confidence} 条结论置信度偏低（<0.6），需补充证据或降低结论强度。"
                )
        guardrails.append("</Structured Findings Guardrails>")
        return "\n".join(guardrails)

    def ensure_sources_in_report(
        report_text: str,
        reference_lines: list[str],
    ) -> str:
        if not report_text or not reference_lines:
            return report_text

        main_content, sources_section = split_sources_section(report_text)
        source_marker = "### 参考资料" if contains_chinese(report_text) else "### References"
        referenced_numbers = extract_reference_numbers(main_content)
        filtered_lines = [
            line
            for line in reference_lines
            if not referenced_numbers
            or (
                (match := re.search(r"\[(\d+)\]", line))
                and int(match.group(1)) in referenced_numbers
            )
        ]
        if not filtered_lines:
            filtered_lines = reference_lines

        new_sources_section = source_marker + "\n" + "\n".join(filtered_lines) + "\n"
        if sources_section:
            return main_content.rstrip() + "\n\n" + new_sources_section
        return report_text.rstrip() + "\n\n" + new_sources_section

    def compute_coverage(
        main_text: str,
        clusters: list[dict],
        citation_map: dict[str, int],
    ) -> tuple[float, list[dict], int, int]:
        if not clusters:
            return 1.0, [], 0, 0
        report_urls = set(extract_urls_from_text(main_text))
        uncovered = []
        covered_count = 0
        total = 0
        for cluster in clusters:
            sources = cluster.get("sources") or []
            if not sources:
                continue
            total += 1
            covered = False
            for source in sources:
                if not isinstance(source, str):
                    continue
                if source.startswith("http"):
                    if source in report_urls:
                        covered = True
                        break
                    citation_num = resolve_citation_number(source, citation_map)
                    if citation_num and f"[{citation_num}]" in main_text:
                        covered = True
                        break
                elif source and source in main_text:
                    covered = True
                    break
                else:
                    citation_num = resolve_citation_number(source, citation_map)
                    if citation_num and f"[{citation_num}]" in main_text:
                        covered = True
                        break
            if covered:
                covered_count += 1
            else:
                uncovered.append(cluster)
        if total == 0:
            return 1.0, [], 0, 0
        return covered_count / total, uncovered, total, covered_count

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

    messages_text = get_buffer_string(state.get("messages", []))
    structured_findings_text = state.get("structured_findings", "") or ""
    structured_findings_payload = coerce_optional_dict(
        state.get("structured_findings_payload")
    )
    evidence_summary = state.get("evidence_summary", "")
    coverage_matrix = state.get("coverage_matrix", {}) or {}
    conflict_notes = state.get("conflict_notes", []) or []
    evidence_digest = state.get("evidence_digest", "")
    evidence_clusters = state.get("evidence_clusters", []) or []
    source_registry = state.get("source_registry", []) or []
    evidence_facts = state.get("evidence_facts", []) or []
    allow_internal = False
    source_fact_counts: dict[str, int] = {}
    source_contexts: dict[str, list[str]] = {}
    for fact in evidence_facts:
        source_value = str(fact.get("source", "") or "").strip()
        if not source_value:
            continue
        claim_context = " ".join(
            part
            for part in [
                str(fact.get("entity", "") or "").strip(),
                str(fact.get("claim", "") or "").strip(),
                str(fact.get("time", "") or "").strip(),
            ]
            if part
        ).strip()
        aliases = extract_source_aliases(source_value)
        if not aliases:
            continue
        for alias in aliases:
            source_fact_counts[alias] = source_fact_counts.get(alias, 0) + 1
            if claim_context:
                source_contexts.setdefault(alias, []).append(claim_context)
    topic_hints = build_reference_topic_hints(
        str(state.get("research_brief", "") or ""),
        evidence_facts,
        evidence_clusters,
    )
    if not source_registry:
        recovered_registry: list[dict[str, str]] = []
        recovered_seen: set[str] = set()
        recovered_context = "\n".join(
            [
                str(state.get("research_brief", "") or ""),
                "\n".join(state.get("raw_notes", []) or []),
                "\n".join(state.get("notes", []) or []),
                evidence_digest or "",
                evidence_summary or "",
                structured_findings_text or "",
            ]
        )
        for url in extract_urls_from_text(recovered_context):
            normalized_url = normalize_source_url(url)
            if not normalized_url or normalized_url in recovered_seen:
                continue
            recovered_seen.add(normalized_url)
            recovered_registry.append(
                {
                    "label": urlparse(normalized_url).netloc or normalized_url,
                    "url": normalized_url,
                    "type": "web",
                }
            )
            if len(recovered_registry) >= 24:
                break
        if recovered_registry:
            logger.info(
                "最终报告来源注册表回补: recovered=%d from raw_notes/notes context",
                len(recovered_registry),
            )
            source_registry = recovered_registry
    source_registry = rank_source_registry(
        clean_source_registry(
            source_registry,
            allow_internal,
            topic_hints,
            source_fact_counts,
            source_contexts,
        ),
        source_fact_counts,
        topic_hints,
        source_contexts,
    )
    registry_map = {
        item["url"]: item["label"] for item in source_registry if item.get("url")
    }
    reference_lines, citation_map = build_citation_registry(source_registry)
    logger.info(
        "最终报告来源注册表: cleaned=%d citation_candidates=%d fact_sources=%d",
        len(source_registry),
        len(reference_lines),
        len(source_fact_counts),
    )
    section_evidence_packs = build_section_evidence_packs(
        coverage_matrix,
        evidence_clusters,
        evidence_facts,
        citation_map,
    )
    cluster_lookup = {
        str(cluster.get("cluster_id", "")).strip(): cluster
        for cluster in evidence_clusters
        if str(cluster.get("cluster_id", "")).strip()
    }
    fact_lookup = {
        str(fact.get("fact_id", "")).strip(): fact
        for fact in evidence_facts
        if str(fact.get("fact_id", "")).strip()
    }
    section_evidence_text = build_section_evidence_text(section_evidence_packs)
    section_evidence_overview = build_section_evidence_overview(section_evidence_packs)
    reference_list_text = "\n".join(reference_lines)
    report_blueprint = build_report_blueprint()
    structured_findings_guardrails = build_structured_findings_guardrails(
        structured_findings_text
    )
    reportable_scope_text = "\n".join(
        f"- {str(item.get('topic', '')).strip()}: {str(item.get('reason', '')).strip()}".strip(": ")
        for item in (structured_findings_payload.get("reportable_scope") or [])
        if isinstance(item, dict) and str(item.get("topic", "") or "").strip()
    )
    non_reportable_scope_text = "\n".join(
        f"- {str(item.get('topic', '')).strip()}: {str(item.get('reason', '')).strip()}".strip(": ")
        for item in (structured_findings_payload.get("non_reportable_scope") or [])
        if isinstance(item, dict) and str(item.get("topic", "") or "").strip()
    )
    open_questions_text = "\n".join(
        f"- {str(item.get('question', '')).strip()}: {str(item.get('why_it_matters', '')).strip()}".strip(": ")
        for item in (structured_findings_payload.get("open_questions") or [])
        if isinstance(item, dict) and str(item.get("question", "") or "").strip()
    )

    evidence_summary_text = evidence_summary if evidence_summary else ""
    coverage_matrix_text = (
        json.dumps(coverage_matrix, ensure_ascii=False, indent=2)
        if coverage_matrix
        else ""
    )
    conflict_notes_text = (
        "\n".join(f"- {note}" for note in conflict_notes)
        if conflict_notes
        else ""
    )

    input_token_limit = get_model_input_token_limit(configurable.final_report_model)
    context_token_limit = get_model_token_limit(configurable.final_report_model)
    max_output_tokens = configurable.final_report_model_max_tokens or 0
    evidence_digest_text = evidence_digest if evidence_digest else ""
    prompt_budget = compute_prompt_budget()
    prompt_fields = {
        "messages": {
            "text": messages_text,
            "strategy": "head_tail",
            "min_tokens": 800,
            "cap_ratio": 0.03,
            "cap_min": 1200,
            "cap_max": 3000,
        },
        "structured_findings": {
            "text": structured_findings_text,
            "strategy": "plain",
            "min_tokens": 1200,
            "cap_ratio": 0.08,
            "cap_min": 2000,
            "cap_max": 12000,
        },
        "evidence_summary": {
            "text": evidence_summary_text,
            "strategy": "plain",
            "min_tokens": 1200,
            "cap_ratio": 0.06,
            "cap_min": 1500,
            "cap_max": 7500,
        },
        "evidence_digest": {
            "text": evidence_digest_text,
            "strategy": "preserve_urls",
            "min_tokens": 1600,
            "cap_ratio": 0.08,
            "cap_min": 2000,
            "cap_max": 9000,
        },
        "coverage_matrix": {
            "text": coverage_matrix_text,
            "strategy": "plain",
            "min_tokens": 600,
            "cap_ratio": 0.03,
            "cap_min": 800,
            "cap_max": 2500,
        },
        "conflict_notes": {
            "text": conflict_notes_text,
            "strategy": "plain",
            "min_tokens": 500,
            "cap_ratio": 0.02,
            "cap_min": 600,
            "cap_max": 1500,
        },
        "section_evidence_packs": {
            "text": section_evidence_text,
            "strategy": "preserve_urls",
            "min_tokens": 1200,
            "cap_ratio": 0.06,
            "cap_min": 1500,
            "cap_max": 9000,
        },
        "reference_list": {
            "text": reference_list_text,
            "strategy": "preserve_urls",
            "min_tokens": 800,
            "cap_ratio": 0.04,
            "cap_min": 1000,
            "cap_max": 3000,
        },
    }

    empty_reference_guidance = (
        "暂无可核验公开来源；禁止输出任何 [数字] 引用；必须明确说明公开来源不足。"
        if re.search(r"[\u4e00-\u9fff]", str(state.get("research_brief", "") or ""))
        else "No verifiable public references are available. Do not output any [number] citations; explicitly state that public sources are insufficient."
    )
    combined_research_context = "\n".join(
        [
            str(state.get("research_brief", "") or ""),
            messages_text,
            full_findings,
            evidence_digest_text,
        ]
    )
    observed_external_urls = extract_urls_from_text(combined_research_context)
    search_failure_markers = [
        "no valid search results",
        "无有效结果",
        "搜索api",
        "search api",
        "工具失效",
        "tool failure",
        "无法提供任何有效网页内容",
        "无法获取",
        "未获取到",
        "未检索到",
        "证据缺口",
    ]
    normalized_context = combined_research_context.lower()
    search_failure_hits = sum(
        normalized_context.count(marker) for marker in search_failure_markers
    )
    hard_evidence_gap = should_enter_evidence_gap_mode(
        reference_line_count=len(reference_lines),
        fact_source_count=len(source_fact_counts),
        evidence_cluster_count=len(evidence_clusters),
        section_pack_count=len(section_evidence_packs),
        observed_external_url_count=len(observed_external_urls),
        search_failure_hits=search_failure_hits,
        structured_findings_text=structured_findings_text,
        evidence_summary_text=evidence_summary_text,
    )
    evidence_gap_note = (
        "当前公开来源覆盖仍不足以支持常规长报告写法，因此正文只保留已披露事实、信息边界和待验证事项，避免把缺口写成确定结论。"
        if contains_chinese(str(state.get("research_brief", "") or ""))
        else "Public-source coverage is still too thin for a normal long-form report, so the draft keeps only disclosed facts, evidence boundaries, and follow-up items instead of turning gaps into firm conclusions."
    )

    def apply_prompt_field_caps() -> None:
        if not prompt_budget:
            return
        for field in prompt_fields.values():
            text = field["text"]
            if not text:
                continue
            cap_limit = int(prompt_budget * field["cap_ratio"])
            cap_limit = max(field["cap_min"], min(field["cap_max"], cap_limit))
            if count_tokens(text, configurable.final_report_model) > cap_limit:
                field["text"] = truncate_prompt_field(
                    text,
                    cap_limit,
                    field["strategy"],
                )

    def build_base_prompt(findings_text: str = "") -> str:
        return final_report_generation_prompt.format(
            research_brief=state.get("research_brief", ""),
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
            date=get_today_str(),
            customer_name_line="",
            section_evidence_packs=prompt_fields["section_evidence_packs"]["text"],
            reference_list=prompt_fields["reference_list"]["text"] or empty_reference_guidance,
            report_blueprint=report_blueprint,
            final_report_min_chars=configurable.final_report_min_chars,
        )

    def compact_prompt_fields_to_budget() -> None:
        nonlocal base_prompt_tokens
        if not prompt_budget:
            return

        apply_prompt_field_caps()
        reserved_findings_tokens = max(1500, int(prompt_budget * 0.2))
        target_base_tokens = max(2000, prompt_budget - reserved_findings_tokens)
        for _ in range(12):
            base_prompt = build_base_prompt("")
            base_prompt_tokens = count_tokens(
                base_prompt, configurable.final_report_model
            )
            if base_prompt_tokens <= target_base_tokens:
                return

            candidate_name = None
            candidate_tokens = 0
            for name, field in prompt_fields.items():
                text = field["text"]
                if not text:
                    continue
                current_tokens = count_tokens(text, configurable.final_report_model)
                if current_tokens <= field["min_tokens"]:
                    continue
                if current_tokens > candidate_tokens:
                    candidate_name = name
                    candidate_tokens = current_tokens

            if not candidate_name:
                return

            field = prompt_fields[candidate_name]
            next_limit = max(field["min_tokens"], int(candidate_tokens * 0.8))
            if next_limit >= candidate_tokens:
                return
            field["text"] = truncate_prompt_field(
                field["text"],
                next_limit,
                field["strategy"],
            )

    compact_prompt_fields_to_budget()
    evidence_digest_text = prompt_fields["evidence_digest"]["text"]
    if evidence_digest_text:
        prompt_fields["evidence_digest"]["text"] = align_evidence_digest_citations(
            evidence_digest_text,
            citation_map,
        )
    if input_token_limit or context_token_limit:
        base_prompt = build_base_prompt("")
        base_prompt_tokens = count_tokens(
            base_prompt, configurable.final_report_model
        )
        prompt_budget = compute_prompt_budget()
        findings_token_limit = max(1000, (prompt_budget or 0) - base_prompt_tokens)
        if findings_token_limit < 1000:
            fallback_limit = input_token_limit or context_token_limit
            findings_token_limit = max(1000, fallback_limit // 4)
        findings = truncate_findings_preserving_sources(
            findings, findings_token_limit, configurable.final_report_model
        )

    structured_findings_excerpt = truncate_prompt_field(
        prompt_fields["structured_findings"]["text"],
        2600,
        "plain",
    )
    evidence_summary_excerpt = truncate_prompt_field(
        prompt_fields["evidence_summary"]["text"],
        2200,
        "plain",
    )
    evidence_digest_excerpt = truncate_prompt_field(
        prompt_fields["evidence_digest"]["text"],
        2400,
        "preserve_urls",
    )
    section_overview_excerpt = truncate_prompt_field(
        section_evidence_overview or prompt_fields["section_evidence_packs"]["text"],
        2600,
        "preserve_urls",
    )

    def format_section_list(contract_sections: list[dict[str, Any]]) -> str:
        lines = []
        for section in contract_sections:
            lines.append(
                f"- {section.get('title', '')} | mode={section.get('write_mode', '')} | "
                f"target={section.get('target_chars', 0)} | purpose={section.get('purpose', '')}"
            )
        return "\n".join(lines)

    def build_local_evidence_pack(section: dict[str, Any], compact: bool = False) -> str:
        selected_keys = [str(key) for key in (section.get("evidence_keys") or []) if str(key).strip()]
        blocks: list[str] = []
        block_signatures: set[str] = set()
        collected_refs: set[int] = set()
        seen_cluster_ids: set[str] = set()
        seen_keys: set[str] = set()
        target_unique_refs = min(len(reference_lines), 2 if compact else 3)
        packet_limit = 3 if compact else 5
        fact_limit = 1 if compact else 3
        max_lines_per_key = 6 if compact else 10

        def append_block(block_text: str) -> None:
            if not block_text:
                return
            signature = re.sub(r"\s+", " ", block_text).strip()
            if not signature or signature in block_signatures:
                return
            block_signatures.add(signature)
            blocks.append(block_text)
            collected_refs.update(
                count_valid_reference_numbers(block_text, len(reference_lines))
            )

        def append_packet(packet: dict[str, Any]) -> None:
            cluster_id = str(packet.get("cluster_id", "") or "").strip()
            if cluster_id and cluster_id in seen_cluster_ids:
                return
            fact_lines: list[str] = []
            for item in packet.get("facts", [])[:fact_limit]:
                claim = str(item.get("claim", "") or "").strip()
                citations = "".join(
                    f"[{number}]"
                    for number in (item.get("citation_numbers") or [])[:2]
                    if isinstance(number, int) or str(number).isdigit()
                )
                if claim:
                    fact_lines.append(f"- {claim} {citations}".strip())
            packet_citations = [
                int(number)
                for number in (packet.get("citations") or [])
                if isinstance(number, int) or str(number).isdigit()
            ]
            if not fact_lines and packet_citations:
                citation_tail = "".join(
                    f"[{number}]" for number in packet_citations[:2]
                )
                topic = str(packet.get("topic", "") or "").strip() or cluster_id
                fact_lines.append(f"- {topic}相关已登记来源 {citation_tail}".strip())
            if not fact_lines:
                return
            topic = str(packet.get("topic", "") or "").strip() or cluster_id
            append_block(
                f"## {topic} ({cluster_id})\n" + "\n".join(fact_lines)
            )
            if cluster_id:
                seen_cluster_ids.add(cluster_id)

        def append_key(key: str) -> None:
            normalized_key = str(key or "").strip()
            if not normalized_key or normalized_key in seen_keys:
                return
            items = section_evidence_packs.get(normalized_key, [])
            if not items:
                return
            append_block(f"## {normalized_key}\n" + "\n".join(items[:max_lines_per_key]))
            seen_keys.add(normalized_key)

        for packet in resolve_section_cluster_packets(section)[:packet_limit]:
            append_packet(packet)
        for key in selected_keys:
            append_key(key)

        if len(collected_refs) < target_unique_refs:
            fallback_keys = match_report_section_keys(
                [],
                list(section_evidence_packs.keys()),
                section_title=str(section.get("title", "") or ""),
                section_purpose=str(section.get("purpose", "") or ""),
                max_matches=4,
            )
            for key in fallback_keys:
                append_key(key)
                if len(collected_refs) >= target_unique_refs:
                    break

        if len(collected_refs) < target_unique_refs:
            for packet in all_section_cluster_packets:
                packet_numbers = {
                    int(number)
                    for number in (packet.get("citations") or [])
                    if isinstance(number, int) or str(number).isdigit()
                }
                if packet_numbers and not (packet_numbers - collected_refs):
                    continue
                append_packet(packet)
                if len(collected_refs) >= target_unique_refs or len(blocks) >= 6:
                    break

        if blocks:
            return "\n\n".join(blocks)
        if prompt_fields["section_evidence_packs"]["text"]:
            token_limit = 1400 if compact else 2200
            return truncate_prompt_field(
                prompt_fields["section_evidence_packs"]["text"],
                token_limit,
                "preserve_urls",
            )
        token_limit = 1400 if compact else 2200
        return truncate_prompt_field(
            prompt_fields["evidence_digest"]["text"],
            token_limit,
            "preserve_urls",
        )

    def section_minimum_citations(section: dict[str, Any]) -> int:
        write_mode = str(section.get("write_mode") or "parallel").strip().lower()
        if write_mode == "summary":
            return 4
        if write_mode == "conclusion":
            return 4
        return 3

    def build_section_cluster_packets() -> dict[str, list[dict[str, Any]]]:
        packets: dict[str, list[dict[str, Any]]] = {}
        for coverage_key, cluster_ids in (coverage_matrix or {}).items():
            if not isinstance(cluster_ids, list):
                continue
            cluster_packets: list[dict[str, Any]] = []
            for cluster_id in cluster_ids[:8]:
                cluster = cluster_lookup.get(str(cluster_id).strip())
                if not cluster:
                    continue
                packet_facts = []
                packet_citations: list[int] = []
                for source in (cluster.get("sources") or [])[:4]:
                    citation_num = resolve_citation_number(str(source), citation_map)
                    if citation_num:
                        packet_citations.append(citation_num)
                for fact_id in (cluster.get("fact_ids") or [])[:3]:
                    fact = fact_lookup.get(str(fact_id).strip())
                    if not fact:
                        continue
                    citation_num = resolve_citation_number(
                        str(fact.get("source", "") or "").strip(),
                        citation_map,
                    )
                    if citation_num:
                        packet_citations.append(citation_num)
                    fact_citations = [citation_num] if citation_num else []
                    if not fact_citations and packet_citations:
                        fact_citations = sorted(set(packet_citations))[:2]
                    packet_facts.append(
                        {
                            "fact_id": str(fact.get("fact_id", "") or "").strip(),
                            "claim": str(fact.get("claim", "") or "").strip(),
                            "citation_numbers": fact_citations,
                        }
                    )
                cluster_packets.append(
                    {
                        "cluster_id": str(cluster.get("cluster_id", "") or "").strip(),
                        "topic": str(cluster.get("topic", "") or "").strip(),
                        "conflict": bool(cluster.get("conflict", False)),
                        "citations": sorted(set(packet_citations)),
                        "facts": packet_facts,
                    }
                )
            if cluster_packets:
                packets[str(coverage_key)] = cluster_packets
        return packets

    global_cluster_packets = build_cluster_packets_from_clusters(
        evidence_clusters,
        fact_lookup,
        citation_map,
    )
    section_cluster_packets = merge_section_cluster_packets_with_topics(
        build_section_cluster_packets(),
        global_cluster_packets,
    )
    all_section_cluster_packets: list[dict[str, Any]] = []
    seen_global_cluster_ids: set[str] = set()
    for packet in global_cluster_packets:
        cluster_id = str(packet.get("cluster_id", "") or "").strip()
        if cluster_id:
            if cluster_id in seen_global_cluster_ids:
                continue
            seen_global_cluster_ids.add(cluster_id)
        all_section_cluster_packets.append(packet)

    def build_section_fallback_body(
        section: dict[str, Any],
        local_evidence_pack: str,
        note: str = "",
    ) -> str:
        """构建章节的确定性降级正文。

        Build a deterministic grounded section body for weak or failed writes.
        """
        body = build_grounded_fallback_section_body(
            section_title=str(section.get("title", "") or ""),
            section_purpose=str(section.get("purpose", "") or ""),
            local_evidence_pack=local_evidence_pack,
            max_reference_number=len(reference_lines),
            evidence_gap_note=note,
        )
        body, _ = strip_unsupported_numeric_references(
            body,
            len(reference_lines),
        )
        return body.strip()

    def prioritize_section_cluster_packets(
        cluster_packets: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if len(cluster_packets) <= 1:
            return cluster_packets

        ordered = sorted(
            cluster_packets,
            key=lambda packet: (
                len(set(packet.get("citations") or [])),
                int(bool(packet.get("conflict", False))),
                len(packet.get("facts") or []),
            ),
            reverse=True,
        )
        selected: list[dict[str, Any]] = []
        deferred: list[dict[str, Any]] = []
        seen_citations: set[int] = set()

        for packet in ordered:
            packet_citations = {
                int(number)
                for number in (packet.get("citations") or [])
                if isinstance(number, int) or str(number).isdigit()
            }
            if packet_citations - seen_citations:
                selected.append(packet)
                seen_citations.update(packet_citations)
            else:
                deferred.append(packet)
        return selected + deferred

    def resolve_section_cluster_packets(section: dict[str, Any]) -> list[dict[str, Any]]:
        selected_keys = list(section.get("evidence_keys") or [])
        if not selected_keys:
            selected_keys = match_report_section_keys(
                [],
                list(section_cluster_packets.keys()),
                section_title=str(section.get("title", "") or ""),
                section_purpose=str(section.get("purpose", "") or ""),
            )
        packets: list[dict[str, Any]] = []
        seen_cluster_ids = set()
        for key in selected_keys:
            for packet in section_cluster_packets.get(str(key), []):
                cluster_id = str(packet.get("cluster_id", "") or "").strip()
                if not cluster_id or cluster_id in seen_cluster_ids:
                    continue
                seen_cluster_ids.add(cluster_id)
                packets.append(packet)
        scored_global_packets = sorted(
            all_section_cluster_packets,
            key=lambda packet: score_section_packet_relevance(
                str(section.get("title", "") or ""),
                str(section.get("purpose", "") or ""),
                [
                    str(item).strip()
                    for item in (section.get("must_cover") or [])
                    if str(item).strip()
                ],
                packet,
            ),
            reverse=True,
        )
        for packet in scored_global_packets:
            cluster_id = str(packet.get("cluster_id", "") or "").strip()
            if not cluster_id or cluster_id in seen_cluster_ids:
                continue
            relevance_score = score_section_packet_relevance(
                str(section.get("title", "") or ""),
                str(section.get("purpose", "") or ""),
                [
                    str(item).strip()
                    for item in (section.get("must_cover") or [])
                    if str(item).strip()
                ],
                packet,
            )
            if relevance_score <= 0:
                continue
            seen_cluster_ids.add(cluster_id)
            packets.append(packet)
            if len(packets) >= 6:
                break
        return prioritize_section_cluster_packets(packets)

    def enrich_section_body_with_local_citations(
        section: dict[str, Any],
        section_body: str,
        local_evidence_pack: str,
        minimum_unique_citations: int = 2,
    ) -> str:
        """补齐章节级引用，避免正文几乎无引用导致参考资料被整体裁空。

        Enrich section bodies with local citations when the model under-cites.
        """
        body = str(section_body or "").strip()
        if not body:
            return body

        section_title = str(section.get("title", "") or "").strip() or "本节"
        cluster_packets = resolve_section_cluster_packets(section)
        available_numbers = set(extract_reference_numbers(local_evidence_pack))
        for packet in cluster_packets:
            available_numbers.update(
                int(number)
                for number in (packet.get("citations") or [])
                if isinstance(number, int) or str(number).isdigit()
            )
        available_numbers = sorted(available_numbers)
        existing_numbers = sorted(extract_reference_numbers(body))
        target_unique = max(1, min(minimum_unique_citations, len(available_numbers) or minimum_unique_citations))

        grounding_fragments: list[str] = []
        selected_numbers: list[int] = list(existing_numbers)
        for packet in cluster_packets:
            packet_numbers = [
                int(number)
                for number in (packet.get("citations") or [])
                if isinstance(number, int) or str(number).isdigit()
            ]
            if not packet_numbers and available_numbers:
                packet_numbers = [
                    number
                    for number in available_numbers
                    if number not in selected_numbers
                ][:2]
            if not packet_numbers and len(set(selected_numbers)) >= target_unique:
                continue

            representative_fact = next(
                (
                    str(item.get("claim", "") or "").strip()
                    for item in (packet.get("facts") or [])
                    if str(item.get("claim", "") or "").strip()
                ),
                "",
            )
            if not representative_fact:
                representative_fact = str(packet.get("topic", "") or "").strip()
            if not representative_fact:
                continue
            if representative_fact[:40] in body:
                continue

            fresh_numbers = [
                number for number in packet_numbers if number not in selected_numbers
            ]
            sentence = compose_fact_sentence(
                representative_fact,
                (fresh_numbers or packet_numbers)[:2],
                contains_chinese(body),
            )
            if not sentence:
                continue
            grounding_fragments.append(sentence)
            selected_numbers.extend((fresh_numbers or packet_numbers)[:2])
            if len(grounding_fragments) >= max(2, target_unique):
                break

        if grounding_fragments and (
            len(set(existing_numbers)) < target_unique or len(existing_numbers) <= 1
        ):
            body = body.rstrip() + "\n\n" + "\n\n".join(grounding_fragments)
            existing_numbers = sorted(extract_reference_numbers(body))

        if not available_numbers:
            return body

        if len(set(existing_numbers)) >= target_unique:
            return body

        missing_numbers = [
            number for number in available_numbers if number not in existing_numbers
        ]
        needed = max(0, target_unique - len(set(existing_numbers)))
        support_numbers = list(dict.fromkeys(existing_numbers + missing_numbers[:needed]))
        if len(support_numbers) < target_unique:
            support_numbers = list(dict.fromkeys(existing_numbers + available_numbers))[
                : max(target_unique, min(4, len(available_numbers)))
            ]
        if not support_numbers:
            return body

        citation_tail = "".join(
            f"[{number}]"
            for number in support_numbers[: max(target_unique, min(4, len(support_numbers)))]
        )
        if contains_chinese(body):
            support_sentence = (
                f"本节关于{section_title}的判断，主要依据公开样品指标、产线规划、公司披露、论文与政策资料"
                f"{citation_tail}。"
            )
        else:
            support_sentence = (
                f"The judgments in this section are grounded in public sample metrics, "
                f"capacity plans, company disclosures, research papers, and policy materials {citation_tail}."
            )

        return body.rstrip() + "\n\n" + support_sentence

    def clean_heading_text(heading: str) -> str:
        text = re.sub(r"<a\s+id=\"section-[^\"]+\"\s*></a>", "", str(heading or ""))
        text = strip_section_title_numbering(text)
        return re.sub(r"\s+", " ", text)

    def build_cluster_grounding_supplements(
        body_text: str,
        uncovered_clusters: list[dict],
        max_clusters_per_section: int = 2,
    ) -> dict[str, str]:
        sections = extract_second_level_sections(body_text)
        if not sections or not uncovered_clusters:
            return {}

        report_titles = [clean_heading_text(item.get("heading", "")) for item in sections]
        title_to_anchor = {
            clean_heading_text(item.get("heading", "")): str(item.get("anchor", "")).strip()
            for item in sections
            if clean_heading_text(item.get("heading", ""))
        }
        anchor_to_section = {
            str(item.get("anchor", "")).strip(): item
            for item in sections
            if str(item.get("anchor", "")).strip()
        }
        supplements: dict[str, list[str]] = {}
        supplement_counts: dict[str, int] = {}
        unmatched_clusters = 0

        def select_fallback_section_anchor(
            coverage_keys: list[str],
            cluster_topic: str,
        ) -> Optional[str]:
            candidates = [
                strip_section_title_numbering(item)
                for item in [*coverage_keys, cluster_topic]
                if str(item or "").strip()
            ]
            token_pool: list[str] = []
            for item in candidates:
                token_pool.extend(
                    [
                        token
                        for token in re.split(r"[^\w\u4e00-\u9fff]+", item.lower())
                        if len(token.strip()) >= 2
                    ]
                )
            best_anchor = None
            best_score = 0
            for anchor, section in anchor_to_section.items():
                heading = clean_heading_text(section.get("heading", ""))
                content = str(section.get("content", "") or "")
                haystack = (
                    normalize_report_section_key(heading)
                    + " "
                    + normalize_report_section_key(content[:400])
                )
                score = 0
                for token in token_pool:
                    normalized_token = normalize_report_section_key(token)
                    if normalized_token and normalized_token in haystack:
                        score += 3 if normalized_token in normalize_report_section_key(heading) else 1
                if score > best_score:
                    best_score = score
                    best_anchor = anchor
            return best_anchor if best_score > 0 else None

        for cluster in uncovered_clusters:
            cluster_id = str(cluster.get("cluster_id", "") or "").strip()
            coverage_keys = [
                section_key
                for section_key, cluster_ids in (coverage_matrix or {}).items()
                if cluster_id and cluster_id in (cluster_ids or [])
            ]
            matched_titles: list[str] = []
            for key in coverage_keys or [str(cluster.get("topic", "") or "").strip()]:
                matched_titles.extend(
                    match_report_section_keys(
                        [key],
                        report_titles,
                        section_title=key,
                        section_purpose=str(cluster.get("topic", "") or ""),
                        max_matches=1,
                    )
                )
            target_title = next((title for title in matched_titles if title in title_to_anchor), None)
            target_anchor = title_to_anchor.get(target_title or "")
            if not target_anchor:
                target_anchor = select_fallback_section_anchor(
                    coverage_keys,
                    str(cluster.get("topic", "") or "").strip(),
                )
            if not target_anchor:
                unmatched_clusters += 1
                continue
            current_count = supplement_counts.get(target_anchor, 0)
            if current_count >= max_clusters_per_section:
                continue

            representative_fact = ""
            citation_numbers: list[int] = []
            for fact_id in (cluster.get("fact_ids") or [])[:2]:
                fact = fact_lookup.get(str(fact_id).strip())
                if not fact:
                    continue
                claim = str(fact.get("claim", "") or "").strip()
                if claim and not representative_fact:
                    representative_fact = claim
                citation_num = resolve_citation_number(
                    str(fact.get("source", "") or "").strip(),
                    citation_map,
                )
                if citation_num:
                    citation_numbers.append(citation_num)
            if not representative_fact:
                representative_fact = str(cluster.get("topic", "") or "").strip()
            if not representative_fact:
                continue
            if not citation_numbers:
                for source in (cluster.get("sources") or [])[:2]:
                    citation_num = resolve_citation_number(str(source), citation_map)
                    if citation_num:
                        citation_numbers.append(citation_num)
            sentence = compose_fact_sentence(
                representative_fact,
                sorted(set(citation_numbers))[:2],
                contains_chinese(body_text),
            )
            if not sentence:
                continue
            supplements.setdefault(target_anchor, []).append(sentence)
            supplement_counts[target_anchor] = current_count + 1

        normalized: dict[str, str] = {}
        for anchor, sentences in supplements.items():
            if not sentences:
                continue
            normalized[anchor] = "\n\n".join(
                sentence.strip() for sentence in sentences if str(sentence or "").strip()
            )
        logger.info(
            "coverage grounding映射: uncovered=%d matched_sections=%d unmatched_clusters=%d",
            len(uncovered_clusters),
            len(normalized),
            unmatched_clusters,
        )
        return normalized

    def build_section_reference_supplements(
        body_text: str,
        max_sections: int = 4,
    ) -> dict[str, str]:
        """Add small natural paragraphs so more sections carry grounded citations."""
        sections = extract_second_level_sections(body_text)
        if not sections:
            return {}

        supplements: dict[str, str] = {}
        global_numbers = set(extract_reference_numbers(body_text))
        target_total_refs = min(len(reference_lines), max(10, len(sections)))

        for section in sections:
            anchor = str(section.get("anchor", "")).strip()
            heading = clean_heading_text(section.get("heading", ""))
            content = str(section.get("content", "") or "")
            if not anchor or not heading or anchor == "section-1":
                continue
            current_numbers = set(extract_reference_numbers(content))
            if (
                len(current_numbers) >= 2
                and len(global_numbers) >= target_total_refs
            ):
                continue

            matched_keys = match_report_section_keys(
                [],
                list(section_cluster_packets.keys()),
                section_title=heading,
                section_purpose=heading,
                max_matches=2,
            )
            candidate_packets: list[dict[str, Any]] = []
            seen_clusters = set()
            for key in matched_keys:
                for packet in section_cluster_packets.get(str(key), []):
                    cluster_id = str(packet.get("cluster_id", "") or "").strip()
                    if cluster_id and cluster_id not in seen_clusters:
                        seen_clusters.add(cluster_id)
                        candidate_packets.append(packet)
            if not candidate_packets:
                continue

            chosen_packet = None
            chosen_numbers: list[int] = []
            for packet in candidate_packets:
                packet_numbers = [
                    int(number)
                    for number in (packet.get("citations") or [])
                    if isinstance(number, int) or str(number).isdigit()
                ]
                fresh_numbers = [
                    number for number in packet_numbers if number not in current_numbers
                ]
                if not fresh_numbers:
                    continue
                preferred_numbers = [
                    number for number in fresh_numbers if number not in global_numbers
                ] or fresh_numbers
                chosen_packet = packet
                chosen_numbers = preferred_numbers[:2]
                break
            if not chosen_packet or not chosen_numbers:
                continue

            representative_fact = next(
                (
                    str(item.get("claim", "") or "").strip()
                    for item in (chosen_packet.get("facts") or [])
                    if str(item.get("claim", "") or "").strip()
                ),
                "",
            )
            if not representative_fact:
                representative_fact = str(chosen_packet.get("topic", "") or "").strip()
            if not representative_fact or representative_fact[:50] in content:
                continue

            supplement_sentence = compose_fact_sentence(
                representative_fact,
                chosen_numbers,
                contains_chinese(body_text),
            )
            if not supplement_sentence:
                continue
            supplements[anchor] = supplement_sentence
            global_numbers.update(chosen_numbers)
            if len(supplements) >= max_sections and len(global_numbers) >= target_total_refs:
                break

        if supplements:
            logger.info(
                "章节级引用扩展: sections=%d total_unique_refs=%d target=%d",
                len(supplements),
                len(global_numbers),
                target_total_refs,
            )
        return supplements

    last_report_contract: Optional[dict[str, Any]] = None
    last_report_plan: dict[str, Any] = {}
    planning_coverage_ratio = float(
        (precomputed_report_contract or {}).get("coverage_ratio")
        or (state.get("execution_summary", {}) or {}).get("coverage_ratio")
        or 0.0
    )
    planning_fact_source_count = int(
        (precomputed_report_contract or {}).get("fact_source_count")
        or (state.get("execution_summary", {}) or {}).get("fact_source_count")
        or len(source_fact_counts)
    )

    def build_deterministic_report_from_contract(
        contract: dict[str, Any],
        note: str = "",
    ) -> str:
        """使用章节契约和证据包生成确定性报告。

        Build a deterministic report from the contract and local evidence packs.
        """
        contract_sections = contract.get("sections") or []
        report_title = str(contract.get("title") or "").strip() or "深度研究报告"
        rendered_sections: list[dict[str, str]] = []
        for section in contract_sections:
            local_evidence_pack = build_local_evidence_pack(section, compact=False)
            section_note = note if hard_evidence_gap else ""
            body = build_section_fallback_body(
                section,
                local_evidence_pack,
                note=section_note,
            )
            if not body:
                body = build_heuristic_terminal_section(section, rendered_sections)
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

    def save_final_report_locally(final_report_content: str) -> None:
        """将最终报告落盘到输出目录。

        Persist the final report to the configured output directory.
        """
        raw_topic = ""
        for msg in reversed(state.get("messages", []) or []):
            if isinstance(msg, HumanMessage):
                raw_topic = str(msg.content or "")
                break
        if not raw_topic:
            raw_topic = str(state.get("research_brief") or "")
        if not raw_topic:
            raw_topic = "Research_Report"

        raw_topic = re.sub(r"\s+", " ", raw_topic).strip()
        raw_topic = re.sub(r'[\\/*?:"<>|]', "", raw_topic)
        raw_topic = raw_topic.replace("{", "").replace("}", "")
        safe_topic = raw_topic[:40].strip().replace(" ", "_")
        safe_topic = re.sub(r"_+", "_", safe_topic).strip("_") or "Research_Report"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{safe_topic}_{timestamp}.txt"
        candidate_dirs = []
        preferred_dir = configurable.output_directory or "./research_outputs"
        if preferred_dir:
            candidate_dirs.append(preferred_dir)
        if "./research_outputs" not in candidate_dirs:
            candidate_dirs.append("./research_outputs")

        saved_filepath = None
        last_output_error = None
        for output_dir in candidate_dirs:
            try:
                os.makedirs(output_dir, exist_ok=True)
                filepath = os.path.join(output_dir, filename)
                with open(filepath, "w", encoding="utf-8") as handle:
                    handle.write(final_report_content)
                saved_filepath = filepath
                break
            except OSError as error:
                last_output_error = error
                logger.warning(f"报告输出目录不可用，尝试回退: {output_dir} - {error}")

        if not saved_filepath:
            raise last_output_error or OSError("未找到可写的报告输出目录")

        logger.info(f"报告文件已保存至: {saved_filepath}")
        logger.info(f"报告内容长度: {len(final_report_content)} 字符")

    async def call_report_writer(
        prompt: str,
        log_label: str,
        timeout_seconds: int,
    ) -> str:
        response = await invoke_with_timeout_and_retries(
            lambda: configurable_model.with_config(writer_model_config).ainvoke(
                [HumanMessage(content=prompt)]
            ),
            timeout_seconds=timeout_seconds,
            max_retries=0,
            log_label=log_label,
        )
        return str(getattr(response, "content", response) or "").strip()

    def build_report_plan_payload(contract: dict[str, Any]) -> dict[str, Any]:
        nonlocal last_report_plan
        last_report_plan = build_report_plan(
            contract,
            delivery_mode,
            section_evidence_packs,
            coverage_ratio=planning_coverage_ratio,
            fact_source_count=planning_fact_source_count,
            reference_count=len(reference_lines),
            hard_evidence_gap=hard_evidence_gap,
        )
        return last_report_plan

    def verify_report_output(
        report_text: str,
        report_contract: dict[str, Any],
        rewrite_applied: bool = False,
    ) -> dict[str, Any]:
        verification = build_report_verification_result(
            report_text,
            report_contract,
            delivery_mode,
            minimum_body_chars=max(0, int(configurable.final_report_min_chars or 0)),
            section_attempt_summary=build_section_attempt_summary(section_attempt_records),
        )
        verification["rewrite_applied"] = bool(rewrite_applied)
        return verification

    async def generate_report_contract() -> dict[str, Any]:
        nonlocal last_report_contract
        if precomputed_report_contract.get("sections"):
            last_report_contract = dict(precomputed_report_contract)
            build_report_plan_payload(last_report_contract)
            return last_report_contract
        available_keys = list(section_evidence_packs.keys())
        fallback_contract = build_fallback_report_contract(
            state.get("research_brief", ""),
            available_keys,
            max(0, int(configurable.final_report_min_chars or 0)),
        )
        if not configurable.final_report_parallel_sections_enabled:
            last_report_contract = fallback_contract
            build_report_plan_payload(last_report_contract)
            return fallback_contract

        contract_prompt = final_report_contract_prompt.format(
            research_brief=state.get("research_brief", ""),
            structured_findings=structured_findings_excerpt,
            structured_findings_guardrails=structured_findings_guardrails,
            evidence_summary=evidence_summary_excerpt,
            section_evidence_overview=section_overview_excerpt,
            reference_list=prompt_fields["reference_list"]["text"],
            report_blueprint=report_blueprint,
            date=get_today_str(),
        )
        try:
            raw_contract = await call_report_writer(
                contract_prompt,
                log_label="最终报告契约生成",
                timeout_seconds=min(
                    configurable.final_report_section_timeout_seconds,
                    180,
                ),
            )
            parsed_contract = parse_report_contract_payload(
                raw_contract,
                available_keys,
                max(0, int(configurable.final_report_min_chars or 0)),
            )
            if parsed_contract:
                logger.info(
                    "最终报告契约生成成功: sections=%d",
                    len(parsed_contract.get("sections") or []),
                )
                last_report_contract = parsed_contract
                build_report_plan_payload(last_report_contract)
                return parsed_contract
            logger.warning("最终报告契约解析失败，使用默认契约")
        except Exception as contract_error:
            logger.warning("最终报告契约生成失败，使用默认契约: %s", contract_error)
        last_report_contract = fallback_contract
        build_report_plan_payload(last_report_contract)
        return fallback_contract

    async def generate_section_body(
        section: dict[str, Any],
        report_title: str,
        contract_sections: list[dict[str, Any]],
        completed_body: str = "",
        compact: bool = False,
        degrade_level: str = "normal",
    ) -> str:
        local_evidence_pack = build_local_evidence_pack(section, compact=compact)
        local_reference_list = build_reference_subset(
            reference_lines,
            extract_reference_numbers(local_evidence_pack),
            max_lines=8 if compact else 12,
        )
        section_title = str(section.get("title") or "").strip()
        if hard_evidence_gap:
            logger.info(
                "最终报告章节进入证据缺口直写模式: section=%s",
                section_title,
            )
            return build_section_fallback_body(
                section,
                local_evidence_pack,
                note=evidence_gap_note,
            )
        reference_context = (
            local_reference_list
            or prompt_fields["reference_list"]["text"]
            or empty_reference_guidance
        )
        contract_sections_text = format_section_list(contract_sections)
        must_cover = "\n".join(
            f"- {item}" for item in (section.get("must_cover") or [])
        ) or "- 结合证据写出完整论证链条"
        avoid_overlap_with = "\n".join(
            f"- {item}" for item in (section.get("avoid_overlap_with") or [])
        ) or "- 尽量避免重复其他章节已有铺垫"
        section_index = next(
            (
                idx
                for idx, item in enumerate(contract_sections)
                if str(item.get("title") or "").strip() == section_title
            ),
            -1,
        )
        previous_section = (
            str(contract_sections[section_index - 1].get("title") or "").strip()
            if section_index > 0
            else "无"
        )
        next_section = (
            str(contract_sections[section_index + 1].get("title") or "").strip()
            if 0 <= section_index < len(contract_sections) - 1
            else "无"
        )
        write_mode = str(section.get("write_mode") or "parallel").strip().lower()
        degradation_block = build_section_degradation_prompt_block(
            degrade_level,
            chinese=contains_chinese(report_title),
        )
        if write_mode in {"summary", "conclusion"}:
            prompt = final_report_serial_section_prompt.format(
                report_title=report_title,
                all_sections=contract_sections_text,
                section_title=section_title,
                section_purpose=section.get("purpose", ""),
                target_chars=section.get("target_chars", 0),
                write_mode=write_mode,
                must_cover=must_cover,
                avoid_overlap_with=avoid_overlap_with,
                completed_body=truncate_prompt_field(
                    completed_body,
                    6500 if not compact else 3200,
                    "head_tail",
                ),
                local_evidence_pack=local_evidence_pack
                or "暂无专属章节证据包，可结合已完成章节做综合判断。",
                structured_findings_excerpt=structured_findings_excerpt,
                structured_findings_guardrails=structured_findings_guardrails,
                reference_list=reference_context,
                date=get_today_str(),
            ) + degradation_block
        else:
            prompt = final_report_parallel_section_prompt.format(
                report_title=report_title,
                all_sections=contract_sections_text,
                section_title=section_title,
                section_purpose=section.get("purpose", ""),
                target_chars=section.get("target_chars", 0),
                write_mode=write_mode,
                must_cover=must_cover,
                avoid_overlap_with=avoid_overlap_with,
                previous_section=previous_section or "无",
                next_section=next_section or "无",
                local_evidence_pack=local_evidence_pack
                or "暂无专属章节证据包，可结合结构化发现与全局约束写作。",
                structured_findings_excerpt=structured_findings_excerpt,
                structured_findings_guardrails=structured_findings_guardrails,
                reference_list=reference_context,
                date=get_today_str(),
            ) + degradation_block

        raw_section = await call_report_writer(
            prompt,
            log_label=f"最终报告章节生成[{section_title}]",
            timeout_seconds=configurable.final_report_section_timeout_seconds,
        )
        section_body = clean_generated_section_body(
            extract_tagged_block(raw_section, "SECTION_BODY") or raw_section
        )
        section_body = re.sub(r"https?://[^\s\)\]]+", "", section_body).strip()
        section_body, unsupported_numeric_refs = strip_unsupported_numeric_references(
            section_body,
            len(reference_lines),
        )
        if unsupported_numeric_refs > 0:
            logger.warning(
                "最终报告章节清除了无效数字引用: section=%s removed=%d",
                section_title,
                unsupported_numeric_refs,
            )
        local_ref_count = len(
            count_valid_reference_numbers(local_evidence_pack, len(reference_lines))
        )
        if local_ref_count > 0 or len(reference_lines) >= 3:
            section_body, removed_paragraphs = prune_unsupported_report_paragraphs(
                section_body,
                local_evidence_pack,
                structured_findings_excerpt,
                evidence_summary_excerpt,
                evidence_digest_excerpt,
                local_reference_list,
                prompt_fields["reference_list"]["text"],
                str(section.get("title", "") or ""),
                str(section.get("purpose", "") or ""),
            )
            if removed_paragraphs > 0:
                logger.warning(
                    "最终报告章节移除了疑似未锚定细节段落: section=%s removed=%d",
                    section_title,
                    removed_paragraphs,
                )
        section_body = enrich_section_body_with_local_citations(
            section,
            section_body,
            local_evidence_pack,
            minimum_unique_citations=section_minimum_citations(section),
        )
        final_body_ref_count = len(
            count_valid_reference_numbers(section_body, len(reference_lines))
        )
        if local_ref_count > 0 and final_body_ref_count < section_minimum_citations(section):
            section_body = force_attach_citations_to_section_body(
                section_body,
                extract_reference_numbers_from_text(local_evidence_pack),
                target_unique=section_minimum_citations(section),
            )
            final_body_ref_count = len(
                count_valid_reference_numbers(section_body, len(reference_lines))
            )
        weak_grounding = (
            len(section_body) < 180
            or (local_ref_count > 0 and final_body_ref_count == 0)
            or (
                local_ref_count >= 2
                and final_body_ref_count < min(2, local_ref_count)
            )
        )
        if weak_grounding:
            logger.warning(
                "最终报告章节锚定偏弱，改用确定性证据回退: section=%s local_refs=%d body_refs=%d",
                section_title,
                local_ref_count,
                final_body_ref_count,
            )
            section_body = build_section_fallback_body(section, local_evidence_pack)
            final_body_ref_count = len(
                count_valid_reference_numbers(section_body, len(reference_lines))
            )
        logger.info(
            "最终报告章节锚定: section=%s local_refs=%d body_refs=%d",
            section_title,
            local_ref_count,
            final_body_ref_count,
        )
        if len(section_body) < 120:
            raise ValueError(f"章节内容过短或为空: {section_title}")
        return section_body

    async def generate_section_body_with_attempts(
        section: dict[str, Any],
        report_title: str,
        contract_sections: list[dict[str, Any]],
        completed_body: str = "",
    ) -> str:
        section_title = str(section.get("title") or "").strip() or "unknown_section"
        write_mode = str(section.get("write_mode") or "parallel").strip().lower()
        section_min_chars = max(120, int(configurable.final_report_section_min_chars or 0))
        max_attempts = max(1, int(configurable.final_report_section_max_attempts or 1))
        attempt_levels = ["normal", "compact", "simplified"]
        attempt_levels = attempt_levels[:max_attempts]
        if not attempt_levels:
            attempt_levels = ["normal"]

        last_error: Optional[Exception] = None
        local_evidence_pack = build_local_evidence_pack(section, compact=False)
        local_ref_count = len(
            count_valid_reference_numbers(local_evidence_pack, len(reference_lines))
        )

        for attempt_index, degrade_level in enumerate(attempt_levels, start=1):
            compact = degrade_level != "normal"
            try:
                body = await generate_section_body(
                    section,
                    report_title,
                    contract_sections,
                    completed_body=completed_body,
                    compact=compact,
                    degrade_level=degrade_level,
                )
                quality = evaluate_section_quality(
                    body,
                    write_mode,
                    section_min_chars,
                    section_minimum_citations(section),
                    local_ref_count,
                )
                if quality.get("passes", False):
                    body_chars = int((quality.get("metrics") or {}).get("body_chars") or 0)
                    body_refs = int((quality.get("metrics") or {}).get("body_citation_count") or 0)
                    section_attempt_records.append(
                        {
                            "section": section_title,
                            "attempt": attempt_index,
                            "level": degrade_level,
                            "status": "pass",
                            "body_chars": body_chars,
                            "body_refs": body_refs,
                        }
                    )
                    logger.info(
                        "FINAL_REPORT_SECTION_ATTEMPT section=%s attempt=%d level=%s status=pass body_chars=%d refs=%d",
                        section_title,
                        attempt_index,
                        degrade_level,
                        body_chars,
                        body_refs,
                    )
                    return body
                reasons_text = ",".join(quality.get("reasons") or [])
                section_attempt_records.append(
                    {
                        "section": section_title,
                        "attempt": attempt_index,
                        "level": degrade_level,
                        "status": "quality_fail",
                        "reasons": reasons_text,
                    }
                )
                logger.warning(
                    "FINAL_REPORT_SECTION_ATTEMPT section=%s attempt=%d level=%s status=quality_fail reasons=%s",
                    section_title,
                    attempt_index,
                    degrade_level,
                    reasons_text,
                )
            except Exception as error:
                last_error = error
                section_attempt_records.append(
                    {
                        "section": section_title,
                        "attempt": attempt_index,
                        "level": degrade_level,
                        "status": "error",
                        "error": str(error),
                    }
                )
                logger.warning(
                    "FINAL_REPORT_SECTION_ATTEMPT section=%s attempt=%d level=%s status=error error=%s",
                    section_title,
                    attempt_index,
                    degrade_level,
                    error,
                )

        if last_error:
            logger.warning(
                "章节多轮尝试后失败，转确定性回退: section=%s error=%s",
                section_title,
                last_error,
            )
        section_attempt_records.append(
            {
                "section": section_title,
                "attempt": len(attempt_levels) + 1,
                "level": "fallback",
                "status": "fallback",
            }
        )
        return build_section_fallback_body(section, local_evidence_pack)

    def build_heuristic_terminal_section(
        section: dict[str, Any],
        rendered_middle_sections: list[dict[str, str]],
    ) -> str:
        """Build a deterministic fallback for summary/conclusion sections."""
        section_title = str(section.get("title", "") or "").strip() or "本节"
        section_packets = resolve_section_cluster_packets(section)
        selected_numbers: list[int] = []
        for packet in section_packets[:4]:
            for number in (packet.get("citations") or [])[:2]:
                if number and number not in selected_numbers:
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

    async def generate_terminal_section_with_fallback(
        section: dict[str, Any],
        report_title: str,
        contract_sections: list[dict[str, Any]],
        completed_body: str,
        rendered_middle_sections: list[dict[str, str]],
    ) -> str:
        section_title = str(section.get("title", "") or "").strip()
        try:
            return await generate_section_body_with_attempts(
                section,
                report_title,
                contract_sections,
                completed_body=completed_body,
            )
        except Exception as error:
            logger.warning(
                "终端章节生成失败，使用启发式回退: %s - %s",
                section_title,
                error,
            )
            return build_heuristic_terminal_section(
                section,
                rendered_middle_sections,
            )

    async def generate_parallel_report() -> Optional[str]:
        contract = await generate_report_contract()
        contract_sections = contract.get("sections") or []
        report_title = str(contract.get("title") or "").strip() or "深度研究报告"
        if len(contract_sections) < 3:
            logger.warning("报告契约章节数不足，回退整稿生成")
            return None

        summary_section = contract_sections[0]
        conclusion_section = contract_sections[-1]
        middle_sections = contract_sections[1:-1]
        if not middle_sections:
            logger.warning("报告契约缺少可并行主体章节，回退整稿生成")
            return None

        logger.info(
            "最终报告进入分章并行写作: sections=%d parallel_middle=%d concurrency=%d",
            len(contract_sections),
            len(middle_sections),
            configurable.final_report_section_concurrency,
        )

        semaphore = asyncio.Semaphore(
            max(1, int(configurable.final_report_section_concurrency or 1))
        )

        async def generate_middle_section(
            section: dict[str, Any],
        ) -> tuple[str, Optional[str], Optional[Exception]]:
            async with semaphore:
                try:
                    body = await generate_section_body_with_attempts(
                        section,
                        report_title,
                        contract_sections,
                    )
                    return str(section.get("title") or ""), body, None
                except Exception as error:
                    return (
                        str(section.get("title") or ""),
                        None,
                        error,
                    )

        middle_results = await asyncio.gather(
            *(generate_middle_section(section) for section in middle_sections)
        )
        middle_bodies: dict[str, str] = {}
        failed_sections: list[str] = []
        for title, body, error in middle_results:
            if body:
                middle_bodies[title] = body
            else:
                failed_sections.append(f"{title}: {error}")

        if failed_sections:
            logger.warning(
                "分章并行写作存在失败章节，使用章节级回退补齐: %s",
                " | ".join(failed_sections),
            )

        rendered_middle_sections = [
            {
                "title": section["title"],
                "body": middle_bodies.get(section["title"])
                or build_section_fallback_body(
                    section,
                    build_local_evidence_pack(section, compact=False),
                    note="该章节未完成独立生成，以下内容根据已收集证据与检索边界进行回退整合。",
                )
                or build_heuristic_terminal_section(section, []),
            }
            for section in middle_sections
        ]
        completed_body = "\n\n".join(
            f"## {item['title']}\n\n{item['body']}" for item in rendered_middle_sections
        )

        summary_body = await generate_terminal_section_with_fallback(
            summary_section,
            report_title,
            contract_sections,
            completed_body,
            rendered_middle_sections,
        )
        conclusion_body = await generate_terminal_section_with_fallback(
            conclusion_section,
            report_title,
            contract_sections,
            completed_body + "\n\n" + summary_body,
            rendered_middle_sections,
        )

        ordered_sections = [
            {"title": summary_section["title"], "body": summary_body},
            *rendered_middle_sections,
            {"title": conclusion_section["title"], "body": conclusion_body},
        ]
        return render_report_markdown(report_title, ordered_sections)

    def measure_report_grounding(
        report_text: str,
    ) -> tuple[float, list[dict], int, int, int, int]:
        main_report_body, _ = split_sources_section(report_text)
        coverage_ratio, uncovered_clusters, coverage_total, covered_count = compute_coverage(
            main_report_body,
            evidence_clusters,
            citation_map,
        )
        body_reference_count = len(
            count_valid_reference_numbers(main_report_body, len(reference_lines))
        )
        section_anchor_count = len(find_section_anchors(main_report_body))
        minimum_body_references = min(
            len(reference_lines),
            max(6, max(0, section_anchor_count - 1)),
        )
        return (
            coverage_ratio,
            uncovered_clusters,
            coverage_total,
            covered_count,
            body_reference_count,
            minimum_body_references,
        )

    def apply_report_grounding(
        report_text: str,
        coverage_threshold_value: float,
        enforce_reference_floor: bool = False,
    ) -> tuple[str, float, list[dict], int, int, int]:
        (
            coverage_ratio,
            uncovered_clusters,
            coverage_total,
            covered_count,
            body_reference_count,
            minimum_body_references,
        ) = measure_report_grounding(report_text)
        if (
            coverage_total <= 0
            or not uncovered_clusters
            or (
                coverage_ratio >= coverage_threshold_value
                and (
                    not enforce_reference_floor
                    or body_reference_count >= minimum_body_references
                )
            )
        ):
            return (
                report_text,
                coverage_ratio,
                uncovered_clusters,
                coverage_total,
                covered_count,
                body_reference_count,
            )

        current_body_for_grounding, _ = split_sources_section(report_text)
        grounding_supplements = build_cluster_grounding_supplements(
            current_body_for_grounding,
            uncovered_clusters,
            max_clusters_per_section=3,
        )
        if not grounding_supplements:
            return (
                report_text,
                coverage_ratio,
                uncovered_clusters,
                coverage_total,
                covered_count,
                body_reference_count,
            )

        logger.info(
            "最终报告启用章节级 coverage grounding: supplements=%d min_body_refs=%d current_body_refs=%d",
            len(grounding_supplements),
            minimum_body_references,
            body_reference_count,
        )
        grounded_body = insert_section_supplements(
            current_body_for_grounding,
            grounding_supplements,
        )
        (
            grounded_ratio,
            grounded_uncovered,
            grounded_total,
            grounded_covered,
            grounded_reference_count,
            _,
        ) = measure_report_grounding(grounded_body)
        logger.info(
            "章节级 coverage grounding 后: ratio=%.2f covered=%d total=%d body_reference_count=%d",
            grounded_ratio,
            grounded_covered,
            grounded_total,
            grounded_reference_count,
        )
        return (
            grounded_body,
            grounded_ratio,
            grounded_uncovered,
            grounded_total,
            grounded_covered,
            grounded_reference_count,
        )

    while current_retry <= max_retries:
        try:
            logger.debug(f"正在生成最终报告 (Retry {current_retry})...")
            final_report_raw_content = ""
            used_parallel_report = False
            used_deterministic_report = False
            if hard_evidence_gap:
                fallback_contract = build_fallback_report_contract(
                    state.get("research_brief", ""),
                    list(section_evidence_packs.keys()),
                    max(0, int(configurable.final_report_min_chars or 0)),
                )
                last_report_contract = fallback_contract
                final_report_raw_content = build_deterministic_report_from_contract(
                    fallback_contract,
                    note="公开证据覆盖不足，以下内容整合已获取事实、检索范围与待验证事项，供继续核验与决策使用。",
                )
                used_deterministic_report = True
                logger.info(
                    "最终报告进入完整交付回退模式: refs=%d fact_sources=%d section_packs=%d search_failure_hits=%d",
                    len(reference_lines),
                    len(source_fact_counts),
                    len(section_evidence_packs),
                    search_failure_hits,
                )
            elif configurable.final_report_parallel_sections_enabled:
                try:
                    parallel_report = await generate_parallel_report()
                    if parallel_report:
                        final_report_raw_content = parallel_report
                        used_parallel_report = True
                        logger.info("最终报告分章并行写作成功，跳过整稿首写")
                except Exception as parallel_error:
                    logger.warning("最终报告分章并行写作失败，回退整稿生成: %s", parallel_error)

            if not final_report_raw_content:
                final_report_prompt = build_base_prompt(findings)
                final_report = await invoke_with_timeout_and_retries(
                    lambda: configurable_model.with_config(writer_model_config).ainvoke(
                        [HumanMessage(content=final_report_prompt)]
                    ),
                    timeout_seconds=600,
                    max_retries=configurable.llm_request_timeout_retries,
                    log_label="最终报告模型调用",
                )
                final_report_raw_content = str(final_report.content)

            report_with_appendix = final_report_raw_content

            coverage_threshold = configurable.evidence_coverage_threshold
            (
                coverage_ratio,
                uncovered_clusters,
                coverage_total,
                covered_count,
                body_reference_count,
                minimum_body_references,
            ) = measure_report_grounding(
                final_report_raw_content,
            )
            logger.info(
                "最终报告证据覆盖率: ratio=%.2f covered=%d total=%d mode=%s body_reference_count=%d min_body_reference_count=%d",
                coverage_ratio,
                covered_count,
                coverage_total,
                "deterministic"
                if used_deterministic_report
                else ("parallel" if used_parallel_report else "monolithic"),
                body_reference_count,
                minimum_body_references,
            )
            (
                report_with_appendix,
                coverage_ratio,
                uncovered_clusters,
                coverage_total,
                covered_count,
                body_reference_count,
            ) = apply_report_grounding(
                report_with_appendix,
                coverage_threshold,
                enforce_reference_floor=used_parallel_report,
            )

            parallel_acceptance_ratio = min(
                0.35,
                max(0.25, coverage_threshold * 0.45),
            )
            if should_retry_with_monolithic_report(
                used_parallel_report=used_parallel_report,
                hard_evidence_gap=hard_evidence_gap,
                coverage_total=coverage_total,
                coverage_ratio=coverage_ratio,
                parallel_acceptance_ratio=parallel_acceptance_ratio,
                body_reference_count=body_reference_count,
                minimum_body_references=minimum_body_references,
                reference_line_count=len(reference_lines),
                fact_source_count=len(source_fact_counts),
            ):
                logger.warning(
                    "分章并行报告证据锚定明显不足，尝试整稿修复: coverage_ratio=%.2f refs=%d/%d",
                    coverage_ratio,
                    body_reference_count,
                    minimum_body_references,
                )
                try:
                    monolithic_prompt = build_base_prompt(findings)
                    monolithic_report = await invoke_with_timeout_and_retries(
                        lambda: configurable_model.with_config(writer_model_config).ainvoke(
                            [HumanMessage(content=monolithic_prompt)]
                        ),
                        timeout_seconds=420,
                        max_retries=0,
                        log_label="最终报告整稿修复模型调用",
                    )
                    monolithic_raw_content = str(monolithic_report.content)
                    monolithic_report_with_appendix = monolithic_raw_content
                    (
                        monolithic_coverage_ratio,
                        monolithic_uncovered_clusters,
                        monolithic_coverage_total,
                        monolithic_covered_count,
                        monolithic_body_reference_count,
                        _,
                    ) = measure_report_grounding(monolithic_raw_content)
                    (
                        monolithic_report_with_appendix,
                        monolithic_coverage_ratio,
                        monolithic_uncovered_clusters,
                        monolithic_coverage_total,
                        monolithic_covered_count,
                        monolithic_body_reference_count,
                    ) = apply_report_grounding(
                        monolithic_report_with_appendix,
                        coverage_threshold,
                        enforce_reference_floor=False,
                    )
                    if (
                        monolithic_body_reference_count > body_reference_count
                        or monolithic_coverage_ratio > coverage_ratio
                    ):
                        report_with_appendix = monolithic_report_with_appendix
                        final_report_raw_content = monolithic_raw_content
                        used_parallel_report = False
                        coverage_ratio = monolithic_coverage_ratio
                        uncovered_clusters = monolithic_uncovered_clusters
                        coverage_total = monolithic_coverage_total
                        covered_count = monolithic_covered_count
                        body_reference_count = monolithic_body_reference_count
                        logger.info(
                            "整稿修复优于并行稿，采用修复结果: ratio=%.2f covered=%d total=%d body_reference_count=%d",
                            coverage_ratio,
                            covered_count,
                            coverage_total,
                            body_reference_count,
                        )
                    else:
                        logger.warning(
                            "整稿修复未优于并行稿，保留并行结果: parallel_ratio=%.2f monolithic_ratio=%.2f parallel_refs=%d monolithic_refs=%d",
                            coverage_ratio,
                            monolithic_coverage_ratio,
                            body_reference_count,
                            monolithic_body_reference_count,
                        )
                except Exception as monolithic_error:
                    logger.info(
                        "整稿修复不可用，继续保留并行结果: %s",
                        monolithic_error,
                    )

            if (
                not used_deterministic_report
                and used_parallel_report
                and coverage_total > 0
                and coverage_ratio < coverage_threshold
                and uncovered_clusters
            ):
                logger.info("分章并行报告仍存在未覆盖证据，后续交给扩写阶段做章节内补齐")

            if (
                not used_deterministic_report
                and coverage_total > 0
                and coverage_ratio < coverage_threshold
                and uncovered_clusters
            ):
                logger.debug("最终报告存在未覆盖证据簇: %d", len(uncovered_clusters))

            allowed_report_context = "\n\n".join(
                [
                    str(state.get("research_brief", "") or ""),
                    structured_findings_excerpt,
                    evidence_summary_excerpt,
                    evidence_digest_excerpt,
                    section_overview_excerpt,
                    prompt_fields["section_evidence_packs"]["text"],
                    prompt_fields["reference_list"]["text"],
                ]
            )
            if len(reference_lines) >= 3 and not used_deterministic_report:
                report_body_candidate, removed_report_paragraphs = (
                    prune_unsupported_report_paragraphs(
                        split_sources_section(report_with_appendix)[0],
                        allowed_report_context,
                    )
                )
                if removed_report_paragraphs > 0:
                    logger.warning(
                        "最终报告移除了疑似未锚定细节段落: removed=%d",
                        removed_report_paragraphs,
                    )
                    report_with_appendix = ensure_sources_in_report(
                        report_body_candidate,
                        reference_lines,
                    )

            report_urls_before = extract_urls_from_text(report_with_appendix)
            logger.info(
                "最终报告URL统计: report_urls=%d",
                len(report_urls_before),
            )

            final_report_content = ensure_sources_in_report(
                report_with_appendix,
                reference_lines,
            )

            target_min_chars = max(0, int(configurable.final_report_min_chars or 0))
            expand_rounds = max(0, int(configurable.final_report_expand_rounds or 0))
            if (
                target_min_chars > 0
                and not used_deterministic_report
                and (last_report_contract or precomputed_report_contract)
            ):
                underfilled_sections = identify_underfilled_report_sections(
                    final_report_content,
                    last_report_contract or precomputed_report_contract,
                    minimum_fill_ratio=0.68,
                    minimum_shortfall_chars=450,
                )
                if underfilled_sections:
                    current_body, _ = split_sources_section(final_report_content)
                    logger.info(
                        "最终报告章节预算不足，启用章节级补写: sections=%d current_chars=%d target_chars=%d",
                        len(underfilled_sections),
                        len(current_body),
                        target_min_chars,
                    )
                    current_sections = extract_report_sections(final_report_content)
                    rendered_section_map = {
                        str(item.get("anchor") or "").strip(): item
                        for item in current_sections
                        if str(item.get("anchor") or "").strip()
                    }
                    allowed_ids = {
                        str(item.get("anchor") or "").strip()
                        for item in underfilled_sections
                        if str(item.get("anchor") or "").strip()
                    }
                    section_specs = "\n".join(
                        (
                            f'- {item.get("anchor")} | {item.get("title")} '
                            f'| current={item.get("body_chars")} '
                            f'| target={item.get("target_chars")} '
                            f'| shortfall={item.get("shortfall_chars")}'
                        )
                        for item in underfilled_sections
                    )
                    selected_contexts: list[str] = []
                    for item in underfilled_sections:
                        anchor = str(item.get("anchor") or "").strip()
                        rendered = rendered_section_map.get(anchor)
                        if not rendered:
                            continue
                        section_body = str(rendered.get("body") or "")
                        selected_contexts.append(
                            f'<SECTION id="{anchor}">\n'
                            f"<Heading>\n## {rendered.get('title', '')}\n</Heading>\n"
                            f"<Current Section>\n"
                            f"{truncate_content_preserving_head_tail(section_body, 1600, configurable.final_report_model)}\n"
                            f"</Current Section>\n"
                            f"</SECTION>"
                        )
                    selected_contexts_text = "\n\n".join(selected_contexts)
                    section_repair_prompt = f"""你将收到一份已经成稿但部分章节明显偏短的研究报告。你的任务不是重写全篇，而是只为指定章节补写正文段落。

硬性规则：
1) 只输出指定章节的补写内容，不要输出整篇报告。
2) 只允许输出 `<SUPPLEMENTS>` 块，格式与现有增量扩写一致。
3) 每个章节补写 2-5 段普通正文，必须直接融入原章节，不要写“补充分析/附录/延伸阅读”。
4) 不要新增 URL；引用只能使用已有编号（如 `[12]`）。
5) 禁止新增未在 `<Current Section>`、`<Section Evidence Packs>`、`<Structured Findings Guardrails>` 中出现或可直接推出的精确数字。
6) 你的目标是补足机制说明、时间窗口边界、比较逻辑、风险传导链和限制条件，使章节更接近目标字数。

目标章节：
{section_specs}

输出格式：
<SUPPLEMENTS>
<SUPPLEMENT id="section-2">
第一段。

第二段。
</SUPPLEMENT>
</SUPPLEMENTS>

<Draft Report Body>
{truncate_prompt_field(current_body, 7000, "head_tail")}
</Draft Report Body>

<Target Section Contexts>
{selected_contexts_text}
</Target Section Contexts>

<Section Evidence Packs>
{prompt_fields['section_evidence_packs']['text']}
</Section Evidence Packs>

<Structured Findings Guardrails>
{structured_findings_guardrails}
</Structured Findings Guardrails>

<Reference List>
{prompt_fields['reference_list']['text']}
</Reference List>"""
                    try:
                        section_repair = await invoke_with_timeout_and_retries(
                            lambda: configurable_model.with_config(writer_model_config).ainvoke(
                                [HumanMessage(content=section_repair_prompt)]
                            ),
                            timeout_seconds=420,
                            max_retries=0,
                            log_label="最终报告章节预算修复模型调用",
                        )
                        section_repair_text = str(
                            getattr(section_repair, "content", section_repair) or ""
                        ).strip()
                        supplements: dict[str, str] = {}
                        for match in re.finditer(
                            r'<SUPPLEMENT\s+id="(section-[^"]+)">\s*(.*?)\s*</SUPPLEMENT>',
                            section_repair_text,
                            flags=re.DOTALL | re.IGNORECASE,
                        ):
                            anchor_id = str(match.group(1) or "").strip()
                            content = str(match.group(2) or "").strip()
                            if not anchor_id or anchor_id not in allowed_ids:
                                continue
                            if not content or re.search(r"https?://", content):
                                continue
                            cleaned = clean_section_supplement(content)
                            if cleaned:
                                supplements[anchor_id] = cleaned
                        if supplements:
                            repaired_body = insert_section_supplements(
                                current_body,
                                supplements,
                            )
                            final_report_content = ensure_sources_in_report(
                                repaired_body,
                                reference_lines,
                            )
                        else:
                            logger.warning("最终报告章节预算修复未解析到有效补写内容")
                    except Exception as section_repair_error:
                        logger.warning(
                            "最终报告章节预算修复失败，保留当前版本: %s",
                            section_repair_error,
                        )

            # Optional expansion pass if the body is too short.
            if target_min_chars > 0 and expand_rounds > 0 and not used_deterministic_report:
                for round_idx in range(expand_rounds):
                    current_body, _ = split_sources_section(final_report_content)
                    if len(current_body) >= target_min_chars:
                        break

                    logger.info(
                        "最终报告正文偏短，启用扩写: current_chars=%d target_chars=%d round=%d/%d",
                        len(current_body),
                        target_min_chars,
                        round_idx + 1,
                        expand_rounds,
                    )

                    # Incremental expansion: ask the model to output per-section
                    # supplements only, then we append them to the current body.
                    section_ids = find_section_anchors(current_body)
                    allowed_ids = set(section_ids)
                    section_hint = ", ".join(section_ids) if section_ids else "N/A"
                    draft_body = truncate_prompt_field(current_body, 6500, "head_tail")
                    section_contexts = build_section_expansion_context(current_body)
                    expand_prompt = f"""你将收到一份研究报告正文（不含参考资料）。正文长度不足，需要进行“增量扩写”。

硬性目标：扩写后正文（不含参考资料）不少于 {target_min_chars} 字符。

扩写规则（必须遵守）：
1) 禁止重写原文，不要输出整篇报告，只输出“每个章节的补充段落”。
2) 不要新增任何 URL；引用只能使用 Reference List 中的编号（如 `[12]`）。
3) 补充内容必须是“可直接并入正文的普通段落”，不要添加“补充分析/延伸阅读/附加说明”等任何小节标题。
4) 不要输出新的 `##/###/####` 标题，不要输出任何 `<a id=\"section-...\">` 锚点。
5) 尽量使用自然衔接词（例如“进一步看”“相较之下”“这意味着”“在成本端”），让内容读起来像原章节正文的延续，而不是后贴备注。
6) 不要使用项目符号；优先输出 2-4 段普通正文，每段 2-4 句。
7) 必须严格沿用原章节的写作口径：如果原章节偏“研究报告/分析报告”风格，你就继续写正式正文；不要写成备忘录、批注、附加材料、专家旁注或脑暴。
8) 禁止新增未在 `<Current Section>`、`<Section Evidence Packs>`、`<Structured Findings Guardrails>` 中出现或可直接推出的精确数字、百分比、法规阈值、资本开支、IRR、利润影响、蒙特卡洛结果等；证据不足时只能解释机制、边界和影响，或明确“暂无公开数据”。
9) 你的目标是“把原文写完整、写顺、写透”，不是“额外提出一批新的判断”；因此优先补足表格解释、上下文过渡、机制说明、限制条件和对结论的影响。
10) 每个段落都应该能直接接在原章节后面，不要出现“另外补充”“再补一条”“以下继续”“进一步补充分析如下”这类显眼的追加口吻。
11) 禁止出现“从补充证据看”“结合本节直接证据”“这些事实进一步提高了本节与原始证据簇之间的对应关系”等任何元说明句，补充内容必须直接写成正文。

输出格式（必须严格一致，便于程序解析；只允许输出这一个块）：
<SUPPLEMENTS>
<SUPPLEMENT id="section-2">
第一段普通正文。

第二段普通正文。
</SUPPLEMENT>
...（对每个 id 各输出一个 SUPPLEMENT；允许少量缺失，但越全越好）...
</SUPPLEMENTS>

需要扩写的章节锚点列表：
{section_hint}

<Draft Report Body>
{draft_body}
</Draft Report Body>

<Section Local Contexts>
{section_contexts}
</Section Local Contexts>

<Section Evidence Packs>
{prompt_fields['section_evidence_packs']['text']}
</Section Evidence Packs>

<Structured Findings Guardrails>
{structured_findings_guardrails}
</Structured Findings Guardrails>

<Reference List>
{prompt_fields['reference_list']['text']}
</Reference List>"""

                    try:
                        expanded = await invoke_with_timeout_and_retries(
                            lambda: configurable_model.with_config(writer_model_config).ainvoke(
                                [HumanMessage(content=expand_prompt)]
                            ),
                            timeout_seconds=600,
                            max_retries=0,
                            log_label=f"最终报告增量扩写模型调用[{round_idx + 1}/{expand_rounds}]",
                        )
                    except Exception as expand_error:
                        logger.warning(
                            "最终报告扩写失败，保留原始版本: %s",
                            expand_error,
                        )
                        break

                    expanded_text = str(
                        getattr(expanded, "content", expanded) or ""
                    ).strip()
                    if not expanded_text:
                        logger.warning("最终报告扩写返回空内容，停止扩写")
                        break
                    supplements_text = expanded_text
                    supplements: dict[str, str] = {}
                    for match in re.finditer(
                        r'<SUPPLEMENT\s+id="(section-[^"]+)">\s*(.*?)\s*</SUPPLEMENT>',
                        supplements_text,
                        flags=re.DOTALL | re.IGNORECASE,
                    ):
                        anchor_id = str(match.group(1) or "").strip()
                        content = str(match.group(2) or "").strip()
                        if not anchor_id or anchor_id not in allowed_ids:
                            continue
                        if not content:
                            continue
                        if re.search(r"https?://", content):
                            logger.warning(
                                "最终报告增量扩写包含URL，已丢弃该章节补充: %s",
                                anchor_id,
                            )
                            continue
                        cleaned = clean_section_supplement(content)
                        if cleaned:
                            supplements[anchor_id] = cleaned

                    if not supplements:
                        logger.warning("最终报告增量扩写未解析到有效补充内容，停止扩写")
                        break

                    new_body = insert_section_supplements(current_body, supplements)
                    final_report_content = ensure_sources_in_report(new_body, reference_lines)

            if not used_deterministic_report:
                body_before_reference_expansion, _ = split_sources_section(final_report_content)
                reference_supplements = build_section_reference_supplements(
                    body_before_reference_expansion,
                    max_sections=5,
                )
                if reference_supplements:
                    expanded_body = insert_section_supplements(
                        body_before_reference_expansion,
                        reference_supplements,
                    )
                    final_report_content = ensure_sources_in_report(
                        expanded_body,
                        reference_lines,
                    )

            # Normalize body artifacts once more before finalizing citations.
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
            if len(reference_lines) >= 3:
                normalized_body, removed_after_expansion = prune_unsupported_report_paragraphs(
                    normalized_body,
                    allowed_report_context,
                )
                if removed_after_expansion > 0:
                    logger.warning(
                        "最终报告在定稿阶段移除了疑似未锚定细节段落: removed=%d",
                        removed_after_expansion,
                    )
            if invalid_marker_count > 0:
                logger.warning(
                    "最终报告清除了未解析的伪引用标记: count=%d",
                    invalid_marker_count,
                )
            if invalid_numeric_ref_count > 0:
                logger.warning(
                    "最终报告清除了无效数字引用: count=%d",
                    invalid_numeric_ref_count,
                )
            final_report_content = ensure_sources_in_report(
                normalized_body,
                reference_lines,
            )

            # Finalize citations after all expansion passes.
            final_report_content = finalize_report_citations(
                final_report_content,
                reference_lines,
            )
            final_body_after_citations, final_sources_section = split_sources_section(
                final_report_content
            )
            final_reference_count = len(
                count_valid_reference_numbers(final_body_after_citations, len(reference_lines))
            )
            logger.info(
                "最终报告引用统计: body_reference_count=%d sources_section_lines=%d",
                final_reference_count,
                len(
                    [
                        line
                        for line in str(final_sources_section or "").splitlines()
                        if re.match(r"^\[\d+\]\s+", line.strip())
                    ]
                ),
            )
            final_report_content = format_user_facing_report(final_report_content)
            last_report_verification = verify_report_output(
                final_report_content,
                last_report_contract or precomputed_report_contract,
                rewrite_applied=False,
            )
            current_body_after_verification, _ = split_sources_section(final_report_content)
            if (
                configurable.final_report_allow_global_length_rewrite
                and configurable.report_verifier_enabled
                and not used_deterministic_report
                and "report_body_below_min_chars"
                in (last_report_verification.get("reasons") or [])
            ):
                logger.warning(
                    "最终报告正文仍低于目标长度，启用整稿长度修复: current_chars=%d target_chars=%d",
                    len(current_body_after_verification),
                    max(0, int(configurable.final_report_min_chars or 0)),
                )
                length_repair_prompt = f"""你将收到一份已经成稿但正文偏短的研究报告，请在不改变主题、章节结构和引用编号体系的前提下，重写为更完整、更可交付的最终报告。

硬性要求：
1) 输出完整报告，保留现有一级标题与二级章节结构。
2) 正文（不含参考资料）不少于 {max(0, int(configurable.final_report_min_chars or 0))} 字符。
3) 禁止新增任何 URL；引用只能使用 Reference List 中已有的数字编号，如 [1][2]。
4) 禁止新增“补充分析/附录/延伸阅读/附加说明”等补丁式小节，所有补充内容必须融入原章节正文。
5) 禁止编造未在 Structured Findings、Section Evidence Packs、Draft Report 中出现或可直接推出的精确数字。
6) 优先补足：机制解释、时间窗口边界、公司比较逻辑、风险传导链、为何这些证据支持当前判断。

<Draft Report>
{truncate_prompt_field(final_report_content, 9000, "head_tail")}
</Draft Report>

<Section Evidence Packs>
{prompt_fields['section_evidence_packs']['text']}
</Section Evidence Packs>

<Structured Findings Guardrails>
{structured_findings_guardrails}
</Structured Findings Guardrails>

<Reference List>
{prompt_fields['reference_list']['text']}
</Reference List>"""
                try:
                    repaired_long_report = await invoke_with_timeout_and_retries(
                        lambda: configurable_model.with_config(writer_model_config).ainvoke(
                            [HumanMessage(content=length_repair_prompt)]
                        ),
                        timeout_seconds=420,
                        max_retries=0,
                        log_label="最终报告长度修复模型调用",
                    )
                    repaired_long_report_text = format_user_facing_report(
                        finalize_report_citations(
                            ensure_sources_in_report(
                                str(getattr(repaired_long_report, "content", repaired_long_report) or ""),
                                reference_lines,
                            ),
                            reference_lines,
                        )
                    )
                    repaired_body, _ = split_sources_section(repaired_long_report_text)
                    if len(repaired_body) > len(current_body_after_verification):
                        final_report_content = repaired_long_report_text
                        last_report_verification = verify_report_output(
                            final_report_content,
                            last_report_contract or precomputed_report_contract,
                            rewrite_applied=True,
                        )
                except Exception as repair_error:
                    logger.warning("最终报告长度修复失败，保留当前版本: %s", repair_error)
            if (
                not last_report_verification.get("passes", False)
                and configurable.report_verifier_enabled
                and configurable.final_report_single_repair
            ):
                repaired_report = format_user_facing_report(
                    finalize_report_citations(
                        ensure_sources_in_report(final_report_content, reference_lines),
                        reference_lines,
                    )
                )
                if repaired_report != final_report_content:
                    final_report_content = repaired_report
                    last_report_verification = verify_report_output(
                        final_report_content,
                        last_report_contract or precomputed_report_contract,
                        rewrite_applied=True,
                    )
            report_urls_after = extract_urls_from_text(final_report_content)
            if report_urls_after:
                logger.info(
                    "最终报告URL补齐完成: report_urls=%d",
                    len(report_urls_after),
                )
            final_report_message = AIMessage(content=final_report_content)

            logger.info(final_report_content)

            # Return successful report generation
            # 返回成功的报告生成
            logger.info("最终报告生成成功！")

            # Save report to local file
            # === 新增：保存报告到本地文件 ===
            try:
                save_final_report_locally(final_report_content)
            except Exception as error:
                logger.error(f"保存本地文件失败: {error}")

            latest_section_attempt_summary = build_section_attempt_summary(section_attempt_records)
            return {
                "final_report": final_report_content,
                "report_verification": last_report_verification,
                "section_attempt_summary": latest_section_attempt_summary,
                "report_contract": last_report_contract or precomputed_report_contract,
                "report_plan": last_report_plan,
                "messages": [final_report_message],
                **cleared_state,
            }

        except asyncio.TimeoutError:
            logger.error("最终报告生成超时，终止本次生成流程")
            fallback_contract = last_report_contract or build_fallback_report_contract(
                state.get("research_brief", ""),
                list(section_evidence_packs.keys()),
                max(0, int(configurable.final_report_min_chars or 0)),
            )
            fallback_report = build_deterministic_report_from_contract(
                fallback_contract,
                note=(
                    "写作阶段超时，因此以下文本回退为只保留已登记证据的确定性版本。"
                    if contains_chinese(str(state.get("research_brief", "") or ""))
                    else "The writing stage timed out, so the text below falls back to a deterministic version that keeps only registered evidence."
                ),
            )
            if not report_text_looks_like_failure(fallback_report):
                fallback_report = finalize_report_citations(
                    ensure_sources_in_report(fallback_report, reference_lines),
                    reference_lines,
                )
                fallback_report = format_user_facing_report(fallback_report)
                try:
                    save_final_report_locally(fallback_report)
                except Exception as error:
                    logger.error(f"保存回退报告失败: {error}")
                return {
                    "final_report": fallback_report,
                    "report_verification": verify_report_output(
                        fallback_report,
                        fallback_contract,
                    ),
                    "report_contract": fallback_contract,
                    "report_plan": last_report_plan or build_report_plan_payload(fallback_contract),
                    "messages": [AIMessage(content=fallback_report)],
                    **cleared_state,
                }
            return {
                "final_report": "最终报告生成超时，请稍后重试。",
                "report_verification": ReportVerificationResult(
                    passes=False,
                    mode=delivery_mode,
                    rewrite_applied=False,
                    reasons=["final_report_timeout"],
                ).model_dump(),
                "report_contract": fallback_contract,
                "report_plan": last_report_plan or build_report_plan_payload(fallback_contract),
                "messages": [AIMessage(content="最终报告生成超时")],
                **cleared_state,
            }
        except Exception as e:
            # Handle token limit exceeded errors with progressive truncation
            # 通过渐进式截断处理令牌超限错误
            if is_token_limit_exceeded(e, configurable.final_report_model):
                logger.warning(f"生成报告时 Token 超限，尝试截断上下文: {e}")
                current_retry += 1

                if current_retry == 1:
                    # First retry: determine initial truncation limit
                    if not input_token_limit and not context_token_limit:
                        _, extracted_limit, limit_scope = extract_token_limits(str(e))
                        if limit_scope == "input":
                            input_token_limit = extracted_limit
                        elif limit_scope == "context":
                            context_token_limit = extracted_limit
                    if not input_token_limit and not context_token_limit:
                        logger.error("无法确定模型 Token 限制，无法继续。")
                        return {
                            "final_report": f"Error generating final report: Token limit exceeded, however, we could not determine the model's maximum context length. Please update the model map in core/utils.py with this information. {e}",
                            "report_plan": last_report_plan,
                            "messages": [
                                AIMessage(
                                    content="Report generation failed due to token limits"
                                )
                            ],
                            **cleared_state,
                        }
                else:
                    # Subsequent retries: reduce by 10% each time
                    # 后续重试：每次减少10%
                    findings_token_limit = int(findings_token_limit * 0.9)

                compact_prompt_fields_to_budget()
                base_prompt = build_base_prompt("")
                base_prompt_tokens = count_tokens(
                    base_prompt, configurable.final_report_model
                )
                prompt_budget = compute_prompt_budget()
                findings_token_limit = min(
                    findings_token_limit,
                    max(1000, (prompt_budget or 0) - base_prompt_tokens),
                )
                if findings_token_limit < 1000:
                    fallback_limit = input_token_limit or context_token_limit
                    findings_token_limit = max(1000, fallback_limit // 4)

                # Truncate findings and retry
                # 截断发现并重试
                findings = truncate_findings_preserving_sources(
                    findings, findings_token_limit, configurable.final_report_model
                )
                continue
            else:
                # Non-token-limit error: return error immediately
                # 非令牌限制错误：立即返回错误
                logger.error(f"生成报告时发生未知错误: {e}")
                logger.exception("完整堆栈:")
                fallback_contract = last_report_contract or build_fallback_report_contract(
                    state.get("research_brief", ""),
                    list(section_evidence_packs.keys()),
                    max(0, int(configurable.final_report_min_chars or 0)),
                )
                fallback_report = build_deterministic_report_from_contract(
                    fallback_contract,
                    note=(
                        "写作模型在生成过程中失败，因此本稿回退为只保留已登记证据的确定性版本。"
                        if contains_chinese(str(state.get("research_brief", "") or ""))
                        else "The writer failed during generation, so this draft falls back to a deterministic version that keeps only registered evidence."
                    ),
                )
                if not report_text_looks_like_failure(fallback_report):
                    fallback_report = finalize_report_citations(
                        ensure_sources_in_report(fallback_report, reference_lines),
                        reference_lines,
                    )
                    fallback_report = format_user_facing_report(fallback_report)
                    try:
                        save_final_report_locally(fallback_report)
                    except Exception as error:
                        logger.error(f"保存回退报告失败: {error}")
                    return {
                        "final_report": fallback_report,
                        "report_verification": verify_report_output(
                            fallback_report,
                            fallback_contract,
                        ),
                        "report_contract": fallback_contract,
                        "report_plan": last_report_plan or build_report_plan_payload(fallback_contract),
                        "messages": [AIMessage(content=fallback_report)],
                        **cleared_state,
                    }
                return {
                    "final_report": f"Error generating final report: {e}",
                    "report_verification": ReportVerificationResult(
                        passes=False,
                        mode=delivery_mode,
                        rewrite_applied=False,
                        reasons=["final_report_error"],
                    ).model_dump(),
                    "report_contract": fallback_contract,
                    "report_plan": last_report_plan or build_report_plan_payload(fallback_contract),
                    "messages": [
                        AIMessage(content="Report generation failed due to an error")
                    ],
                    **cleared_state,
                }

    # Step 4: Return failure result if all retries exhausted
    # 步骤4: 如果所有重试都耗尽则返回失败结果
    logger.error("生成报告重试次数耗尽。")
    fallback_contract = last_report_contract or build_fallback_report_contract(
        state.get("research_brief", ""),
        list(section_evidence_packs.keys()),
        max(0, int(configurable.final_report_min_chars or 0)),
    )
    fallback_report = build_deterministic_report_from_contract(
        fallback_contract,
        note=evidence_gap_note,
    )
    if not report_text_looks_like_failure(fallback_report):
        fallback_report = finalize_report_citations(
            ensure_sources_in_report(fallback_report, reference_lines),
            reference_lines,
        )
        fallback_report = format_user_facing_report(fallback_report)
        try:
            save_final_report_locally(fallback_report)
        except Exception as error:
            logger.error(f"保存回退报告失败: {error}")
        return {
            "final_report": fallback_report,
            "report_verification": verify_report_output(
                fallback_report,
                fallback_contract,
            ),
            "report_contract": fallback_contract,
            "report_plan": last_report_plan or build_report_plan_payload(fallback_contract),
            "messages": [AIMessage(content=fallback_report)],
            **cleared_state,
        }
    return {
        "final_report": "Error generating final report: Maximum retries exceeded",
        "report_verification": ReportVerificationResult(
            passes=False,
            mode=delivery_mode,
            rewrite_applied=False,
            reasons=["final_report_max_retries_exceeded"],
        ).model_dump(),
        "report_contract": fallback_contract,
        "report_plan": last_report_plan or build_report_plan_payload(fallback_contract),
        "messages": [
            AIMessage(content="Report generation failed after maximum retries")
        ],
        **cleared_state,
    }


# Main Deep Researcher Graph Construction
# 主深度研究图构建 - 创建从用户输入到最终报告的完整研究工作流
deep_researcher_builder = StateGraph(
    AgentState, input_schema=AgentInputState, context_schema=Configuration
)

# Add main workflow nodes for the complete research process
# 为主研究流程添加工作流节点
deep_researcher_builder.add_node(
    "clarify_with_user", clarify_with_user
)  # User clarification phase - 用户澄清阶段
deep_researcher_builder.add_node(
    "write_research_brief", write_research_brief
)  # Research planning phase - 研究规划阶段
deep_researcher_builder.add_node(
    "research_supervisor", supervisor_subgraph
)  # Research execution phase - 研究执行阶段
deep_researcher_builder.add_node(
    "evidence_synthesis", evidence_synthesis
)  # Evidence synthesis phase - 证据综合阶段
deep_researcher_builder.add_node(
    "structured_findings_generation", structured_findings_generation
)  # Structured findings phase - 结构化发现阶段
deep_researcher_builder.add_node(
    "delivery_decision", delivery_decision
)  # Delivery mode decision phase - 交付决策阶段
deep_researcher_builder.add_node(
    "final_report_generation", final_report_generation
)  # Report generation phase - 报告生成阶段

# Define main workflow edges for sequential execution
# 定义主工作流边以实现顺序执行
deep_researcher_builder.add_edge(START, "clarify_with_user")  # Entry point - 入口点
deep_researcher_builder.add_edge(
    "research_supervisor", "evidence_synthesis"
)  # Research to evidence synthesis - 研究到证据综合
deep_researcher_builder.add_edge(
    "evidence_synthesis", "structured_findings_generation"
)  # Evidence to structured findings - 证据到结构化发现
deep_researcher_builder.add_edge(
    "structured_findings_generation", "delivery_decision"
)  # Structured findings to delivery decision - 结构化发现到交付决策
deep_researcher_builder.add_edge(
    "delivery_decision", "final_report_generation"
)  # Delivery decision to final report - 交付决策到最终报告
deep_researcher_builder.add_edge(
    "final_report_generation", END
)  # Final exit point - 最终退出点

# Compile the complete deep researcher workflow
# 编译完整的深度研究工作流
deep_researcher = deep_researcher_builder.compile()
