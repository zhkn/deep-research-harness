"""Final-report node for the top-level Deep Research graph.

顶层研究图中的最终报告生成节点。
"""

import asyncio
import json
import logging
import re
from functools import partial
from typing import Any, Optional

from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage, get_buffer_string
from langchain_core.runnables import RunnableConfig

from core.configuration import Configuration
from core.model_clients import (
    get_api_key_for_model,
    get_model_input_token_limit,
    get_model_token_limit,
    invoke_with_timeout_and_retries,
    is_token_limit_exceeded,
)
from core.shared_utils import (
    coerce_optional_dict,
    get_today_str,
    normalize_mode_name,
)
from core.state import AgentState, ReportVerificationResult
from core.token_utils import (
    count_tokens,
    truncate_content_preserving_head_tail,
)
from pipeline.final_report_budget import (
    compute_prompt_budget,
    compute_safety_tokens,
    extract_token_limits,
)
from pipeline.final_report_planning import build_report_blueprint
from pipeline.final_report_text import (
    clean_section_supplement,
    contains_chinese,
    insert_section_supplements,
    prune_unsupported_report_paragraphs,
    split_sources_section,
    strip_invalid_inline_reference_markers,
    strip_report_body_artifacts,
)
from pipeline.final_report_sources import (
    align_evidence_digest_citations,
    build_citation_registry,
    build_section_evidence_packs,
    build_section_evidence_text,
    clean_source_registry,
    extract_reference_numbers,
    finalize_report_citations,
    prepare_final_report_source_context,
    rank_source_registry,
    resolve_citation_number,
)
from pipeline.final_report_section_packets import (
    build_section_cluster_packets,
    prioritize_section_cluster_packets,
    resolve_section_cluster_packets,
)
from pipeline.final_report_evidence_pack import (
    build_local_evidence_pack,
    build_local_evidence_pack_for_section,
)
from pipeline.final_report_section_enrichment import (
    enrich_section_body_with_local_citations,
    ground_section_body_with_evidence,
)
from pipeline.final_report_fallback import (
    build_deterministic_report,
    build_deterministic_report_from_contract,
    build_heuristic_terminal_section,
)
from pipeline.final_report_persistence import save_final_report_locally
from pipeline.final_report_guardrails import build_structured_findings_guardrails
from pipeline.final_report_grounding import (
    apply_report_grounding,
    build_cluster_grounding_supplements,
    build_section_reference_supplements,
    compute_coverage,
    ensure_sources_in_report,
    measure_report_grounding,
)
from pipeline.final_report_verification import (
    effective_minimum_body_chars,
    verify_current_report_output,
    verify_report_output,
)
from pipeline.final_report_writer import call_report_writer
from pipeline.final_report_orchestration import generate_parallel_report_from_contract
from pipeline.final_report_finalization import finalize_report_for_verification
from pipeline.final_report_repair import (
    apply_section_supplements_to_report_body,
    build_global_length_repair_prompt,
    build_incremental_expansion_prompt,
    build_section_budget_repair_prompt,
    parse_section_supplements,
    prepare_length_repair_output,
    prepare_single_repair_output,
    should_accept_length_repair,
)
from pipeline.final_report_sections import (
    build_section_fallback_body,
    clean_heading_text,
    format_section_list,
    resolve_section_attempt_plan,
    section_minimum_citations,
)
from pipeline.final_report_prompting import (
    build_final_report_prompt,
    build_section_expansion_context,
    build_section_generation_prompt,
    truncate_findings_preserving_sources,
)
from pipeline.final_report_prompt_fields import (
    apply_prompt_field_caps,
    compact_prompt_fields_to_budget,
    truncate_prompt_field,
)
from report.citations import (
    build_reference_subset,
    count_valid_reference_numbers,
    extract_reference_numbers_from_text,
    force_attach_citations_to_section_body,
    strip_unsupported_numeric_references,
)
from report.contract import (
    build_fallback_report_contract,
    build_report_plan,
    parse_report_contract_payload,
    report_contract_looks_misaligned,
    should_allow_monolithic_report_repair,
    should_enter_evidence_gap_mode,
    should_retry_with_monolithic_report,
)
from report.rendering import (
    extract_report_sections,
    format_user_facing_report,
)
from report.sections import (
    build_cluster_packets_from_clusters,
    build_section_attempt_summary,
    build_section_evidence_overview,
    clean_generated_section_body,
    evaluate_section_quality,
    extract_tagged_block,
    identify_underfilled_report_sections,
    merge_section_cluster_packets_with_topics,
)
from report.verification import (
    report_text_looks_like_failure,
)
from prompts.templates import (
    final_report_contract_prompt,
)

logger = logging.getLogger("DeepResearch")

configurable_model = init_chat_model(
    configurable_fields=("model", "max_tokens", "api_key"),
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
    source_context = prepare_final_report_source_context(
        research_brief=str(state.get("research_brief", "") or ""),
        evidence_facts=evidence_facts,
        evidence_clusters=evidence_clusters,
        source_registry=source_registry,
        raw_notes=state.get("raw_notes", []) or [],
        notes=state.get("notes", []) or [],
        evidence_digest=evidence_digest or "",
        evidence_summary=evidence_summary or "",
        structured_findings_text=structured_findings_text or "",
        allow_internal=allow_internal,
        logger=logger,
    )
    source_registry = source_context["source_registry"]
    registry_map = source_context["registry_map"]
    reference_lines = source_context["reference_lines"]
    citation_map = source_context["citation_map"]
    source_fact_counts = source_context["source_fact_counts"]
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
    prompt_budget = compute_prompt_budget(input_token_limit, context_token_limit, max_output_tokens)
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

    def build_base_prompt(findings_text: str = "") -> str:
        return build_final_report_prompt(
            research_brief=state.get("research_brief", ""),
            prompt_fields=prompt_fields,
            structured_findings_guardrails=structured_findings_guardrails,
            delivery_mode=delivery_mode,
            reportable_scope_text=reportable_scope_text,
            non_reportable_scope_text=non_reportable_scope_text,
            open_questions_text=open_questions_text,
            findings_text=findings_text,
            date=get_today_str(),
            empty_reference_guidance=empty_reference_guidance,
            report_blueprint=report_blueprint,
            final_report_min_chars=configurable.final_report_min_chars,
        )

    base_prompt_tokens = compact_prompt_fields_to_budget(
        prompt_fields,
        prompt_budget,
        configurable.final_report_model,
        build_base_prompt,
    )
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
        prompt_budget = compute_prompt_budget(input_token_limit, context_token_limit, max_output_tokens)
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
        configurable.final_report_model,
    )
    evidence_summary_excerpt = truncate_prompt_field(
        prompt_fields["evidence_summary"]["text"],
        2200,
        "plain",
        configurable.final_report_model,
    )
    evidence_digest_excerpt = truncate_prompt_field(
        prompt_fields["evidence_digest"]["text"],
        2400,
        "preserve_urls",
        configurable.final_report_model,
    )
    section_overview_excerpt = truncate_prompt_field(
        section_evidence_overview or prompt_fields["section_evidence_packs"]["text"],
        2600,
        "preserve_urls",
        configurable.final_report_model,
    )

    global_cluster_packets = build_cluster_packets_from_clusters(
        evidence_clusters,
        fact_lookup,
        citation_map,
    )
    section_cluster_packets = merge_section_cluster_packets_with_topics(
        build_section_cluster_packets(
            coverage_matrix,
            cluster_lookup,
            fact_lookup,
            citation_map,
        ),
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

    local_evidence_pack_context = {
        "section_evidence_packs": section_evidence_packs,
        "reference_lines": reference_lines,
        "section_cluster_packets": section_cluster_packets,
        "all_section_cluster_packets": all_section_cluster_packets,
        "prompt_fields": prompt_fields,
        "model_name": configurable.final_report_model,
    }
    local_evidence_pack_builder = partial(
        build_local_evidence_pack_for_section,
        **local_evidence_pack_context,
    )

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

    deterministic_report_builder = partial(
        build_deterministic_report,
        local_evidence_pack_builder=local_evidence_pack_builder,
        hard_evidence_gap=hard_evidence_gap,
        reference_lines=reference_lines,
        section_cluster_packets=section_cluster_packets,
        all_section_cluster_packets=all_section_cluster_packets,
    )

    report_writer = partial(
        call_report_writer,
        configurable_model=configurable_model,
        writer_model_config=writer_model_config,
    )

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


    current_report_verifier = partial(
        verify_current_report_output,
        delivery_mode=delivery_mode,
        final_report_min_chars=configurable.final_report_min_chars,
        section_attempt_records=section_attempt_records,
    )

    async def generate_report_contract() -> dict[str, Any]:
        nonlocal last_report_contract
        research_brief_text = state.get("research_brief", "")
        available_keys = list(section_evidence_packs.keys())
        fallback_contract = build_fallback_report_contract(
            research_brief_text,
            available_keys,
            max(0, int(configurable.final_report_min_chars or 0)),
        )
        if precomputed_report_contract.get("sections"):
            last_report_contract = dict(precomputed_report_contract)
            if report_contract_looks_misaligned(research_brief_text, last_report_contract):
                logger.warning("预生成报告契约与用户请求不匹配，回退到本地短答契约")
                last_report_contract = fallback_contract
            build_report_plan_payload(last_report_contract)
            return last_report_contract
        if not configurable.final_report_parallel_sections_enabled:
            last_report_contract = fallback_contract
            build_report_plan_payload(last_report_contract)
            return fallback_contract

        contract_prompt = final_report_contract_prompt.format(
            research_brief=research_brief_text,
            structured_findings=structured_findings_excerpt,
            structured_findings_guardrails=structured_findings_guardrails,
            evidence_summary=evidence_summary_excerpt,
            section_evidence_overview=section_overview_excerpt,
            reference_list=prompt_fields["reference_list"]["text"],
            report_blueprint=report_blueprint,
            date=get_today_str(),
        )
        try:
            raw_contract = await report_writer(
                prompt=contract_prompt,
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
                if report_contract_looks_misaligned(research_brief_text, parsed_contract):
                    logger.warning("模型报告契约与用户请求不匹配，回退到本地短答契约")
                    parsed_contract = fallback_contract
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
        local_evidence_pack = local_evidence_pack_builder(
            section,
            compact=compact,
        )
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
                len(reference_lines),
                note=evidence_gap_note,
            )
        reference_context = (
            local_reference_list
            or prompt_fields["reference_list"]["text"]
            or empty_reference_guidance
        )
        prompt = build_section_generation_prompt(
            section=section,
            report_title=report_title,
            contract_sections=contract_sections,
            completed_body=completed_body,
            compact=compact,
            degrade_level=degrade_level,
            local_evidence_pack=local_evidence_pack,
            reference_context=reference_context,
            structured_findings_excerpt=structured_findings_excerpt,
            structured_findings_guardrails=structured_findings_guardrails,
            model_name=configurable.final_report_model,
            date=get_today_str(),
        )

        raw_section = await report_writer(
            prompt=prompt,
            log_label=f"最终报告章节生成[{section_title}]",
            timeout_seconds=configurable.final_report_section_timeout_seconds,
        )
        section_body = clean_generated_section_body(
            extract_tagged_block(raw_section, "SECTION_BODY") or raw_section
        )
        section_body = re.sub(r"https?://[^\s\)\]]+", "", section_body).strip()
        grounding_result = ground_section_body_with_evidence(
            section=section,
            section_body=section_body,
            local_evidence_pack=local_evidence_pack,
            reference_lines=reference_lines,
            local_reference_list=local_reference_list,
            structured_findings_excerpt=structured_findings_excerpt,
            evidence_summary_excerpt=evidence_summary_excerpt,
            evidence_digest_excerpt=evidence_digest_excerpt,
            full_reference_list=prompt_fields["reference_list"]["text"],
            section_cluster_packets=section_cluster_packets,
            all_section_cluster_packets=all_section_cluster_packets,
        )
        section_body = grounding_result["section_body"]
        local_ref_count = int(grounding_result["local_ref_count"])
        final_body_ref_count = int(grounding_result["final_body_ref_count"])
        if int(grounding_result["unsupported_numeric_refs"]) > 0:
            logger.warning(
                "最终报告章节清除了无效数字引用: section=%s removed=%d",
                section_title,
                int(grounding_result["unsupported_numeric_refs"]),
            )
        if int(grounding_result["removed_paragraphs"]) > 0:
            logger.warning(
                "最终报告章节移除了疑似未锚定细节段落: section=%s removed=%d",
                section_title,
                int(grounding_result["removed_paragraphs"]),
            )
        if bool(grounding_result["weak_grounding"]):
            logger.warning(
                "最终报告章节锚定偏弱，改用确定性证据回退: section=%s local_refs=%d body_refs=%d",
                section_title,
                local_ref_count,
                final_body_ref_count,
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
        active_contract = last_report_contract or precomputed_report_contract or {}
        compact_answer = bool(active_contract.get("compact_answer"))
        attempt_plan = resolve_section_attempt_plan(
            section=section,
            active_contract=active_contract,
            compact_answer=compact_answer,
            default_section_min_chars=configurable.final_report_section_min_chars,
            default_max_attempts=configurable.final_report_section_max_attempts,
        )
        section_title = attempt_plan["section_title"]
        write_mode = attempt_plan["write_mode"]
        section_min_chars = attempt_plan["section_min_chars"]
        attempt_levels = attempt_plan["attempt_levels"]

        last_error: Optional[Exception] = None
        local_evidence_pack = local_evidence_pack_builder(
            section,
            compact=False,
        )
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
        return build_section_fallback_body(section, local_evidence_pack, len(reference_lines))

    def build_terminal_fallback_section(
        section: dict[str, Any],
        rendered_middle_sections: list[dict[str, str]],
        report_title: str,
    ) -> str:
        return build_heuristic_terminal_section(
            section,
            rendered_middle_sections,
            section_cluster_packets=section_cluster_packets,
            all_section_cluster_packets=all_section_cluster_packets,
            report_title=report_title,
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
            return build_terminal_fallback_section(
                section,
                rendered_middle_sections,
                report_title,
            )

    async def generate_parallel_report() -> Optional[str]:
        contract = await generate_report_contract()

        async def write_middle_section(
            section: dict[str, Any],
            report_title: str,
            contract_sections: list[dict[str, Any]],
        ) -> str:
            return await generate_section_body_with_attempts(
                section,
                report_title,
                contract_sections,
            )

        async def write_terminal_section(
            section: dict[str, Any],
            report_title: str,
            contract_sections: list[dict[str, Any]],
            completed_body: str,
            rendered_middle_sections: list[dict[str, str]],
        ) -> str:
            return await generate_terminal_section_with_fallback(
                section,
                report_title,
                contract_sections,
                completed_body,
                rendered_middle_sections,
            )

        def build_middle_fallback(section: dict[str, Any], report_title: str) -> str:
            return build_section_fallback_body(
                section,
                local_evidence_pack_builder(section, compact=False),
                len(reference_lines),
                note="该章节未完成独立生成，以下内容根据已收集证据与检索边界进行回退整合。",
            ) or build_terminal_fallback_section(section, [], report_title)

        return await generate_parallel_report_from_contract(
            contract=contract,
            section_writer=write_middle_section,
            terminal_section_writer=write_terminal_section,
            middle_section_fallback=build_middle_fallback,
            section_concurrency=configurable.final_report_section_concurrency,
            logger=logger,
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
                final_report_raw_content = deterministic_report_builder(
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
                evidence_clusters=evidence_clusters,
                citation_map=citation_map,
                reference_lines=reference_lines,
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
                coverage_threshold_value=coverage_threshold,
                evidence_clusters=evidence_clusters,
                citation_map=citation_map,
                reference_lines=reference_lines,
                coverage_matrix=coverage_matrix,
                fact_lookup=fact_lookup,
                enforce_reference_floor=used_parallel_report,
            )

            parallel_acceptance_ratio = min(
                0.35,
                max(0.25, coverage_threshold * 0.45),
            )
            active_contract_for_repair = last_report_contract or precomputed_report_contract or {}
            if should_allow_monolithic_report_repair(
                active_contract_for_repair
            ) and should_retry_with_monolithic_report(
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
                    ) = measure_report_grounding(
                        monolithic_raw_content,
                        evidence_clusters=evidence_clusters,
                        citation_map=citation_map,
                        reference_lines=reference_lines,
                    )
                    (
                        monolithic_report_with_appendix,
                        monolithic_coverage_ratio,
                        monolithic_uncovered_clusters,
                        monolithic_coverage_total,
                        monolithic_covered_count,
                        monolithic_body_reference_count,
                    ) = apply_report_grounding(
                        monolithic_report_with_appendix,
                        coverage_threshold_value=coverage_threshold,
                        evidence_clusters=evidence_clusters,
                        citation_map=citation_map,
                        reference_lines=reference_lines,
                        coverage_matrix=coverage_matrix,
                        fact_lookup=fact_lookup,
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

            active_report_contract = last_report_contract or precomputed_report_contract or {}
            compact_answer_contract = bool(active_report_contract.get("compact_answer"))
            target_min_chars = (
                max(0, int(active_report_contract.get("target_min_chars") or 1200))
                if compact_answer_contract
                else max(0, int(configurable.final_report_min_chars or 0))
            )
            expand_rounds = (
                0
                if compact_answer_contract
                and active_report_contract.get("allow_length_expansion") is False
                else max(0, int(configurable.final_report_expand_rounds or 0))
            )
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
                    section_repair_prompt, allowed_ids = build_section_budget_repair_prompt(
                        current_body=current_body,
                        underfilled_sections=underfilled_sections,
                        rendered_sections=current_sections,
                        section_evidence_packs_text=prompt_fields[
                            "section_evidence_packs"
                        ]["text"],
                        structured_findings_guardrails=structured_findings_guardrails,
                        reference_list=prompt_fields["reference_list"]["text"],
                        model_name=configurable.final_report_model,
                    )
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
                        repair_result = apply_section_supplements_to_report_body(
                            current_body=current_body,
                            supplement_text=section_repair_text,
                            allowed_ids=allowed_ids,
                            reference_lines=reference_lines,
                        )
                        if repair_result["supplements"]:
                            final_report_content = str(repair_result["report_content"])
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

                    expand_prompt, allowed_ids = build_incremental_expansion_prompt(
                        current_body=current_body,
                        target_min_chars=target_min_chars,
                        section_evidence_packs_text=prompt_fields[
                            "section_evidence_packs"
                        ]["text"],
                        structured_findings_guardrails=structured_findings_guardrails,
                        reference_list=prompt_fields["reference_list"]["text"],
                        model_name=configurable.final_report_model,
                    )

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
                    expansion_result = apply_section_supplements_to_report_body(
                        current_body=current_body,
                        supplement_text=expanded_text,
                        allowed_ids=allowed_ids,
                        reference_lines=reference_lines,
                    )

                    if not expansion_result["supplements"]:
                        logger.warning("最终报告增量扩写未解析到有效补充内容，停止扩写")
                        break

                    final_report_content = str(expansion_result["report_content"])

            if not used_deterministic_report:
                body_before_reference_expansion, _ = split_sources_section(final_report_content)
                reference_supplements = build_section_reference_supplements(
                    body_before_reference_expansion,
                    reference_lines=reference_lines,
                    section_cluster_packets=section_cluster_packets,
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

            finalization_result = finalize_report_for_verification(
                final_report_content=final_report_content,
                reference_lines=reference_lines,
                allowed_report_context=allowed_report_context,
            )
            if int(finalization_result["removed_after_expansion"]) > 0:
                logger.warning(
                    "最终报告在定稿阶段移除了疑似未锚定细节段落: removed=%d",
                    int(finalization_result["removed_after_expansion"]),
                )
            if int(finalization_result["invalid_marker_count"]) > 0:
                logger.warning(
                    "最终报告清除了未解析的伪引用标记: count=%d",
                    int(finalization_result["invalid_marker_count"]),
                )
            if int(finalization_result["invalid_numeric_ref_count"]) > 0:
                logger.warning(
                    "最终报告清除了无效数字引用: count=%d",
                    int(finalization_result["invalid_numeric_ref_count"]),
                )
            final_report_content = str(finalization_result["report_content"])
            logger.info(
                "最终报告引用统计: body_reference_count=%d sources_section_lines=%d",
                int(finalization_result["final_reference_count"]),
                int(finalization_result["sources_section_line_count"]),
            )
            final_report_content = format_user_facing_report(final_report_content)
            last_report_verification = current_report_verifier(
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
                    target_min_chars,
                )
                length_repair_prompt = build_global_length_repair_prompt(
                    final_report_content=final_report_content,
                    target_min_chars=target_min_chars,
                    section_evidence_packs_text=prompt_fields[
                        "section_evidence_packs"
                    ]["text"],
                    structured_findings_guardrails=structured_findings_guardrails,
                    reference_list=prompt_fields["reference_list"]["text"],
                    model_name=configurable.final_report_model,
                )
                try:
                    repaired_long_report = await invoke_with_timeout_and_retries(
                        lambda: configurable_model.with_config(writer_model_config).ainvoke(
                            [HumanMessage(content=length_repair_prompt)]
                        ),
                        timeout_seconds=420,
                        max_retries=0,
                        log_label="最终报告长度修复模型调用",
                    )
                    length_repair_result = prepare_length_repair_output(
                        repaired_report_text=str(
                            getattr(repaired_long_report, "content", repaired_long_report) or ""
                        ),
                        reference_lines=reference_lines,
                        current_body=current_body_after_verification,
                    )
                    if bool(length_repair_result["accepted"]):
                        final_report_content = str(length_repair_result["report_content"])
                        last_report_verification = current_report_verifier(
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
                single_repair_result = prepare_single_repair_output(
                    final_report_content=final_report_content,
                    reference_lines=reference_lines,
                )
                if bool(single_repair_result["changed"]):
                    final_report_content = str(single_repair_result["report_content"])
                    last_report_verification = current_report_verifier(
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
                save_final_report_locally(final_report_content, state, configurable.output_directory, logger)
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
            fallback_report = deterministic_report_builder(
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
                    save_final_report_locally(fallback_report, state, configurable.output_directory, logger)
                except Exception as error:
                    logger.error(f"保存回退报告失败: {error}")
                return {
                    "final_report": fallback_report,
                    "report_verification": current_report_verifier(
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

                base_prompt_tokens = compact_prompt_fields_to_budget(
                    prompt_fields,
                    prompt_budget,
                    configurable.final_report_model,
                    build_base_prompt,
                )
                base_prompt = build_base_prompt("")
                if base_prompt_tokens is None:
                    base_prompt_tokens = count_tokens(
                        base_prompt, configurable.final_report_model
                    )
                prompt_budget = compute_prompt_budget(input_token_limit, context_token_limit, max_output_tokens)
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
                fallback_report = deterministic_report_builder(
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
                        save_final_report_locally(fallback_report, state, configurable.output_directory, logger)
                    except Exception as error:
                        logger.error(f"保存回退报告失败: {error}")
                    return {
                        "final_report": fallback_report,
                        "report_verification": current_report_verifier(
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
    fallback_report = deterministic_report_builder(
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
            save_final_report_locally(fallback_report, state, configurable.output_directory, logger)
        except Exception as error:
            logger.error(f"保存回退报告失败: {error}")
        return {
            "final_report": fallback_report,
            "report_verification": current_report_verifier(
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
