"""Final-report node for the top-level Deep Research graph.

顶层研究图中的最终报告生成节点。
"""

import asyncio
import json
import logging
import re
from functools import partial
from typing import Any, Optional
from urllib.parse import urlparse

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
from modules.evidence_module import normalize_source_url
from pipeline.final_report_budget import (
    compute_prompt_budget,
    compute_safety_tokens,
    extract_token_limits,
)
from pipeline.final_report_planning import build_report_blueprint
from pipeline.final_report_text import (
    clean_section_supplement,
    contains_chinese,
    find_section_anchors,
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
from pipeline.final_report_sections import (
    build_section_fallback_body,
    clean_heading_text,
    format_section_list,
    section_minimum_citations,
)
from pipeline.final_report_prompting import (
    build_final_report_prompt,
    build_section_expansion_context,
    truncate_findings_preserving_sources,
)
from pipeline.final_report_prompt_fields import (
    apply_prompt_field_caps,
    compact_prompt_fields_to_budget,
    truncate_prompt_field,
)
from report.citations import (
    build_reference_topic_hints,
    build_reference_subset,
    count_valid_reference_numbers,
    extract_reference_numbers_from_text,
    extract_source_aliases,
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
    render_report_markdown,
)
from report.sections import (
    build_cluster_packets_from_clusters,
    build_section_attempt_summary,
    build_section_degradation_prompt_block,
    build_section_evidence_overview,
    clean_generated_section_body,
    dedupe_report_paragraphs,
    evaluate_section_quality,
    extract_tagged_block,
    identify_underfilled_report_sections,
    merge_section_cluster_packets_with_topics,
)
from report.verification import (
    report_text_looks_like_failure,
)
from researcher_loop_utils import extract_urls_from_text
from prompts.templates import (
    final_report_contract_prompt,
    final_report_parallel_section_prompt,
    final_report_serial_section_prompt,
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
                    configurable.final_report_model,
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

        raw_section = await report_writer(
            prompt=prompt,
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
            section_cluster_packets=section_cluster_packets,
            all_section_cluster_packets=all_section_cluster_packets,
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
            section_body = build_section_fallback_body(section, local_evidence_pack, len(reference_lines))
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
        active_contract = last_report_contract or precomputed_report_contract or {}
        compact_answer = bool(active_contract.get("compact_answer"))
        section_min_chars = max(
            120,
            int(
                section.get("min_chars")
                or (
                    active_contract.get("section_min_chars")
                    if compact_answer
                    else configurable.final_report_section_min_chars
                )
                or 0
            ),
        )
        max_attempts = max(
            1,
            int(
                active_contract.get("section_max_attempts")
                if compact_answer
                else configurable.final_report_section_max_attempts
            )
            or 1,
        )
        attempt_levels = ["normal", "compact", "simplified"]
        attempt_levels = attempt_levels[:max_attempts]
        if not attempt_levels:
            attempt_levels = ["normal"]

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
                    local_evidence_pack_builder(section, compact=False),
                    len(reference_lines),
                    note="该章节未完成独立生成，以下内容根据已收集证据与检索边界进行回退整合。",
                )
                or build_terminal_fallback_section(section, [], report_title),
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
{truncate_prompt_field(current_body, 7000, "head_tail", configurable.final_report_model)}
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
                    draft_body = truncate_prompt_field(
                        current_body,
                        6500,
                        "head_tail",
                        configurable.final_report_model,
                    )
                    section_contexts = build_section_expansion_context(current_body, configurable.final_report_model)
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
                length_repair_prompt = f"""你将收到一份已经成稿但正文偏短的研究报告，请在不改变主题、章节结构和引用编号体系的前提下，重写为更完整、更可交付的最终报告。

硬性要求：
1) 输出完整报告，保留现有一级标题与二级章节结构。
2) 正文（不含参考资料）不少于 {target_min_chars} 字符。
3) 禁止新增任何 URL；引用只能使用 Reference List 中已有的数字编号，如 [1][2]。
4) 禁止新增“补充分析/附录/延伸阅读/附加说明”等补丁式小节，所有补充内容必须融入原章节正文。
5) 禁止编造未在 Structured Findings、Section Evidence Packs、Draft Report 中出现或可直接推出的精确数字。
6) 优先补足：机制解释、时间窗口边界、公司比较逻辑、风险传导链、为何这些证据支持当前判断。

<Draft Report>
{truncate_prompt_field(final_report_content, 9000, "head_tail", configurable.final_report_model)}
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
                repaired_report = format_user_facing_report(
                    finalize_report_citations(
                        ensure_sources_in_report(final_report_content, reference_lines),
                        reference_lines,
                    )
                )
                if repaired_report != final_report_content:
                    final_report_content = repaired_report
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
