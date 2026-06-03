"""Evidence synthesis module for the Deep Research agent."""

"""深度研究代理的证据整理模块。"""

import json
import logging
from typing import Literal

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from core.configuration import Configuration
from core.state import (
    AgentState,
    EvidenceFactBatch,
    EvidenceSynthesisResult,
)
from core.token_utils import (
    count_tokens,
    truncate_content_by_tokens_preserving_urls,
)
from core.model_clients import (
    get_api_key_for_model,
    invoke_with_timeout_and_retries,
)
from core.utils import (
    compute_compact_fact_limit,
    compute_fact_extraction_chunk_budget,
    sanitize_text_for_evidence_extraction,
)
from evidence.coverage import (
    compute_citation_candidate_count,
    compute_fact_source_count,
    compute_section_coverage_ratio,
    format_source_link,
    is_valid_http_url,
    normalize_source_url,
)
from evidence.clusters import FAST_COVERAGE_SECTIONS, build_heuristic_coverage_matrix
from evidence.extraction import (
    dedupe_facts,
    normalize_fact_entries,
    parse_fact_response,
    select_representative_chunk_indexes,
    split_text_by_tokens,
)
from evidence.fact_extraction import (
    EvidenceExtractionNeedsSplitError,
    extract_chunk_with_backoff,
    run_fact_extraction,
)
from evidence.fast_synthesis import assign_fast_synthesis_section, run_fast_synthesis
from evidence.facts import (
    FACT_QUALITY_THRESHOLD,
    build_fact_identity,
    classify_boundary_fact_signals,
    estimate_fact_quality_score,
    select_diverse_facts,
    select_facts_for_synthesis,
)
from evidence.reduce_orchestration import (
    build_coverage_matrix,
    extract_coverage_sections,
    merge_batch_summaries,
)
from evidence.reduce_payloads import (
    build_cluster_summaries,
    chunk_list,
    dedupe_list,
    normalize_fact_payload,
)
from evidence.source_registry import (
    build_source_registry,
    extract_markdown_label,
    extract_registry_from_notes,
    is_target_related,
    merge_source_registries,
    normalize_target_text,
)
from evidence.synthesis import build_fast_evidence_summary, chunk_facts_for_reduce
from prompts.templates import (
    evidence_reduce_prompt,
)
logger = logging.getLogger("DeepResearch")

configurable_model = init_chat_model(
    configurable_fields=("model", "max_tokens", "api_key"),
)

async def evidence_synthesis(
    state: AgentState, config: RunnableConfig
) -> Command[Literal["structured_findings_generation"]]:
    """基于原始证据进行事实抽取、聚类与覆盖矩阵生成。

    此节点只使用 raw_notes 中的既有证据，不新增搜索成本。

    Args:
        state: 包含 raw_notes 与研究简报的代理状态
        config: 运行时配置，包含模型设置和API密钥

    Returns:
        Command: 路由到 structured_findings_generation，并携带证据结构化结果
    """

    logger.info("=== 进入节点: evidence_synthesis ===")

    configurable = Configuration.from_runnable_config(config)
    raw_notes_chunks = state.get("raw_notes", [])
    raw_notes_text = "\n\n".join(raw_notes_chunks).strip()
    if not raw_notes_text:
        raw_notes_text = ""

    notes_text = "\n\n".join(state.get("notes", []) or []).strip()
    if not raw_notes_text:
        raw_notes_text = notes_text

    evidence_facts = state.get("evidence_facts", []) or []
    existing_facts = list(evidence_facts)
    if not raw_notes_text and not existing_facts:
        logger.warning("未找到 raw_notes 或 notes，跳过证据综合")
        return Command(goto="structured_findings_generation")

    # If we already have enough facts from earlier stages (e.g. local extraction
    # during researcher compression), we can skip another extraction pass to
    # keep end-to-end latency bounded. Otherwise, we "top up" facts from notes.
    # 若已有 facts 数量不足，跳过会导致最终报告“燃料不足”而偏短。
    target_min_total_facts = 80
    skip_raw_notes_extraction = len(existing_facts) >= target_min_total_facts
    if skip_raw_notes_extraction:
        logger.info(
            "检测到已有证据事实且数量充足，将跳过 raw_notes 再抽取以提升速度: existing=%d threshold=%d",
            len(existing_facts),
            target_min_total_facts,
        )
    elif existing_facts:
        logger.info(
            "检测到已有证据事实但数量不足，将进行 Top-up 抽取: existing=%d threshold=%d",
            len(existing_facts),
            target_min_total_facts,
        )

    model_name = configurable.evidence_synthesis_model
    model_config = {
        "model": configurable.evidence_synthesis_model,
        "api_key": get_api_key_for_model(configurable.evidence_synthesis_model, config),
        "tags": ["langsmith:nostream"],
        "temperature": 0.1,
        "top_p": 1,
    }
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
    fact_model_config = {
        **model_config,
        "max_tokens": fact_max_tokens,
    }
    fallback_fact_model_config = {
        **model_config,
        "max_tokens": fallback_fact_max_tokens,
    }
    reduce_model_config = {
        **model_config,
        "max_tokens": configurable.evidence_synthesis_model_max_tokens,
    }
    fact_model = (
        configurable_model.with_structured_output(EvidenceFactBatch)
        .with_retry(stop_after_attempt=configurable.max_structured_output_retries)
        .with_config(fact_model_config)
    )
    fallback_fact_model = (
        configurable_model.with_structured_output(EvidenceFactBatch)
        .with_retry(stop_after_attempt=configurable.max_structured_output_retries)
        .with_config(fallback_fact_model_config)
    )
    fact_raw_model = configurable_model.with_config(fact_model_config)
    fallback_fact_raw_model = configurable_model.with_config(
        fallback_fact_model_config
    )
    reduce_model = (
        configurable_model.with_structured_output(EvidenceSynthesisResult)
        .with_retry(stop_after_attempt=configurable.max_structured_output_retries)
        .with_config(reduce_model_config)
    )

    # Evidence extraction should fail fast on slow/overloaded providers.
    # Keep the timeout bounded to protect end-to-end latency targets.
    fact_timeout_seconds = min(
        configurable.evidence_synthesis_timeout_seconds,
        max(45, configurable.llm_request_timeout_seconds),
        180,
    )

    max_chunk_tokens = compute_fact_extraction_chunk_budget(
        configurable.evidence_synthesis_chunk_tokens,
        model_name,
        fact_max_tokens,
    )
    min_chunk_tokens = 600
    extraction_text = raw_notes_text
    raw_notes_tokens = count_tokens(raw_notes_text, model_name) if raw_notes_text else 0
    notes_tokens = count_tokens(notes_text, model_name) if notes_text else 0
    if raw_notes_tokens >= 12000 and notes_text:
        extraction_text = notes_text
        logger.info(
            "raw_notes 过大，切换为 notes 做事实抽取以提升速度: raw_tokens=%s notes_tokens=%s",
            raw_notes_tokens,
            notes_tokens,
        )

    extraction_notes_text = (
        sanitize_text_for_evidence_extraction(extraction_text) or extraction_text
    )
    raw_chunks = split_text_by_tokens(
        extraction_notes_text, max_chunk_tokens, model_name
    )

    # Keep extraction fast: sample fewer chunks when we already have facts.
    # 已有 facts 时减少采样 chunk 数量以控制时长。
    max_extraction_chunks = 8 if not existing_facts else 6
    selected_chunk_indexes = list(range(len(raw_chunks)))
    if len(raw_chunks) > max_extraction_chunks:
        selected_chunk_indexes = select_representative_chunk_indexes(
            len(raw_chunks), max_extraction_chunks
        )
        logger.info(
            "事实抽取启用分块采样: total_chunks=%s sampled=%s",
            len(raw_chunks),
            len(selected_chunk_indexes),
        )

    extracted_facts = []

    # Hard cap for extraction output to protect latency and downstream prompt size.
    max_extracted_facts = 240
    if extraction_text and not skip_raw_notes_extraction:
        for chunk_index in selected_chunk_indexes:
            chunk = raw_chunks[chunk_index]
            chunk_id = str(chunk_index + 1)
            try:
                extracted_facts.extend(
                    await extract_chunk_with_backoff(
                        chunk,
                        chunk_id,
                        max_chunk_tokens,
                        fact_model=fact_model,
                        fallback_fact_model=fallback_fact_model,
                        fact_raw_model=fact_raw_model,
                        fallback_fact_raw_model=fallback_fact_raw_model,
                        main_max_facts=main_max_facts,
                        fallback_max_facts=fallback_max_facts,
                        fact_timeout_seconds=fact_timeout_seconds,
                        min_chunk_tokens=min_chunk_tokens,
                        model_name=model_name,
                    )
                )
                # Stop early once we have enough facts to drive synthesis + report.
                if len(existing_facts) + len(extracted_facts) >= target_min_total_facts:
                    logger.info(
                        "事实抽取达到目标后提前停止: existing=%s extracted=%s target=%s",
                        len(existing_facts),
                        len(extracted_facts),
                        target_min_total_facts,
                    )
                    break
                if len(extracted_facts) >= max_extracted_facts:
                    logger.info(
                        "事实抽取提前停止: extracted=%s cap=%s",
                        len(extracted_facts),
                        max_extracted_facts,
                    )
                    break
            except Exception as e:
                logger.exception(f"证据抽取失败（Chunk {chunk_id}）: {e}")
                continue
    elif extraction_text and skip_raw_notes_extraction:
        logger.info("已有 evidence_facts，跳过 raw_notes 抽取")

    if extracted_facts:
        evidence_facts = dedupe_facts(existing_facts + extracted_facts)
    else:
        evidence_facts = existing_facts

    notes_registry = extract_registry_from_notes(raw_notes_text or notes_text)
    if not evidence_facts:
        if notes_registry:
            return Command(
                goto="structured_findings_generation",
                update={"source_registry": notes_registry},
            )
        logger.warning("证据抽取为空，跳过证据综合")
        return Command(goto="structured_findings_generation")

    source_registry = merge_source_registries(
        build_source_registry(evidence_facts),
        notes_registry,
        state.get("source_registry", []) or [],
    )
    registry_map = {
        item["url"]: item["label"] for item in source_registry if item.get("url")
    }

    evidence_digest = ""

    fact_by_id = {
        str(fact.get("fact_id", "")).strip(): fact
        for fact in evidence_facts
        if str(fact.get("fact_id", "")).strip()
    }

    scored_facts_payload = []
    for item in evidence_facts:
        normalized = normalize_fact_payload(item, model_name)
        score = estimate_fact_quality_score(normalized)
        normalized["quality_score"] = score
        normalized["composite_score"] = score["composite"]
        scored_facts_payload.append(normalized)

    ordered_scored = sorted(
        scored_facts_payload,
        key=lambda item: float(item.get("composite_score", 0.0)),
        reverse=True,
    )
    digest_payload = select_diverse_facts(ordered_scored, 120)
    digest_facts: list[dict] = []
    digest_seen_ids = set()
    for item in digest_payload:
        fact_id = str(item.get("fact_id", "")).strip()
        if not fact_id or fact_id in digest_seen_ids:
            continue
        digest_seen_ids.add(fact_id)
        digest_facts.append(fact_by_id.get(fact_id, item))

    # 第2轮：证据质量升级（相关性 -> 研究价值）
    # 高质量事实作为主集，但额外保留小批反证/争议/风险/不确定性样本。
    (
        facts_payload,
        high_quality_facts,
        low_quality_facts,
        retained_boundary_facts,
    ) = select_facts_for_synthesis(scored_facts_payload)
    logger.info(
        "证据筛选: total=%d, high=%d, low=%d, retained_boundary=%d, final=%d",
        len(scored_facts_payload),
        len(high_quality_facts),
        len(low_quality_facts),
        len(retained_boundary_facts),
        len(facts_payload),
    )

    # Ensure the synthesis fact set is always present in evidence_facts for downstream lookup.
    for item in facts_payload:
        fact_id = str(item.get("fact_id", "")).strip()
        if fact_id and fact_id not in digest_seen_ids:
            digest_seen_ids.add(fact_id)
            digest_facts.append(fact_by_id.get(fact_id, item))

    evidence_facts = digest_facts

    evidence_lines = []
    for fact in evidence_facts:
        claim = str(fact.get("claim", "")).strip()
        if not claim:
            continue
        source = str(fact.get("source", "")).strip()
        citation = format_source_link(source, registry_map)
        score = estimate_fact_quality_score(fact)
        line = f"- {claim} {citation} (score={score['composite']})".strip()
        evidence_lines.append(line)
    evidence_digest = "\n".join(evidence_lines)

    evidence_summary = ""
    coverage_matrix = {}
    conflict_notes = []
    evidence_clusters = []

    # 第4轮：维度矩阵化研究（默认章节维度）
    fallback_dimension_sections = FAST_COVERAGE_SECTIONS[:]

    reduce_batch_size = configurable.evidence_synthesis_reduce_facts_per_batch
    reduce_batch_token_cap = min(
        3600,
        max(1600, configurable.evidence_synthesis_model_max_tokens // 2),
    )
    facts_batches = chunk_facts_for_reduce(
        facts_payload,
        reduce_batch_size,
        reduce_batch_token_cap,
        model_name,
    )
    total_batches = len(facts_batches)
    # Multi-batch reduce is the #1 latency & timeout culprit. Prefer heuristic
    # synthesis once the evidence set spills into multiple batches.
    use_fast_evidence_mode = total_batches >= 2 or len(facts_payload) >= 28
    reduce_retry_budget = 0

    if use_fast_evidence_mode:
        logger.info(
            "证据综合启用极速模式: 跳过 LLM reduce，使用启发式聚类与覆盖"
        )
        (
            evidence_summary,
            coverage_matrix,
            conflict_notes,
            evidence_clusters,
        ) = run_fast_synthesis(
            facts_payload,
            evidence_facts,
            fallback_dimension_sections,
            registry_map,
        )

    elif total_batches == 1:
        facts_json = json.dumps(facts_payload, ensure_ascii=False)
        reduce_prompt = evidence_reduce_prompt.format(
            research_brief=state.get("research_brief", ""),
            facts_json=facts_json,
        )
        reduce_timeout_seconds = min(
            configurable.evidence_synthesis_timeout_seconds,
            240,
        )
        try:
            reduce_response = await invoke_with_timeout_and_retries(
                lambda: reduce_model.ainvoke([HumanMessage(content=reduce_prompt)]),
                timeout_seconds=reduce_timeout_seconds,
                max_retries=reduce_retry_budget,
                log_label="证据归纳与冲突检测",
            )
            evidence_summary = reduce_response.evidence_summary
            coverage_matrix = reduce_response.coverage_matrix or {}
            conflict_notes = reduce_response.conflict_notes or []
            evidence_clusters = [
                cluster.model_dump() for cluster in reduce_response.evidence_clusters
            ]
        except Exception as e:
            logger.exception(f"证据归纳失败，回退极速模式: {e}")
            (
                evidence_summary,
                coverage_matrix,
                conflict_notes,
                evidence_clusters,
            ) = run_fast_synthesis(
                facts_payload,
                evidence_facts,
                fallback_dimension_sections,
                registry_map,
            )
    else:
        logger.info(
            "证据综合检测到多批次证据集，强制回退极速模式: batches=%s facts=%s",
            total_batches,
            len(facts_payload),
        )
        (
            evidence_summary,
            coverage_matrix,
            conflict_notes,
            evidence_clusters,
        ) = run_fast_synthesis(
            facts_payload,
            evidence_facts,
            fallback_dimension_sections,
            registry_map,
        )

    # 第4轮补充：确保覆盖矩阵至少包含4个关键维度
    if len(coverage_matrix.keys()) < 4:
        for section in fallback_dimension_sections:
            coverage_matrix.setdefault(section, [])
            if len(coverage_matrix.keys()) >= 4:
                break

    # 第2轮补充：在摘要附加证据质量分布，便于后续写作优先使用高质量证据
    if scored_facts_payload:
        avg_score = sum(
            float(item.get("composite_score", 0.0)) for item in scored_facts_payload
        ) / max(len(scored_facts_payload), 1)
        quality_note = (
            f"\n\n[Evidence Quality] total={len(scored_facts_payload)}, "
            f"high={len(high_quality_facts)}, low={len(low_quality_facts)}, "
            f"avg_composite={avg_score:.3f}"
        )
        evidence_summary = (evidence_summary or "") + quality_note

    section_coverage_ratio = compute_section_coverage_ratio(coverage_matrix)
    fact_source_count = compute_fact_source_count(evidence_facts)
    citation_candidate_count = compute_citation_candidate_count(
        evidence_facts,
        source_registry,
    )
    evidence_execution_summary = dict(state.get("execution_summary", {}) or {})
    evidence_execution_summary.update(
        {
            "section_coverage_ratio": section_coverage_ratio,
            "fact_source_count": fact_source_count,
            "citation_candidate_count": citation_candidate_count,
            "fast_synthesis_triggered": bool(use_fast_evidence_mode),
            "evidence_batches": int(total_batches),
        }
    )

    return Command(
        goto="structured_findings_generation",
        update={
            "evidence_facts": evidence_facts,
            "evidence_clusters": evidence_clusters,
            "coverage_matrix": coverage_matrix,
            "section_coverage_ratio": section_coverage_ratio,
            "fact_source_count": fact_source_count,
            "citation_candidate_count": citation_candidate_count,
            "conflict_notes": conflict_notes,
            "evidence_digest": evidence_digest,
            "evidence_summary": evidence_summary,
            "source_registry": source_registry,
            "execution_summary": evidence_execution_summary,
        },
    )
