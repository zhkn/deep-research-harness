"""Evidence synthesis module for the Deep Research agent."""

"""深度研究代理的证据整理模块。"""

import logging
from typing import Literal

from langchain.chat_models import init_chat_model
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from core.configuration import Configuration
from core.state import (
    AgentState,
    EvidenceFactBatch,
    EvidenceSynthesisResult,
)
from core.token_utils import (
    truncate_content_by_tokens_preserving_urls,
)
from evidence.chunk_planning import plan_fact_extraction_chunks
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
from evidence.model_setup import build_evidence_model_bundle
from evidence.reduce_orchestration import (
    build_coverage_matrix,
    extract_coverage_sections,
    merge_batch_summaries,
)
from evidence.reduce_runner import (
    ensure_minimum_coverage_sections,
    run_reduce_or_fast_synthesis,
)
from evidence.reduce_payloads import (
    build_cluster_summaries,
    chunk_list,
    dedupe_list,
    normalize_fact_payload,
)
from evidence.scoring import (
    build_evidence_digest,
    build_quality_note,
    build_scored_facts_payload,
    select_digest_facts,
)
from evidence.source_registry import (
    build_source_registry,
    extract_markdown_label,
    extract_registry_from_notes,
    is_target_related,
    merge_source_registries,
    normalize_target_text,
)
from evidence.state_updates import build_evidence_execution_summary
from evidence.synthesis import build_fast_evidence_summary, chunk_facts_for_reduce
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

    model_bundle = build_evidence_model_bundle(
        configurable=configurable,
        config=config,
        configurable_model=configurable_model,
        fact_schema=EvidenceFactBatch,
        reduce_schema=EvidenceSynthesisResult,
    )
    model_name = model_bundle.model_name

    chunk_plan = plan_fact_extraction_chunks(
        raw_notes_text=raw_notes_text,
        notes_text=notes_text,
        existing_facts=existing_facts,
        configurable=configurable,
        model_name=model_name,
        fact_max_tokens=model_bundle.fact_max_tokens,
        logger=logger,
    )

    extracted_facts = []

    # Hard cap for extraction output to protect latency and downstream prompt size.
    max_extracted_facts = 240
    if chunk_plan.extraction_text and not skip_raw_notes_extraction:
        for chunk_index in chunk_plan.selected_chunk_indexes:
            chunk = chunk_plan.raw_chunks[chunk_index]
            chunk_id = str(chunk_index + 1)
            try:
                extracted_facts.extend(
                    await extract_chunk_with_backoff(
                        chunk,
                        chunk_id,
                        chunk_plan.max_chunk_tokens,
                        fact_model=model_bundle.fact_model,
                        fallback_fact_model=model_bundle.fallback_fact_model,
                        fact_raw_model=model_bundle.fact_raw_model,
                        fallback_fact_raw_model=model_bundle.fallback_fact_raw_model,
                        main_max_facts=model_bundle.main_max_facts,
                        fallback_max_facts=model_bundle.fallback_max_facts,
                        fact_timeout_seconds=model_bundle.fact_timeout_seconds,
                        min_chunk_tokens=chunk_plan.min_chunk_tokens,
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
    elif chunk_plan.extraction_text and skip_raw_notes_extraction:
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

    scored_facts_payload = build_scored_facts_payload(evidence_facts, model_name)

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

    evidence_facts = select_digest_facts(
        evidence_facts,
        scored_facts_payload,
        facts_payload,
    )
    evidence_digest = build_evidence_digest(evidence_facts, registry_map)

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
    (
        evidence_summary,
        coverage_matrix,
        conflict_notes,
        evidence_clusters,
        fast_synthesis_triggered,
    ) = await run_reduce_or_fast_synthesis(
        facts_payload=facts_payload,
        facts_batches=facts_batches,
        evidence_facts=evidence_facts,
        fallback_dimension_sections=fallback_dimension_sections,
        registry_map=registry_map,
        research_brief=state.get("research_brief", ""),
        configurable=configurable,
        reduce_model=model_bundle.reduce_model,
        logger=logger,
    )

    # 第4轮补充：确保覆盖矩阵至少包含4个关键维度
    coverage_matrix = ensure_minimum_coverage_sections(
        coverage_matrix,
        fallback_dimension_sections,
    )

    # 第2轮补充：在摘要附加证据质量分布，便于后续写作优先使用高质量证据
    evidence_summary = (evidence_summary or "") + build_quality_note(
        scored_facts_payload,
        high_quality_facts,
        low_quality_facts,
    )

    evidence_execution_summary = build_evidence_execution_summary(
        state.get("execution_summary", {}) or {},
        coverage_matrix=coverage_matrix,
        evidence_facts=evidence_facts,
        source_registry=source_registry,
        fast_synthesis_triggered=fast_synthesis_triggered,
        total_batches=total_batches,
    )
    section_coverage_ratio = evidence_execution_summary["section_coverage_ratio"]
    fact_source_count = evidence_execution_summary["fact_source_count"]
    citation_candidate_count = evidence_execution_summary["citation_candidate_count"]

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
