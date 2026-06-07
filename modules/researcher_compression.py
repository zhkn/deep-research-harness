"""Researcher compression node and local evidence extraction helpers.

研究员压缩节点和局部证据抽取辅助函数。
"""

import asyncio
import logging
import math
from typing import Any, Optional

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage, filter_messages
from langchain_core.runnables import RunnableConfig

from core.configuration import Configuration
from core.model_clients import (
    get_api_key_for_model,
    get_model_input_token_limit,
    get_model_token_limit,
    invoke_with_timeout_and_retries,
    is_output_length_error,
    is_token_limit_exceeded,
    is_transient_model_error,
)
from core.shared_utils import (
    extract_json_object_from_text,
    get_today_str,
    load_json_relaxed,
)
from core.state import EvidenceFactBatch, ResearcherState
from core.token_utils import (
    compute_map_reduce_threshold,
    count_tokens,
    split_content_by_tokens,
    split_content_by_tokens_with_overlap,
    truncate_content_by_tokens_preserving_urls,
)
from evidence.extraction_guards import (
    compute_compact_fact_limit,
    compute_fact_extraction_chunk_budget,
    extract_partial_array_objects,
    sanitize_text_for_evidence_extraction,
)
from modules.researcher_review import (
    build_professional_quality_block,
    extract_urls_from_text,
)
from modules.researcher_trace import emit_researcher_trace, set_trace_task_id_from_config
from prompts.templates import (
    compress_research_map_human_message,
    compress_research_map_system_prompt,
    compress_research_reduce_human_message,
    compress_research_reduce_system_prompt,
    compress_research_simple_human_message,
    compress_research_system_prompt,
    evidence_fact_extraction_prompt,
)
from researcher_loop_utils import (
    build_compact_timeout_handoff,
    build_low_signal_research_summary,
    observation_signal_snapshot,
)

logger = logging.getLogger("DeepResearch")

configurable_model = init_chat_model(
    configurable_fields=("model", "max_tokens", "api_key"),
)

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
