"""Evidence synthesis module for the Deep Research agent."""

"""深度研究代理的证据整理模块。"""

import asyncio
import json
import logging
import re
from typing import Literal
from urllib.parse import urlparse

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from core.configuration import Configuration
from core.state import (
    AgentState,
    CoverageMatrixResult,
    CoverageSections,
    EvidenceFactBatch,
    EvidenceSynthesisResult,
    Summary,
)
from core.utils import (
    compute_compact_fact_limit,
    compute_fact_extraction_chunk_budget,
    count_tokens,
    extract_partial_array_objects,
    extract_json_object_from_text,
    get_api_key_for_model,
    get_today_str,
    invoke_with_timeout_and_retries,
    is_output_length_error,
    is_transient_model_error,
    load_json_relaxed,
    sanitize_text_for_evidence_extraction,
    split_content_by_tokens,
    truncate_content_by_tokens,
    truncate_content_by_tokens_preserving_urls,
)
from prompts.templates import (
    evidence_coverage_prompt,
    evidence_coverage_sections_prompt,
    evidence_fact_extraction_prompt,
    evidence_reduce_batch_prompt,
    evidence_reduce_prompt,
    evidence_summary_merge_prompt,
)
from report_generation_utils import (
    extract_doi_identifier,
    extract_patent_identifier,
    infer_public_source_url,
)

logger = logging.getLogger("DeepResearch")

FACT_QUALITY_THRESHOLD = 0.58
BOUNDARY_SIGNAL_PATTERNS = (
    (
        "conflict",
        re.compile(
            r"争议|分歧|冲突|相反|矛盾|反证|contradict|conflict|dispute|controvers",
            re.IGNORECASE,
        ),
    ),
    (
        "risk",
        re.compile(
            r"风险|挑战|瓶颈|警告|约束|risk|challenge|warning|constraint|headwind|downside",
            re.IGNORECASE,
        ),
    ),
    (
        "uncertainty",
        re.compile(
            r"不确定|待补充|待确认|尚无|缺失|无法|未披露|未知|不明|"
            r"uncertain|uncertainty|unknown|missing|not disclosed|not yet|open item",
            re.IGNORECASE,
        ),
    ),
    (
        "negative",
        re.compile(
            r"延迟|推迟|失败|下滑|下降|亏损|不足|未达标|未实现|不及预期|"
            r"delay|delayed|fail|failed|decline|loss|below expectation|missed target",
            re.IGNORECASE,
        ),
    ),
)

configurable_model = init_chat_model(
    configurable_fields=("model", "max_tokens", "api_key"),
)

FAST_COVERAGE_SECTIONS = [
    "现状与关键事实",
    "驱动因素与机制",
    "横向对比与差异",
    "风险与不确定性",
    "业务影响与建议",
]


def compute_section_coverage_ratio(coverage_matrix: dict[str, list[str]]) -> float:
    """Compute how many declared sections have at least one linked cluster."""
    if not isinstance(coverage_matrix, dict) or not coverage_matrix:
        return 0.0
    covered = sum(
        1
        for cluster_ids in coverage_matrix.values()
        if isinstance(cluster_ids, list) and len(cluster_ids) > 0
    )
    return covered / max(1, len(coverage_matrix))


def compute_fact_source_count(facts: list[dict]) -> int:
    """Count unique normalized fact sources."""
    normalized_sources = {
        normalize_source_url(str(fact.get("source", "") or "").strip())
        for fact in (facts or [])
        if str(fact.get("source", "") or "").strip()
    }
    return len({source for source in normalized_sources if source})


def compute_citation_candidate_count(
    facts: list[dict],
    source_registry: list[dict],
) -> int:
    """Estimate how many unique public sources can act as citations."""
    registry_urls = {
        normalize_source_url(str(item.get("url", "") or "").strip())
        for item in (source_registry or [])
        if str(item.get("url", "") or "").strip()
    }
    fact_urls = {
        normalize_source_url(str(fact.get("source", "") or "").strip())
        for fact in (facts or [])
        if str(fact.get("source", "") or "").strip()
    }
    candidates = {url for url in registry_urls.union(fact_urls) if url}
    return len(candidates)


def normalize_source_url(source: str) -> str:
    return infer_public_source_url(source)


def is_valid_http_url(url: str) -> bool:
    if not url:
        return False
    parsed = urlparse(url)
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def format_source_link(source: str, registry_map: dict) -> str:
    if not source:
        return ""
    normalized_url = normalize_source_url(source)
    if normalized_url and is_valid_http_url(normalized_url):
        label = registry_map.get(normalized_url)
        if not label:
            label_match = re.search(r"\[([^\]]+)\]\(https?://", source)
            if label_match:
                label = label_match.group(1).strip()
        if not label:
            label = urlparse(normalized_url).netloc or normalized_url
        return f"[{label}]({normalized_url})"
    return source


def estimate_fact_quality_score(fact: dict) -> dict:
    """估算事实质量分（相关性/权威性/时效性/信息密度）。

    Estimate heuristic fact quality score for ranking evidence value.
    """
    claim = str(fact.get("claim", "") or "")
    source_raw = str(fact.get("source", "") or "")
    source_url = normalize_source_url(source_raw)
    entity = str(fact.get("entity", "") or "")
    time_value = str(fact.get("time", "") or "")
    value = str(fact.get("value", "") or "")
    unit = str(fact.get("unit", "") or "")

    relevance = 0.55
    if entity:
        relevance += 0.15
    if claim and len(claim) >= 20:
        relevance += 0.1
    relevance = min(relevance, 1.0)

    authority = 0.45
    if source_raw in {"[财务数据库]", "[Internal Data]", "[Internal Financial Data]"}:
        authority = 0.9
    elif source_url:
        domain = (urlparse(source_url).netloc or "").lower()
        if any(
            key in domain
            for key in [
                "sec.gov",
                "gov",
                "edu",
                "nature",
                "ieee",
                "who",
                "oecd",
                "worldbank",
                "science.org",
                "cell.com",
                "wiley.com",
                "springer.com",
                "sciencedirect.com",
                "doi.org",
                "acs.org",
            ]
        ):
            authority = 0.9
        elif any(key in domain for key in ["reuters", "bloomberg", "ft.com", "wsj", "economist"]):
            authority = 0.8
        elif any(
            key in domain
            for key in [
                "xueqiu.com",
                "baijiahao.baidu.com",
                "zhihu.com",
                "weibo.com",
                "bilibili.com",
                "caifuhao.eastmoney.com",
                "sohu.com",
                "163.com",
                "qq.com",
                "seekingalpha.com",
                "benzinga.com",
                "fool.com",
            ]
        ):
            authority = 0.35
        else:
            authority = 0.65

    recency = 0.5
    years = re.findall(r"\b(20\d{2})\b", f"{time_value} {claim}")
    if years:
        try:
            latest_year = max(int(y) for y in years)
            if latest_year >= 2025:
                recency = 1.0
            elif latest_year >= 2023:
                recency = 0.85
            elif latest_year >= 2021:
                recency = 0.7
            else:
                recency = 0.55
        except Exception:
            recency = 0.5

    info_density = 0.35
    if value:
        info_density += 0.2
    if unit:
        info_density += 0.1
    if claim and re.search(r"\d", claim):
        info_density += 0.2
    if len(claim) >= 40:
        info_density += 0.15
    info_density = min(info_density, 1.0)

    composite = (
        0.6 * relevance
        + 0.2 * authority
        + 0.1 * recency
        + 0.1 * info_density
    )

    return {
        "relevance": round(relevance, 3),
        "authority": round(authority, 3),
        "recency": round(recency, 3),
        "info_density": round(info_density, 3),
        "composite": round(composite, 3),
    }


def classify_boundary_fact_signals(fact: dict) -> list[str]:
    """识别需要保留的边界证据信号。

    Identify low-score facts that still matter for conflict, risk, and uncertainty.
    """
    text = " ".join(
        str(fact.get(key, "") or "").strip()
        for key in ("claim", "source", "time")
    ).lower()
    if not text:
        return []

    signals = []
    for signal, pattern in BOUNDARY_SIGNAL_PATTERNS:
        if pattern.search(text):
            signals.append(signal)
    return signals


def build_fact_identity(fact: dict) -> str:
    fact_id = str(fact.get("fact_id", "") or "").strip()
    if fact_id:
        return fact_id
    claim = str(fact.get("claim", "") or "").strip().lower()
    source = str(fact.get("source", "") or "").strip().lower()
    return f"{claim}::{source}"


def select_diverse_facts(facts: list[dict], max_items: int) -> list[dict]:
    """Keep top-ranked facts while avoiding single-source domination."""
    if max_items <= 0 or len(facts) <= max_items:
        return facts

    selected: list[dict] = []
    deferred: list[dict] = []
    seen_sources = set()
    seen_entities = set()
    seen_claim_signatures = set()
    diversity_floor = max(6, max_items // 3)

    for item in facts:
        source = normalize_source_url(str(item.get("source", "") or ""))
        entity = str(item.get("entity", "") or "").strip().lower()
        claim = re.sub(
            r"\s+",
            " ",
            str(item.get("claim", "") or "").strip().lower(),
        )
        signature = claim[:48]
        novelty = 0
        if source and source not in seen_sources:
            novelty += 1
        if entity and entity not in seen_entities:
            novelty += 1
        if signature and signature not in seen_claim_signatures:
            novelty += 1

        if novelty > 0 or len(selected) < diversity_floor:
            selected.append(item)
            if source:
                seen_sources.add(source)
            if entity:
                seen_entities.add(entity)
            if signature:
                seen_claim_signatures.add(signature)
        else:
            deferred.append(item)

        if len(selected) >= max_items:
            return selected

    for item in deferred:
        selected.append(item)
        if len(selected) >= max_items:
            break
    return selected


def select_facts_for_synthesis(
    scored_facts_payload: list[dict],
    quality_threshold: float = FACT_QUALITY_THRESHOLD,
    max_high_quality_facts: int = 36,
    max_total_facts: int = 48,
) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """选择用于证据聚类与覆盖分析的 facts。

    Keep high-quality facts as primary evidence and retain a bounded set of
    lower-scoring counter-evidence / uncertainty samples.
    """
    ordered_facts = sorted(
        scored_facts_payload,
        key=lambda item: float(item.get("composite_score", 0.0)),
        reverse=True,
    )
    high_quality_facts = [
        item
        for item in ordered_facts
        if float(item.get("composite_score", 0.0)) >= quality_threshold
    ]
    high_quality_facts = select_diverse_facts(
        high_quality_facts,
        max_high_quality_facts,
    )
    low_quality_facts = [
        item
        for item in ordered_facts
        if float(item.get("composite_score", 0.0)) < quality_threshold
    ]

    primary_source_urls = {
        normalize_source_url(str(item.get("source", "") or ""))
        for item in high_quality_facts
        if normalize_source_url(str(item.get("source", "") or ""))
    }

    boundary_candidates = []
    for item in low_quality_facts:
        signals = classify_boundary_fact_signals(item)
        if not signals:
            continue

        source_url = normalize_source_url(str(item.get("source", "") or ""))
        text = f"{item.get('time', '')} {item.get('claim', '')}"
        priority = float(item.get("composite_score", 0.0)) + 0.45 * len(signals)
        if source_url and source_url not in primary_source_urls:
            priority += 0.2
        if re.search(r"\b20\d{2}\b", text):
            priority += 0.1

        enriched = dict(item)
        enriched["boundary_signals"] = signals
        enriched["boundary_priority"] = round(priority, 3)
        boundary_candidates.append(enriched)

    boundary_candidates.sort(
        key=lambda item: (
            float(item.get("boundary_priority", 0.0)),
            float(item.get("composite_score", 0.0)),
        ),
        reverse=True,
    )

    boundary_limit = min(
        max(0, max_total_facts - len(high_quality_facts)),
        12,
        max(3, len(high_quality_facts) // 4 if high_quality_facts else 3),
    )
    retained_boundary_facts = []
    seen_keys = {build_fact_identity(item) for item in high_quality_facts}
    for item in boundary_candidates:
        identity = build_fact_identity(item)
        if identity in seen_keys:
            continue
        retained_boundary_facts.append(item)
        seen_keys.add(identity)
        if len(retained_boundary_facts) >= boundary_limit:
            break

    facts_payload = (
        high_quality_facts + retained_boundary_facts
        if high_quality_facts
        else select_diverse_facts(ordered_facts, max_total_facts)
    )
    return (
        facts_payload,
        high_quality_facts,
        low_quality_facts,
        retained_boundary_facts,
    )


def build_fast_evidence_summary(
    batch_summaries: list[str],
    model_name: str,
    max_items: int = 4,
) -> str:
    """Build a compact summary without extra model calls."""
    summaries = [str(item or "").strip() for item in batch_summaries if str(item or "").strip()]
    if not summaries:
        return ""
    lines = []
    for summary in summaries[:max_items]:
        lines.append(
            "- "
            + truncate_content_by_tokens(summary, 220, model_name).strip().lstrip("- ").strip()
        )
    if len(summaries) > max_items:
        lines.append(f"- 另有 {len(summaries) - max_items} 个批次摘要已折叠")
    return "\n".join(lines)


def build_heuristic_coverage_matrix(clusters: list[dict]) -> dict[str, list[str]]:
    """Assign clusters to default sections using lightweight keyword heuristics."""
    coverage = {section: [] for section in FAST_COVERAGE_SECTIONS}
    if not clusters:
        return coverage

    for index, cluster in enumerate(clusters):
        cluster_id = str(cluster.get("cluster_id", "") or "").strip()
        if not cluster_id:
            continue
        text = " ".join(
            str(cluster.get(key, "") or "").strip()
            for key in ("topic", "conflict_notes")
        ).lower()
        section = FAST_COVERAGE_SECTIONS[0]
        if re.search(r"风险|不确定|争议|缺失|延迟|下滑|risk|uncertain|conflict|delay|loss", text):
            section = "风险与不确定性"
        elif re.search(r"对比|差异|竞争|同业|benchmark|peer|compare|versus|vs", text):
            section = "横向对比与差异"
        elif re.search(r"驱动|原因|机制|推动|because|driver|mechanism|catalyst", text):
            section = "驱动因素与机制"
        elif re.search(r"建议|影响|启示|outlook|impact|implication|recommend", text):
            section = "业务影响与建议"
        elif index < len(FAST_COVERAGE_SECTIONS):
            section = FAST_COVERAGE_SECTIONS[index]
        coverage[section].append(cluster_id)

    return coverage


def chunk_facts_for_reduce(
    facts: list[dict],
    max_items_per_batch: int,
    max_batch_tokens: int,
    model_name: str,
) -> list[list[dict]]:
    """Split reduce payloads by both item count and token budget."""
    if not facts:
        return []

    safe_item_limit = max(1, max_items_per_batch)
    safe_token_limit = max(800, max_batch_tokens)
    batches: list[list[dict]] = []
    current_batch: list[dict] = []
    current_tokens = 0

    for fact in facts:
        fact_tokens = count_tokens(json.dumps(fact, ensure_ascii=False), model_name)
        should_split = (
            current_batch
            and (
                len(current_batch) >= safe_item_limit
                or current_tokens + fact_tokens > safe_token_limit
            )
        )
        if should_split:
            batches.append(current_batch)
            current_batch = [fact]
            current_tokens = fact_tokens
            continue

        current_batch.append(fact)
        current_tokens += fact_tokens

    if current_batch:
        batches.append(current_batch)

    return batches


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

    def select_representative_chunk_indexes(
        total_chunks: int,
        max_chunks: int,
    ) -> list[int]:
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
        return sorted(indexes)[:max_chunks]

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
                timeout_seconds=fact_timeout_seconds,
                max_retries=max_retries,
                log_label=log_label,
            )
            return normalize_fact_entries(
                response.facts, chunk_id, max_facts_for_call
            )
        except asyncio.TimeoutError:
            # Timeouts are usually provider-side stalls; do not burn another call.
            raise
        except Exception as e:
            logger.warning(f"{log_label} 结构化解析失败，回退解析: {e}")
            should_split = is_output_length_error(e)
            try:
                fallback_response = await invoke_with_timeout_and_retries(
                    lambda: raw_model.ainvoke([HumanMessage(content=prompt)]),
                    timeout_seconds=fact_timeout_seconds,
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

    def dedupe_facts(facts: list[dict]) -> list[dict]:
        seen = set()
        deduped = []
        for fact in facts:
            claim = str(fact.get("claim", "")).strip()
            source_raw = str(fact.get("source", "")).strip()
            source = normalize_source_url(source_raw) or source_raw
            entity = str(fact.get("entity", "")).strip()
            time_value = str(fact.get("time", "")).strip()
            value = str(fact.get("value", "")).strip()
            unit = str(fact.get("unit", "")).strip()
            key = (claim, source, entity, time_value, value, unit)
            if key in seen:
                continue
            seen.add(key)
            deduped.append(fact)
        return deduped

    extracted_facts = []

    async def extract_chunk_with_backoff(
        chunk_text: str,
        chunk_id: str,
        chunk_budget: int,
        use_fallback_models: bool = False,
        split_depth: int = 0,
    ) -> list[dict]:
        log_label = f"证据抽取[{chunk_id}]"
        model = fallback_fact_model if use_fallback_models else fact_model
        raw_model = fallback_fact_raw_model if use_fallback_models else fact_raw_model
        max_facts_for_call = (
            fallback_max_facts if use_fallback_models else main_max_facts
        )
        try:
            return await run_fact_extraction(
                chunk_text,
                chunk_id,
                model,
                raw_model,
                log_label,
                max_facts_for_call,
                0,
            )
        except asyncio.TimeoutError:
            # Timeouts are expensive; prefer skipping to keep wall-clock bounded.
            logger.warning(f"{log_label} 调用超时，快速跳过该chunk")
            return []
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
                logger.exception(f"证据抽取失败（Chunk {sub_id}）: {e}")
                continue
        return facts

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

    def extract_markdown_label(source: str) -> str:
        if not source:
            return ""
        match = re.search(r"\[([^\]]+)\]\(https?://", source)
        return match.group(1).strip() if match else ""

    def build_source_registry(facts: list[dict]) -> list[dict]:
        registry = []
        seen = set()
        for fact in facts:
            source = str(fact.get("source", "")).strip()
            if not source:
                continue
            normalized_url = normalize_source_url(source)
            if normalized_url and is_valid_http_url(normalized_url):
                if normalized_url in seen:
                    continue
                seen.add(normalized_url)
                label = extract_markdown_label(source)
                if not label:
                    doi = extract_doi_identifier(source)
                    patent_id = extract_patent_identifier(source)
                    if doi:
                        label = f"DOI:{doi}"
                    elif patent_id:
                        label = patent_id
                    elif normalized_url != source:
                        label = source[:160]
                    else:
                        label = urlparse(normalized_url).netloc or normalized_url
                registry.append(
                    {"label": label, "url": normalized_url, "type": "web"}
                )
            else:
                if source in seen:
                    continue
                seen.add(source)
                registry.append({"label": source, "url": "", "type": "internal"})
        return registry

    def normalize_target_text(text: str) -> str:
        return re.sub(r"[\s\(\)（）]", "", text).lower()

    target_keywords = []

    def is_target_related(text: str) -> bool:
        if not target_keywords:
            return True
        normalized = normalize_target_text(text)
        return any(keyword for keyword in target_keywords if keyword in normalized)

    def extract_registry_from_notes(notes_text: str) -> list[dict]:
        if not notes_text:
            return []
        registry = {}
        internal_whitelist = {"[财务数据库]", "[Internal Data]", "[Internal Financial Data]"}

        def add_entry(url: str, label: str, context: str = "") -> None:
            context_text = context or label or url
            if target_keywords and not is_target_related(context_text):
                if label not in internal_whitelist:
                    return
            normalized = normalize_source_url(url)
            if normalized and is_valid_http_url(normalized):
                if normalized not in registry:
                    registry[normalized] = {
                        "label": label
                        or urlparse(normalized).netloc
                        or normalized,
                        "url": normalized,
                        "type": "web",
                    }
                else:
                    if label and len(label) > len(registry[normalized]["label"]):
                        registry[normalized]["label"] = label
            elif label:
                key = f"internal::{label}"
                if key not in registry:
                    registry[key] = {"label": label, "url": "", "type": "internal"}

        registry_match = re.search(
            r"<SOURCE_REGISTRY>(.*?)</SOURCE_REGISTRY>",
            notes_text,
            re.S,
        )
        if registry_match:
            registry_items = load_json_relaxed(registry_match.group(1).strip())
            if isinstance(registry_items, list):
                for item in registry_items:
                    url = str(item.get("url", "")).strip()
                    label = str(
                        item.get("title", "") or item.get("label", "")
                    ).strip()
                    add_entry(url, label, f"{label} {url}")
            elif registry_match.group(1).strip():
                logger.warning("解析 SOURCE_REGISTRY 失败，回退到逐行 URL 提取")

        for line in notes_text.splitlines():
            if "http" not in line:
                continue
            if "|" in line:
                parts = [p.strip() for p in line.split("|")]
                label = parts[0].lstrip("-").strip() if parts else ""
                urls = [part for part in parts if "http" in part]
                for url in urls:
                    add_entry(url, label, line)
                continue
            for url in re.findall(r"https?://[^\s\)\]\}]+", line):
                add_entry(url, "", line)

        return list(registry.values())

    def merge_source_registries(*registries: list[dict]) -> list[dict]:
        merged = []
        url_index = {}
        internal_seen = set()
        for registry in registries:
            for item in registry:
                url = str(item.get("url", "")).strip()
                label = str(item.get("label", "")).strip()
                if url:
                    normalized = normalize_source_url(url)
                    if not normalized or not is_valid_http_url(normalized):
                        continue
                    if normalized not in url_index:
                        entry = {
                            "label": label or urlparse(normalized).netloc or normalized,
                            "url": normalized,
                            "type": "web",
                        }
                        url_index[normalized] = entry
                        merged.append(entry)
                    else:
                        if label and len(label) > len(
                            url_index[normalized].get("label", "")
                        ):
                            url_index[normalized]["label"] = label
                else:
                    if not label:
                        continue
                    key = f"internal::{label}"
                    if key in internal_seen:
                        continue
                    internal_seen.add(key)
                    merged.append(
                        {"label": label, "url": "", "type": "internal"}
                    )
        return merged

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

    def normalize_fact_payload(fact: dict, model_name: str) -> dict:
        claim = str(fact.get("claim", "")).strip()
        if claim:
            claim = truncate_content_by_tokens(claim, 120, model_name)
        entity = str(fact.get("entity", "")).strip()
        if entity:
            entity = truncate_content_by_tokens(entity, 20, model_name)
        time_value = str(fact.get("time", "")).strip()
        if time_value:
            time_value = truncate_content_by_tokens(time_value, 20, model_name)
        value = str(fact.get("value", "")).strip()
        if value:
            value = truncate_content_by_tokens(value, 8, model_name)
        unit = str(fact.get("unit", "")).strip()
        if unit:
            unit = truncate_content_by_tokens(unit, 8, model_name)
        source = normalize_source_url(str(fact.get("source", "")).strip()) or str(
            fact.get("source", "")
        ).strip()
        if source:
            source = truncate_content_by_tokens(source, 32, model_name)
        return {
            "fact_id": fact.get("fact_id", ""),
            "claim": claim,
            "entity": entity,
            "time": time_value,
            "value": value,
            "unit": unit,
            "source": source,
        }

    def chunk_list(items: list[object], chunk_size: int) -> list[list[object]]:
        if chunk_size <= 0:
            return [items]
        return [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]

    def dedupe_list(items: list[str]) -> list[str]:
        seen = set()
        result = []
        for item in items:
            value = str(item or "").strip()
            if not value or value in seen:
                continue
            seen.add(value)
            result.append(value)
        return result

    def build_cluster_summaries(clusters: list[dict]) -> list[dict]:
        summaries = []
        for cluster in clusters:
            summaries.append(
                {
                    "cluster_id": cluster.get("cluster_id", ""),
                    "topic": cluster.get("topic", ""),
                    "sources": (cluster.get("sources") or [])[:3],
                    "fact_ids": (cluster.get("fact_ids") or [])[:5],
                }
            )
        return summaries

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

    summary_model_config = {
        **model_config,
        "max_tokens": min(configurable.evidence_synthesis_model_max_tokens, 2048),
    }
    summary_model = (
        configurable_model.with_structured_output(Summary)
        .with_retry(stop_after_attempt=configurable.max_structured_output_retries)
        .with_config(summary_model_config)
    )
    sections_model = (
        configurable_model.with_structured_output(CoverageSections)
        .with_retry(stop_after_attempt=configurable.max_structured_output_retries)
        .with_config(summary_model_config)
    )
    coverage_model = (
        configurable_model.with_structured_output(CoverageMatrixResult)
        .with_retry(stop_after_attempt=configurable.max_structured_output_retries)
        .with_config(summary_model_config)
    )

    async def merge_batch_summaries(batch_summaries: list[str]) -> str:
        summaries = [s for s in batch_summaries if s.strip()]
        if not summaries:
            return ""
        if len(summaries) == 1:
            return summaries[0]
        batch_size = max(2, configurable.evidence_synthesis_summary_batch_size)
        current = summaries
        while len(current) > 1:
            next_round = []
            for group in chunk_list(current, batch_size):
                group_text = "\n".join(f"- {s}" for s in group)
                prompt = evidence_summary_merge_prompt.format(
                    batch_summaries=group_text
                )
                try:
                    response = await invoke_with_timeout_and_retries(
                        lambda: summary_model.ainvoke(
                            [HumanMessage(content=prompt)]
                        ),
                        timeout_seconds=configurable.evidence_synthesis_timeout_seconds,
                        max_retries=configurable.evidence_synthesis_timeout_retries,
                        log_label="证据摘要合并",
                    )
                    merged = str(response.summary or "").strip()
                except Exception as e:
                    logger.exception(f"证据摘要合并失败: {e}")
                    merged = "\n".join(group)
                next_round.append(merged)
            current = next_round
        return current[0]

    async def extract_coverage_sections(research_brief: str) -> list[str]:
        if not research_brief.strip():
            return fallback_dimension_sections
        prompt = evidence_coverage_sections_prompt.format(
            research_brief=research_brief
        )
        try:
            response = await invoke_with_timeout_and_retries(
                lambda: sections_model.ainvoke([HumanMessage(content=prompt)]),
                timeout_seconds=configurable.evidence_synthesis_timeout_seconds,
                max_retries=configurable.evidence_synthesis_timeout_retries,
                log_label="覆盖章节提取",
            )
            sections = [s.strip() for s in response.sections if s.strip()]
            if len(sections) < 4:
                for item in fallback_dimension_sections:
                    if item not in sections:
                        sections.append(item)
                    if len(sections) >= 4:
                        break
            return sections
        except Exception as e:
            logger.exception(f"覆盖章节提取失败: {e}")
            return fallback_dimension_sections

    async def build_coverage_matrix(
        clusters: list[dict], sections: list[str]
    ) -> dict:
        if not clusters:
            return {}
        cluster_summaries = build_cluster_summaries(clusters)
        batch_size = max(
            50, configurable.evidence_synthesis_coverage_clusters_per_batch
        )
        coverage = {}
        for batch in chunk_list(cluster_summaries, batch_size):
            clusters_json = json.dumps(batch, ensure_ascii=False)
            sections_text = (
                "\n".join(f"- {s}" for s in sections)
                if sections
                else "自动提取"
            )
            prompt = evidence_coverage_prompt.format(
                research_brief=state.get("research_brief", ""),
                sections=sections_text,
                clusters_json=clusters_json,
            )
            try:
                response = await invoke_with_timeout_and_retries(
                    lambda: coverage_model.ainvoke(
                        [HumanMessage(content=prompt)]
                    ),
                    timeout_seconds=configurable.evidence_synthesis_timeout_seconds,
                    max_retries=configurable.evidence_synthesis_timeout_retries,
                    log_label="覆盖矩阵生成",
                )
                partial = response.coverage_matrix or {}
                for section, ids in partial.items():
                    if section not in coverage:
                        coverage[section] = []
                    for cluster_id in ids or []:
                        if cluster_id not in coverage[section]:
                            coverage[section].append(cluster_id)
            except Exception as e:
                logger.exception(f"覆盖矩阵生成失败: {e}")
                continue
        return coverage

    def run_fast_synthesis(
        selected_facts: list[dict],
    ) -> tuple[str, dict, list[str], list[dict]]:
        """Return heuristic evidence_summary/coverage_matrix/conflicts/clusters."""

        fact_lookup = {
            str(fact.get("fact_id", "")).strip(): fact
            for fact in evidence_facts
            if str(fact.get("fact_id", "")).strip()
        }

        def assign_section(fact: dict) -> str:
            text = " ".join(
                str(fact.get(key, "") or "").strip()
                for key in ("claim", "entity", "time")
            ).lower()
            if re.search(
                r"风险|不确定|争议|缺失|延迟|下滑|risk|uncertain|conflict|delay|loss",
                text,
            ):
                return "风险与不确定性"
            if re.search(
                r"对比|差异|竞争|同业|benchmark|peer|compare|versus|vs",
                text,
            ):
                return "横向对比与差异"
            if re.search(
                r"驱动|原因|机制|推动|because|driver|mechanism|catalyst",
                text,
            ):
                return "驱动因素与机制"
            if re.search(
                r"建议|影响|启示|outlook|impact|implication|recommend",
                text,
            ):
                return "业务影响与建议"
            return "现状与关键事实"

        section_fact_ids: dict[str, list[str]] = {
            section: [] for section in fallback_dimension_sections
        }
        for item in selected_facts:
            fact_id = str(item.get("fact_id", "")).strip()
            if not fact_id:
                continue
            section = assign_section(item)
            section_fact_ids.setdefault(section, []).append(fact_id)

        clusters: list[dict] = []
        coverage: dict[str, list[str]] = {
            section: [] for section in fallback_dimension_sections
        }
        conflicts: list[str] = []
        cluster_counter = 1

        for section in fallback_dimension_sections:
            fact_ids = section_fact_ids.get(section) or []
            if not fact_ids:
                continue

            entity_buckets: dict[str, list[str]] = {}
            for fact_id in fact_ids:
                fact = fact_lookup.get(fact_id, {})
                entity = str(fact.get("entity", "") or "").strip() or "（未标注主体）"
                entity_buckets.setdefault(entity, []).append(fact_id)

            for entity, bucket in sorted(
                entity_buckets.items(), key=lambda item: len(item[1]), reverse=True
            ):
                sources: list[str] = []
                has_conflict = False
                for fid in bucket:
                    fact = fact_lookup.get(fid, {})
                    src = normalize_source_url(str(fact.get("source", "") or "")) or str(
                        fact.get("source", "") or ""
                    ).strip()
                    if src and src not in sources:
                        sources.append(src)
                    signals = classify_boundary_fact_signals(fact)
                    if signals:
                        has_conflict = True
                if has_conflict:
                    conflicts.append(
                        f"{section}: {entity} 存在争议/风险/不确定性信号"
                    )

                cluster_id = f"H{cluster_counter:03d}"
                cluster_counter += 1
                clusters.append(
                    {
                        "cluster_id": cluster_id,
                        "topic": f"{section} | {entity}",
                        "fact_ids": bucket[:12],
                        "sources": sources[:4],
                        "conflict": has_conflict,
                        "conflict_notes": "",
                    }
                )
                coverage.setdefault(section, []).append(cluster_id)
                if len(clusters) >= 18:
                    break
            if len(clusters) >= 18:
                break

        conflicts = dedupe_list(conflicts)[:12]

        summary_lines: list[str] = []
        for section in fallback_dimension_sections:
            fact_ids = section_fact_ids.get(section) or []
            if not fact_ids:
                continue
            summary_lines.append(f"## {section}")
            for fid in fact_ids[:6]:
                fact = fact_lookup.get(fid, {})
                claim = str(fact.get("claim", "")).strip()
                if not claim:
                    continue
                citation = format_source_link(
                    str(fact.get("source", "")).strip(),
                    registry_map,
                )
                summary_lines.append(f"- {claim} {citation}".strip())
            summary_lines.append("")
        summary = "\n".join(summary_lines).strip()

        return summary, coverage, conflicts, clusters

    if use_fast_evidence_mode:
        logger.info(
            "证据综合启用极速模式: 跳过 LLM reduce，使用启发式聚类与覆盖"
        )
        (
            evidence_summary,
            coverage_matrix,
            conflict_notes,
            evidence_clusters,
        ) = run_fast_synthesis(facts_payload)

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
            ) = run_fast_synthesis(facts_payload)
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
        ) = run_fast_synthesis(facts_payload)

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
