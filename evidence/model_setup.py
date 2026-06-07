"""Model setup helpers for evidence synthesis.

证据综合模型装配辅助函数。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from core.model_clients import get_api_key_for_model
from evidence.extraction_guards import compute_compact_fact_limit


@dataclass(frozen=True)
class EvidenceModelBundle:
    """Configured model handles and limits for evidence synthesis.

    证据综合节点使用的模型实例与限制参数。
    """

    model_name: str
    fact_model: Any
    fallback_fact_model: Any
    fact_raw_model: Any
    fallback_fact_raw_model: Any
    reduce_model: Any
    fact_timeout_seconds: int
    fact_max_tokens: int
    fallback_fact_max_tokens: int
    main_max_facts: int
    fallback_max_facts: int


def build_evidence_model_bundle(
    *,
    configurable: Any,
    config: Any,
    configurable_model: Any,
    fact_schema: type[Any],
    reduce_schema: type[Any],
) -> EvidenceModelBundle:
    """Build all model handles needed by evidence synthesis.

    构造证据综合所需的结构化模型、原始模型和超时限制。
    """

    model_name = configurable.evidence_synthesis_model
    model_config = {
        "model": model_name,
        "api_key": get_api_key_for_model(model_name, config),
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
        configurable_model.with_structured_output(fact_schema)
        .with_retry(stop_after_attempt=configurable.max_structured_output_retries)
        .with_config(fact_model_config)
    )
    fallback_fact_model = (
        configurable_model.with_structured_output(fact_schema)
        .with_retry(stop_after_attempt=configurable.max_structured_output_retries)
        .with_config(fallback_fact_model_config)
    )
    fact_raw_model = configurable_model.with_config(fact_model_config)
    fallback_fact_raw_model = configurable_model.with_config(
        fallback_fact_model_config
    )
    reduce_model = (
        configurable_model.with_structured_output(reduce_schema)
        .with_retry(stop_after_attempt=configurable.max_structured_output_retries)
        .with_config(reduce_model_config)
    )
    fact_timeout_seconds = min(
        configurable.evidence_synthesis_timeout_seconds,
        max(45, configurable.llm_request_timeout_seconds),
        180,
    )
    return EvidenceModelBundle(
        model_name=model_name,
        fact_model=fact_model,
        fallback_fact_model=fallback_fact_model,
        fact_raw_model=fact_raw_model,
        fallback_fact_raw_model=fallback_fact_raw_model,
        reduce_model=reduce_model,
        fact_timeout_seconds=fact_timeout_seconds,
        fact_max_tokens=fact_max_tokens,
        fallback_fact_max_tokens=fallback_fact_max_tokens,
        main_max_facts=main_max_facts,
        fallback_max_facts=fallback_max_facts,
    )
