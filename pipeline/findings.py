"""Structured-findings node for the top-level Deep Research graph.

顶层研究图中的结构化发现节点。
"""

import json
import logging
from typing import Literal

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from core.configuration import Configuration
from core.model_clients import get_api_key_for_model, invoke_with_timeout_and_retries
from core.shared_utils import extract_json_object_from_text
from core.state import AgentState
from core.token_utils import count_tokens, truncate_content_preserving_head_tail
from prompts.templates import structured_findings_compact_prompt
from structured_findings_utils import (
    build_compact_structured_findings_packet,
    build_heuristic_structured_findings,
    merge_structured_findings_payload,
    should_short_circuit_structured_findings,
)

logger = logging.getLogger("DeepResearch")

configurable_model = init_chat_model(
    configurable_fields=("model", "max_tokens", "api_key"),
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
