"""Delivery-decision node for the top-level Deep Research graph.

顶层研究图中的交付模式决策节点。
"""

import json
import logging
import re
from typing import Literal

from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from core.configuration import Configuration
from core.shared_utils import safe_ratio
from core.state import AgentState, DeliveryDecisionResult
from modules.evidence_module import normalize_source_url
from report.contract import build_fallback_report_contract
from researcher_loop_utils import extract_urls_from_text

logger = logging.getLogger("DeepResearch")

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
