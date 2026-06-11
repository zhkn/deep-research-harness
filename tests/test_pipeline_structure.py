"""Tests for pipeline module boundaries."""

from __future__ import annotations

import ast
from pathlib import Path


def test_deep_researcher_compatibility_module_has_been_removed() -> None:
    repo_root = Path(__file__).resolve().parents[1]

    assert not (repo_root / "deep_researcher.py").exists()

    scanned_dirs = ["api", "core", "harness", "modules", "pipeline", "report", "tests"]
    python_files: list[Path] = []
    for directory in scanned_dirs:
        python_files.extend((repo_root / directory).rglob("*.py"))
    python_files.extend(path for path in repo_root.glob("*.py") if path.name != "deep_researcher.py")

    offenders: list[str] = []
    for path in python_files:
        if path == Path(__file__).resolve():
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                if any(alias.name == "deep_researcher" for alias in node.names):
                    offenders.append(str(path.relative_to(repo_root)))
            elif isinstance(node, ast.ImportFrom) and node.module == "deep_researcher":
                offenders.append(str(path.relative_to(repo_root)))

    assert offenders == []


def test_brief_nodes_live_in_pipeline_brief_module() -> None:
    from pipeline import brief

    assert brief.clarify_with_user.__module__ == "pipeline.brief"
    assert brief.write_research_brief.__module__ == "pipeline.brief"


def test_delivery_node_lives_in_pipeline_delivery_module() -> None:
    from pipeline import delivery

    assert delivery.delivery_decision.__module__ == "pipeline.delivery"


def test_findings_node_lives_in_pipeline_findings_module() -> None:
    from pipeline import findings

    assert findings.structured_findings_generation.__module__ == "pipeline.findings"


def test_final_report_node_lives_in_pipeline_final_report_module() -> None:
    import asyncio

    from pipeline import final_report, final_report_planning

    assert (
        final_report_planning.build_report_blueprint.__module__
        == "pipeline.final_report_planning"
    )
    assert final_report.build_report_blueprint is final_report_planning.build_report_blueprint
    assert final_report.final_report_generation.__module__ == "pipeline.final_report"
    assert final_report.asyncio is asyncio


def test_final_report_orchestration_helpers_live_in_orchestration_module() -> None:
    from pipeline import final_report, final_report_orchestration

    assert (
        final_report_orchestration.generate_parallel_report_from_contract.__module__
        == "pipeline.final_report_orchestration"
    )
    assert (
        final_report.generate_parallel_report_from_contract
        is final_report_orchestration.generate_parallel_report_from_contract
    )


def test_final_report_repair_helpers_live_in_repair_module() -> None:
    from pipeline import final_report, final_report_repair

    assert (
        final_report_repair.parse_section_supplements.__module__
        == "pipeline.final_report_repair"
    )
    assert (
        final_report_repair.build_section_budget_repair_prompt.__module__
        == "pipeline.final_report_repair"
    )
    assert (
        final_report_repair.build_incremental_expansion_prompt.__module__
        == "pipeline.final_report_repair"
    )
    assert (
        final_report_repair.apply_section_supplements_to_report_body.__module__
        == "pipeline.final_report_repair"
    )
    assert (
        final_report_repair.build_global_length_repair_prompt.__module__
        == "pipeline.final_report_repair"
    )
    assert (
        final_report_repair.should_accept_length_repair.__module__
        == "pipeline.final_report_repair"
    )
    assert (
        final_report_repair.prepare_length_repair_output.__module__
        == "pipeline.final_report_repair"
    )
    assert (
        final_report_repair.prepare_single_repair_output.__module__
        == "pipeline.final_report_repair"
    )
    assert (
        final_report_repair.run_section_budget_repair.__module__
        == "pipeline.final_report_repair"
    )
    assert (
        final_report_repair.run_incremental_expansion.__module__
        == "pipeline.final_report_repair"
    )
    assert (
        final_report_repair.run_global_length_repair.__module__
        == "pipeline.final_report_repair"
    )
    assert (
        final_report_repair.run_monolithic_report_repair.__module__
        == "pipeline.final_report_repair"
    )
    assert final_report.parse_section_supplements is final_report_repair.parse_section_supplements
    assert (
        final_report.build_section_budget_repair_prompt
        is final_report_repair.build_section_budget_repair_prompt
    )
    assert (
        final_report.build_incremental_expansion_prompt
        is final_report_repair.build_incremental_expansion_prompt
    )
    assert (
        final_report.apply_section_supplements_to_report_body
        is final_report_repair.apply_section_supplements_to_report_body
    )
    assert (
        final_report.build_global_length_repair_prompt
        is final_report_repair.build_global_length_repair_prompt
    )
    assert (
        final_report.should_accept_length_repair
        is final_report_repair.should_accept_length_repair
    )
    assert (
        final_report.prepare_length_repair_output
        is final_report_repair.prepare_length_repair_output
    )
    assert (
        final_report.prepare_single_repair_output
        is final_report_repair.prepare_single_repair_output
    )
    assert (
        final_report.run_global_length_repair
        is final_report_repair.run_global_length_repair
    )


def test_final_report_length_repair_helpers_live_in_length_repair_module() -> None:
    from pipeline import final_report, final_report_length_repair

    assert (
        final_report_length_repair.apply_length_repairs.__module__
        == "pipeline.final_report_length_repair"
    )
    assert final_report.apply_length_repairs is final_report_length_repair.apply_length_repairs


def test_final_report_finalization_helpers_live_in_finalization_module() -> None:
    from pipeline import final_report_finalization

    assert (
        final_report_finalization.finalize_report_for_verification.__module__
        == "pipeline.final_report_finalization"
    )


def test_final_report_handoff_helpers_live_in_handoff_module() -> None:
    from pipeline import final_report, final_report_handoff

    assert (
        final_report_handoff.finalize_and_verify_report.__module__
        == "pipeline.final_report_handoff"
    )
    assert (
        final_report.finalize_and_verify_report
        is final_report_handoff.finalize_and_verify_report
    )


def test_final_report_budget_helpers_live_in_budget_module() -> None:
    from pipeline import final_report, final_report_budget

    assert final_report_budget.extract_token_limits.__module__ == "pipeline.final_report_budget"
    assert final_report_budget.compute_safety_tokens.__module__ == "pipeline.final_report_budget"
    assert final_report_budget.compute_prompt_budget.__module__ == "pipeline.final_report_budget"
    assert final_report.extract_token_limits is final_report_budget.extract_token_limits
    assert final_report.compute_safety_tokens is final_report_budget.compute_safety_tokens
    assert final_report.compute_prompt_budget is final_report_budget.compute_prompt_budget


def test_final_report_token_retry_helpers_live_in_token_retry_module() -> None:
    from pipeline import final_report, final_report_token_retry

    assert (
        final_report_token_retry.handle_token_limit_retry.__module__
        == "pipeline.final_report_token_retry"
    )
    assert (
        final_report.handle_token_limit_retry
        is final_report_token_retry.handle_token_limit_retry
    )


def test_final_report_contract_helpers_live_in_contract_module() -> None:
    from pipeline import final_report, final_report_contract

    assert (
        final_report_contract.generate_report_contract_with_plan.__module__
        == "pipeline.final_report_contract"
    )
    assert (
        final_report.generate_report_contract_with_plan
        is final_report_contract.generate_report_contract_with_plan
    )


def test_final_report_text_helpers_live_in_text_module() -> None:
    from pipeline import final_report, final_report_text

    assert final_report_text.split_sources_section.__module__ == "pipeline.final_report_text"
    assert final_report_text.clean_section_supplement.__module__ == "pipeline.final_report_text"
    assert (
        final_report_text.strip_invalid_inline_reference_markers.__module__
        == "pipeline.final_report_text"
    )
    assert final_report_text.insert_section_supplements.__module__ == "pipeline.final_report_text"
    assert final_report.split_sources_section is final_report_text.split_sources_section
    assert final_report.clean_section_supplement is final_report_text.clean_section_supplement
    assert (
        final_report.strip_invalid_inline_reference_markers
        is final_report_text.strip_invalid_inline_reference_markers
    )


def test_final_report_source_helpers_live_in_sources_module() -> None:
    from pipeline import final_report, final_report_sources

    assert (
        final_report_sources.prepare_final_report_source_context.__module__
        == "pipeline.final_report_sources"
    )
    assert final_report_sources.build_citation_registry.__module__ == "pipeline.final_report_sources"
    assert final_report_sources.clean_source_registry.__module__ == "pipeline.final_report_sources"
    assert final_report_sources.rank_source_registry.__module__ == "pipeline.final_report_sources"
    assert final_report_sources.finalize_report_citations.__module__ == "pipeline.final_report_sources"
    assert final_report_sources.align_evidence_digest_citations.__module__ == "pipeline.final_report_sources"
    assert (
        final_report.prepare_final_report_source_context
        is final_report_sources.prepare_final_report_source_context
    )
    assert final_report.build_citation_registry is final_report_sources.build_citation_registry
    assert final_report.clean_source_registry is final_report_sources.clean_source_registry
    assert final_report.rank_source_registry is final_report_sources.rank_source_registry
    assert final_report.finalize_report_citations is final_report_sources.finalize_report_citations
    assert (
        final_report.align_evidence_digest_citations
        is final_report_sources.align_evidence_digest_citations
    )


def test_final_report_persistence_helpers_live_in_persistence_module() -> None:
    from pipeline import final_report, final_report_persistence

    assert (
        final_report_persistence.save_final_report_locally.__module__
        == "pipeline.final_report_persistence"
    )
    assert (
        final_report.save_final_report_locally
        is final_report_persistence.save_final_report_locally
    )


def test_final_report_guardrail_helpers_live_in_guardrails_module() -> None:
    from pipeline import final_report, final_report_guardrails

    assert (
        final_report_guardrails.build_structured_findings_guardrails.__module__
        == "pipeline.final_report_guardrails"
    )
    assert (
        final_report.build_structured_findings_guardrails
        is final_report_guardrails.build_structured_findings_guardrails
    )


def test_final_report_grounding_helpers_live_in_grounding_module() -> None:
    from pipeline import final_report, final_report_grounding

    assert final_report_grounding.ensure_sources_in_report.__module__ == "pipeline.final_report_grounding"
    assert final_report_grounding.compute_coverage.__module__ == "pipeline.final_report_grounding"
    assert (
        final_report_grounding.build_cluster_grounding_supplements.__module__
        == "pipeline.final_report_grounding"
    )
    assert (
        final_report_grounding.build_section_reference_supplements.__module__
        == "pipeline.final_report_grounding"
    )
    assert final_report_grounding.measure_report_grounding.__module__ == "pipeline.final_report_grounding"
    assert final_report_grounding.apply_report_grounding.__module__ == "pipeline.final_report_grounding"
    assert final_report.ensure_sources_in_report is final_report_grounding.ensure_sources_in_report
    assert final_report.compute_coverage is final_report_grounding.compute_coverage
    assert (
        final_report.build_cluster_grounding_supplements
        is final_report_grounding.build_cluster_grounding_supplements
    )


def test_final_report_url_extraction_helper_is_bound() -> None:
    import researcher_loop_utils
    from pipeline import final_report

    assert final_report.extract_urls_from_text is researcher_loop_utils.extract_urls_from_text


def test_final_report_verification_helpers_live_in_verification_module() -> None:
    from pipeline import final_report, final_report_verification

    assert (
        final_report_verification.verify_report_output.__module__
        == "pipeline.final_report_verification"
    )
    assert (
        final_report_verification.verify_current_report_output.__module__
        == "pipeline.final_report_verification"
    )
    assert (
        final_report_verification.effective_minimum_body_chars.__module__
        == "pipeline.final_report_verification"
    )
    assert (
        final_report_verification.run_report_verification_repairs.__module__
        == "pipeline.final_report_verification"
    )
    assert final_report.verify_report_output is final_report_verification.verify_report_output
    assert (
        final_report.verify_current_report_output
        is final_report_verification.verify_current_report_output
    )
    assert (
        final_report.effective_minimum_body_chars
        is final_report_verification.effective_minimum_body_chars
    )


def test_final_report_writer_helpers_live_in_writer_module() -> None:
    from pipeline import final_report, final_report_writer

    assert final_report_writer.call_report_writer.__module__ == "pipeline.final_report_writer"
    assert final_report.call_report_writer is final_report_writer.call_report_writer


def test_final_report_state_helpers_live_in_state_module() -> None:
    from pipeline import final_report, final_report_state

    assert (
        final_report_state.build_success_report_update.__module__
        == "pipeline.final_report_state"
    )
    assert (
        final_report_state.build_failure_report_update.__module__
        == "pipeline.final_report_state"
    )
    assert (
        final_report.build_success_report_update
        is final_report_state.build_success_report_update
    )
    assert (
        final_report.build_failure_report_update
        is final_report_state.build_failure_report_update
    )


def test_final_report_postprocess_helpers_live_in_postprocess_module() -> None:
    from pipeline import final_report, final_report_postprocess

    assert (
        final_report_postprocess.resolve_report_length_policy.__module__
        == "pipeline.final_report_postprocess"
    )
    assert (
        final_report_postprocess.apply_reference_supplements_to_report.__module__
        == "pipeline.final_report_postprocess"
    )
    assert (
        final_report.resolve_report_length_policy
        is final_report_postprocess.resolve_report_length_policy
    )
    assert (
        final_report.apply_reference_supplements_to_report
        is final_report_postprocess.apply_reference_supplements_to_report
    )


def test_final_report_coverage_repair_helpers_live_in_coverage_repair_module() -> None:
    from pipeline import final_report, final_report_coverage_repair

    assert (
        final_report_coverage_repair.apply_grounding_and_maybe_repair.__module__
        == "pipeline.final_report_coverage_repair"
    )
    assert (
        final_report.apply_grounding_and_maybe_repair
        is final_report_coverage_repair.apply_grounding_and_maybe_repair
    )


def test_final_report_section_helpers_live_in_sections_module() -> None:
    from pipeline import final_report, final_report_sections

    assert final_report_sections.format_section_list.__module__ == "pipeline.final_report_sections"
    assert final_report_sections.section_minimum_citations.__module__ == "pipeline.final_report_sections"
    assert final_report_sections.clean_heading_text.__module__ == "pipeline.final_report_sections"
    assert final_report_sections.build_section_fallback_body.__module__ == "pipeline.final_report_sections"
    assert (
        final_report_sections.resolve_section_attempt_plan.__module__
        == "pipeline.final_report_sections"
    )
    assert final_report.format_section_list is final_report_sections.format_section_list
    assert final_report.section_minimum_citations is final_report_sections.section_minimum_citations
    assert final_report.clean_heading_text is final_report_sections.clean_heading_text
    assert final_report.build_section_fallback_body is final_report_sections.build_section_fallback_body
    assert (
        final_report.resolve_section_attempt_plan
        is final_report_sections.resolve_section_attempt_plan
    )


def test_final_report_prompting_helpers_live_in_prompting_module() -> None:
    from pipeline import final_report, final_report_prompting

    assert (
        final_report_prompting.build_final_report_prompt.__module__
        == "pipeline.final_report_prompting"
    )
    assert (
        final_report_prompting.build_section_expansion_context.__module__
        == "pipeline.final_report_prompting"
    )
    assert (
        final_report_prompting.build_section_generation_prompt.__module__
        == "pipeline.final_report_prompting"
    )
    assert (
        final_report_prompting.truncate_findings_preserving_sources.__module__
        == "pipeline.final_report_prompting"
    )
    assert (
        final_report.build_final_report_prompt
        is final_report_prompting.build_final_report_prompt
    )
    assert (
        final_report.build_section_expansion_context
        is final_report_prompting.build_section_expansion_context
    )
    assert (
        final_report.build_section_generation_prompt
        is final_report_prompting.build_section_generation_prompt
    )
    assert (
        final_report.truncate_findings_preserving_sources
        is final_report_prompting.truncate_findings_preserving_sources
    )


def test_final_report_section_packet_helpers_live_in_packet_module() -> None:
    from pipeline import final_report, final_report_section_packets

    assert (
        final_report_section_packets.build_section_cluster_packets.__module__
        == "pipeline.final_report_section_packets"
    )
    assert (
        final_report_section_packets.prioritize_section_cluster_packets.__module__
        == "pipeline.final_report_section_packets"
    )
    assert (
        final_report_section_packets.resolve_section_cluster_packets.__module__
        == "pipeline.final_report_section_packets"
    )
    assert (
        final_report.build_section_cluster_packets
        is final_report_section_packets.build_section_cluster_packets
    )
    assert (
        final_report.prioritize_section_cluster_packets
        is final_report_section_packets.prioritize_section_cluster_packets
    )
    assert (
        final_report.resolve_section_cluster_packets
        is final_report_section_packets.resolve_section_cluster_packets
    )


def test_final_report_evidence_pack_helpers_live_in_evidence_pack_module() -> None:
    from pipeline import final_report, final_report_evidence_pack

    assert (
        final_report_evidence_pack.build_local_evidence_pack.__module__
        == "pipeline.final_report_evidence_pack"
    )
    assert (
        final_report_evidence_pack.build_local_evidence_pack_for_section.__module__
        == "pipeline.final_report_evidence_pack"
    )
    assert (
        final_report.build_local_evidence_pack
        is final_report_evidence_pack.build_local_evidence_pack
    )
    assert (
        final_report.build_local_evidence_pack_for_section
        is final_report_evidence_pack.build_local_evidence_pack_for_section
    )


def test_final_report_section_enrichment_helpers_live_in_enrichment_module() -> None:
    from pipeline import final_report, final_report_section_enrichment
    from report import citations

    assert (
        final_report_section_enrichment.ground_section_body_with_evidence.__module__
        == "pipeline.final_report_section_enrichment"
    )
    assert (
        final_report_section_enrichment.enrich_section_body_with_local_citations.__module__
        == "pipeline.final_report_section_enrichment"
    )
    assert (
        final_report.ground_section_body_with_evidence
        is final_report_section_enrichment.ground_section_body_with_evidence
    )
    assert (
        final_report.enrich_section_body_with_local_citations
        is final_report_section_enrichment.enrich_section_body_with_local_citations
    )
    assert (
        final_report.strip_unsupported_numeric_references
        is citations.strip_unsupported_numeric_references
    )


def test_final_report_fallback_helpers_live_in_fallback_module() -> None:
    from pipeline import final_report, final_report_fallback

    assert (
        final_report_fallback.prepare_fallback_report_output.__module__
        == "pipeline.final_report_fallback"
    )
    assert (
        final_report_fallback.build_fallback_report_update.__module__
        == "pipeline.final_report_fallback"
    )
    assert (
        final_report_fallback.build_deterministic_fallback_result.__module__
        == "pipeline.final_report_fallback"
    )
    assert (
        final_report_fallback.build_heuristic_terminal_section.__module__
        == "pipeline.final_report_fallback"
    )
    assert (
        final_report_fallback.build_deterministic_report_from_contract.__module__
        == "pipeline.final_report_fallback"
    )
    assert (
        final_report_fallback.build_deterministic_report.__module__
        == "pipeline.final_report_fallback"
    )
    assert (
        final_report.build_heuristic_terminal_section
        is final_report_fallback.build_heuristic_terminal_section
    )
    assert (
        final_report.build_deterministic_report_from_contract
        is final_report_fallback.build_deterministic_report_from_contract
    )
    assert (
        final_report.build_deterministic_report
        is final_report_fallback.build_deterministic_report
    )
    assert (
        final_report.build_deterministic_fallback_result
        is final_report_fallback.build_deterministic_fallback_result
    )


def test_final_report_prompt_field_helpers_live_in_prompt_fields_module() -> None:
    from pipeline import final_report, final_report_prompt_fields

    assert (
        final_report_prompt_fields.truncate_prompt_field.__module__
        == "pipeline.final_report_prompt_fields"
    )
    assert (
        final_report_prompt_fields.apply_prompt_field_caps.__module__
        == "pipeline.final_report_prompt_fields"
    )
    assert (
        final_report_prompt_fields.compact_prompt_fields_to_budget.__module__
        == "pipeline.final_report_prompt_fields"
    )
    assert (
        final_report.truncate_prompt_field
        is final_report_prompt_fields.truncate_prompt_field
    )
    assert (
        final_report.apply_prompt_field_caps
        is final_report_prompt_fields.apply_prompt_field_caps
    )
    assert (
        final_report.compact_prompt_fields_to_budget
        is final_report_prompt_fields.compact_prompt_fields_to_budget
    )
