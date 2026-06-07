"""Tests for evidence module boundaries."""

from __future__ import annotations


def test_evidence_coverage_helpers_live_in_coverage_module() -> None:
    from evidence import coverage
    from modules import evidence_module

    assert coverage.compute_section_coverage_ratio.__module__ == "evidence.coverage"
    assert coverage.compute_fact_source_count.__module__ == "evidence.coverage"
    assert coverage.compute_citation_candidate_count.__module__ == "evidence.coverage"
    assert coverage.normalize_source_url.__module__ == "evidence.coverage"
    assert coverage.is_valid_http_url.__module__ == "evidence.coverage"
    assert coverage.format_source_link.__module__ == "evidence.coverage"

    assert evidence_module.compute_section_coverage_ratio is coverage.compute_section_coverage_ratio
    assert evidence_module.compute_fact_source_count is coverage.compute_fact_source_count
    assert (
        evidence_module.compute_citation_candidate_count
        is coverage.compute_citation_candidate_count
    )
    assert evidence_module.normalize_source_url is coverage.normalize_source_url
    assert evidence_module.is_valid_http_url is coverage.is_valid_http_url
    assert evidence_module.format_source_link is coverage.format_source_link


def test_evidence_fact_helpers_live_in_facts_module() -> None:
    from evidence import facts
    from modules import evidence_module

    assert facts.estimate_fact_quality_score.__module__ == "evidence.facts"
    assert facts.classify_boundary_fact_signals.__module__ == "evidence.facts"
    assert facts.build_fact_identity.__module__ == "evidence.facts"
    assert facts.select_diverse_facts.__module__ == "evidence.facts"
    assert facts.select_facts_for_synthesis.__module__ == "evidence.facts"

    assert evidence_module.estimate_fact_quality_score is facts.estimate_fact_quality_score
    assert (
        evidence_module.classify_boundary_fact_signals
        is facts.classify_boundary_fact_signals
    )
    assert evidence_module.build_fact_identity is facts.build_fact_identity
    assert evidence_module.select_diverse_facts is facts.select_diverse_facts
    assert evidence_module.select_facts_for_synthesis is facts.select_facts_for_synthesis


def test_evidence_cluster_helpers_live_in_clusters_module() -> None:
    from evidence import clusters
    from modules import evidence_module

    assert clusters.build_heuristic_coverage_matrix.__module__ == "evidence.clusters"
    assert evidence_module.FAST_COVERAGE_SECTIONS is clusters.FAST_COVERAGE_SECTIONS
    assert (
        evidence_module.build_heuristic_coverage_matrix
        is clusters.build_heuristic_coverage_matrix
    )


def test_evidence_synthesis_helpers_live_in_synthesis_module() -> None:
    from evidence import synthesis
    from modules import evidence_module

    assert synthesis.build_fast_evidence_summary.__module__ == "evidence.synthesis"
    assert synthesis.chunk_facts_for_reduce.__module__ == "evidence.synthesis"

    assert (
        evidence_module.build_fast_evidence_summary
        is synthesis.build_fast_evidence_summary
    )
    assert evidence_module.chunk_facts_for_reduce is synthesis.chunk_facts_for_reduce


def test_evidence_extraction_helpers_live_in_extraction_module() -> None:
    from evidence import extraction
    from modules import evidence_module

    assert extraction.split_text_by_tokens.__module__ == "evidence.extraction"
    assert (
        extraction.select_representative_chunk_indexes.__module__
        == "evidence.extraction"
    )
    assert extraction.normalize_fact_entries.__module__ == "evidence.extraction"
    assert extraction.parse_fact_response.__module__ == "evidence.extraction"
    assert extraction.dedupe_facts.__module__ == "evidence.extraction"

    assert evidence_module.split_text_by_tokens is extraction.split_text_by_tokens
    assert (
        evidence_module.select_representative_chunk_indexes
        is extraction.select_representative_chunk_indexes
    )
    assert evidence_module.normalize_fact_entries is extraction.normalize_fact_entries
    assert evidence_module.parse_fact_response is extraction.parse_fact_response
    assert evidence_module.dedupe_facts is extraction.dedupe_facts


def test_evidence_extraction_guard_helpers_live_in_guard_module() -> None:
    from core import utils
    from evidence import extraction_guards

    assert (
        extraction_guards.strip_source_registry_blocks.__module__
        == "evidence.extraction_guards"
    )
    assert (
        extraction_guards.sanitize_text_for_evidence_extraction.__module__
        == "evidence.extraction_guards"
    )
    assert (
        extraction_guards.compute_safe_evidence_chunk_tokens.__module__
        == "evidence.extraction_guards"
    )
    assert (
        extraction_guards.compute_safe_fact_limit.__module__
        == "evidence.extraction_guards"
    )
    assert (
        extraction_guards.compute_compact_fact_limit.__module__
        == "evidence.extraction_guards"
    )
    assert (
        extraction_guards.compute_fact_extraction_chunk_budget.__module__
        == "evidence.extraction_guards"
    )
    assert (
        extraction_guards.extract_partial_array_objects.__module__
        == "evidence.extraction_guards"
    )

    assert (
        utils.sanitize_text_for_evidence_extraction
        is extraction_guards.sanitize_text_for_evidence_extraction
    )
    assert (
        utils.compute_fact_extraction_chunk_budget
        is extraction_guards.compute_fact_extraction_chunk_budget
    )
    assert (
        utils.extract_partial_array_objects
        is extraction_guards.extract_partial_array_objects
    )


def test_evidence_source_registry_helpers_live_in_source_registry_module() -> None:
    from evidence import source_registry
    from modules import evidence_module

    assert source_registry.extract_markdown_label.__module__ == "evidence.source_registry"
    assert source_registry.build_source_registry.__module__ == "evidence.source_registry"
    assert source_registry.normalize_target_text.__module__ == "evidence.source_registry"
    assert source_registry.is_target_related.__module__ == "evidence.source_registry"
    assert (
        source_registry.extract_registry_from_notes.__module__
        == "evidence.source_registry"
    )
    assert source_registry.merge_source_registries.__module__ == "evidence.source_registry"

    assert evidence_module.extract_markdown_label is source_registry.extract_markdown_label
    assert evidence_module.build_source_registry is source_registry.build_source_registry
    assert evidence_module.normalize_target_text is source_registry.normalize_target_text
    assert evidence_module.is_target_related is source_registry.is_target_related
    assert (
        evidence_module.extract_registry_from_notes
        is source_registry.extract_registry_from_notes
    )
    assert evidence_module.merge_source_registries is source_registry.merge_source_registries


def test_evidence_reduce_payload_helpers_live_in_reduce_payloads_module() -> None:
    from evidence import reduce_payloads
    from modules import evidence_module

    assert reduce_payloads.normalize_fact_payload.__module__ == "evidence.reduce_payloads"
    assert reduce_payloads.chunk_list.__module__ == "evidence.reduce_payloads"
    assert reduce_payloads.dedupe_list.__module__ == "evidence.reduce_payloads"
    assert reduce_payloads.build_cluster_summaries.__module__ == "evidence.reduce_payloads"

    assert evidence_module.normalize_fact_payload is reduce_payloads.normalize_fact_payload
    assert evidence_module.chunk_list is reduce_payloads.chunk_list
    assert evidence_module.dedupe_list is reduce_payloads.dedupe_list
    assert evidence_module.build_cluster_summaries is reduce_payloads.build_cluster_summaries


def test_evidence_fast_synthesis_helpers_live_in_fast_synthesis_module() -> None:
    from evidence import fast_synthesis
    from modules import evidence_module

    assert (
        fast_synthesis.assign_fast_synthesis_section.__module__
        == "evidence.fast_synthesis"
    )
    assert fast_synthesis.run_fast_synthesis.__module__ == "evidence.fast_synthesis"

    assert (
        evidence_module.assign_fast_synthesis_section
        is fast_synthesis.assign_fast_synthesis_section
    )
    assert evidence_module.run_fast_synthesis is fast_synthesis.run_fast_synthesis


def test_evidence_reduce_orchestration_helpers_live_in_reduce_orchestration_module() -> None:
    from evidence import reduce_orchestration
    from modules import evidence_module

    assert (
        reduce_orchestration.merge_batch_summaries.__module__
        == "evidence.reduce_orchestration"
    )
    assert (
        reduce_orchestration.extract_coverage_sections.__module__
        == "evidence.reduce_orchestration"
    )
    assert (
        reduce_orchestration.build_coverage_matrix.__module__
        == "evidence.reduce_orchestration"
    )

    assert evidence_module.merge_batch_summaries is reduce_orchestration.merge_batch_summaries
    assert (
        evidence_module.extract_coverage_sections
        is reduce_orchestration.extract_coverage_sections
    )
    assert evidence_module.build_coverage_matrix is reduce_orchestration.build_coverage_matrix


def test_evidence_fact_extraction_helpers_live_in_fact_extraction_module() -> None:
    from evidence import fact_extraction
    from modules import evidence_module

    assert (
        fact_extraction.EvidenceExtractionNeedsSplitError.__module__
        == "evidence.fact_extraction"
    )
    assert fact_extraction.run_fact_extraction.__module__ == "evidence.fact_extraction"
    assert (
        fact_extraction.extract_chunk_with_backoff.__module__
        == "evidence.fact_extraction"
    )

    assert (
        evidence_module.EvidenceExtractionNeedsSplitError
        is fact_extraction.EvidenceExtractionNeedsSplitError
    )
    assert evidence_module.run_fact_extraction is fact_extraction.run_fact_extraction
    assert (
        evidence_module.extract_chunk_with_backoff
        is fact_extraction.extract_chunk_with_backoff
    )


def test_evidence_scoring_helpers_live_in_scoring_module() -> None:
    from evidence import scoring
    from modules import evidence_module

    assert scoring.build_scored_facts_payload.__module__ == "evidence.scoring"
    assert scoring.select_digest_facts.__module__ == "evidence.scoring"
    assert scoring.build_evidence_digest.__module__ == "evidence.scoring"
    assert scoring.build_quality_note.__module__ == "evidence.scoring"

    assert evidence_module.build_scored_facts_payload is scoring.build_scored_facts_payload
    assert evidence_module.select_digest_facts is scoring.select_digest_facts
    assert evidence_module.build_evidence_digest is scoring.build_evidence_digest
    assert evidence_module.build_quality_note is scoring.build_quality_note


def test_evidence_reduce_runner_helpers_live_in_reduce_runner_module() -> None:
    from evidence import reduce_runner
    from modules import evidence_module

    assert (
        reduce_runner.run_reduce_or_fast_synthesis.__module__
        == "evidence.reduce_runner"
    )
    assert (
        reduce_runner.ensure_minimum_coverage_sections.__module__
        == "evidence.reduce_runner"
    )
    assert (
        evidence_module.run_reduce_or_fast_synthesis
        is reduce_runner.run_reduce_or_fast_synthesis
    )
    assert (
        evidence_module.ensure_minimum_coverage_sections
        is reduce_runner.ensure_minimum_coverage_sections
    )


def test_evidence_state_update_helpers_live_in_state_updates_module() -> None:
    from evidence import state_updates
    from modules import evidence_module

    assert (
        state_updates.build_evidence_execution_summary.__module__
        == "evidence.state_updates"
    )
    assert (
        evidence_module.build_evidence_execution_summary
        is state_updates.build_evidence_execution_summary
    )


def test_evidence_model_setup_helpers_live_in_model_setup_module() -> None:
    from evidence import model_setup
    from modules import evidence_module

    assert (
        model_setup.build_evidence_model_bundle.__module__
        == "evidence.model_setup"
    )
    assert (
        evidence_module.build_evidence_model_bundle
        is model_setup.build_evidence_model_bundle
    )


def test_evidence_chunk_planning_helpers_live_in_chunk_planning_module() -> None:
    from evidence import chunk_planning
    from modules import evidence_module

    assert (
        chunk_planning.plan_fact_extraction_chunks.__module__
        == "evidence.chunk_planning"
    )
    assert (
        evidence_module.plan_fact_extraction_chunks
        is chunk_planning.plan_fact_extraction_chunks
    )
