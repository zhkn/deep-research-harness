"""Tests for researcher module boundaries."""

from __future__ import annotations

import inspect


def test_researcher_trace_helpers_live_in_trace_module() -> None:
    from modules import researcher_module, researcher_trace

    source = inspect.getsource(researcher_module)

    assert "def _emit_trace" not in source
    assert researcher_module.emit_researcher_trace is researcher_trace.emit_researcher_trace
    assert researcher_module.emit_tool_call_trace is researcher_trace.emit_tool_call_trace
    assert (
        researcher_module.classify_tool_trace_status
        is researcher_trace.classify_tool_trace_status
    )


def test_researcher_tool_helpers_live_in_tools_module() -> None:
    from modules import researcher_tools

    assert researcher_tools.filter_tools_for_role.__module__ == "modules.researcher_tools"
    assert researcher_tools.build_available_tools_block.__module__ == "modules.researcher_tools"
    assert researcher_tools.execute_tool_safely.__module__ == "modules.researcher_tools"
    assert researcher_tools._tool_display_name.__module__ == "modules.researcher_tools"


def test_researcher_review_helpers_live_in_review_module() -> None:
    from modules import researcher_module, researcher_review

    assert researcher_review.ResearchReviewDecision.__module__ == "modules.researcher_review"
    assert researcher_review.sanitize_review_content.__module__ == "modules.researcher_review"
    assert researcher_review.build_review_prompt.__module__ == "modules.researcher_review"
    assert researcher_review.build_review_messages.__module__ == "modules.researcher_review"
    assert researcher_review.build_review_model_config.__module__ == "modules.researcher_review"
    assert researcher_review.build_structured_review_model.__module__ == "modules.researcher_review"
    assert researcher_review.build_review_failure_context.__module__ == "modules.researcher_review"
    assert (
        researcher_review.parse_review_decision_from_fallback_response.__module__
        == "modules.researcher_review"
    )
    assert (
        researcher_review.extract_independent_sources_from_messages.__module__
        == "modules.researcher_review"
    )
    assert researcher_review.handle_review_failure.__module__ == "modules.researcher_review"
    assert researcher_review.estimate_research_value_score.__module__ == "modules.researcher_review"
    assert researcher_review.build_professional_quality_block.__module__ == "modules.researcher_review"
    assert researcher_module.handle_review_failure is researcher_review.handle_review_failure
    assert researcher_module.build_review_messages is researcher_review.build_review_messages
    assert (
        researcher_module.parse_review_decision_from_fallback_response
        is researcher_review.parse_review_decision_from_fallback_response
    )


def test_researcher_compression_lives_in_compression_module() -> None:
    from modules import researcher_compression, researcher_module

    assert researcher_compression.compress_research.__module__ == "modules.researcher_compression"
    assert researcher_module.compress_research is researcher_compression.compress_research
    assert (
        researcher_module.compute_local_evidence_chunk_limit
        is researcher_compression.compute_local_evidence_chunk_limit
    )
    assert (
        researcher_module.select_representative_chunk_indexes
        is researcher_compression.select_representative_chunk_indexes
    )


def test_researcher_planning_helpers_live_in_planning_module() -> None:
    from modules import researcher_module, researcher_planning

    assert (
        researcher_planning.derive_topic_subquestions.__module__
        == "modules.researcher_planning"
    )
    assert (
        researcher_planning.build_subquestion_plan.__module__
        == "modules.researcher_planning"
    )
    assert (
        researcher_planning.build_query_variants_hint.__module__
        == "modules.researcher_planning"
    )
    assert (
        researcher_module.derive_topic_subquestions
        is researcher_planning.derive_topic_subquestions
    )
    assert (
        researcher_module.build_subquestion_plan
        is researcher_planning.build_subquestion_plan
    )
    assert (
        researcher_module.build_query_variants_hint
        is researcher_planning.build_query_variants_hint
    )


def test_researcher_prompting_helpers_live_in_prompting_module() -> None:
    from modules import researcher_module, researcher_prompting

    assert (
        researcher_prompting.build_research_model_config.__module__
        == "modules.researcher_prompting"
    )
    assert (
        researcher_prompting.build_researcher_prompt.__module__
        == "modules.researcher_prompting"
    )
    assert (
        researcher_prompting.build_role_completion_guidance.__module__
        == "modules.researcher_prompting"
    )
    assert (
        researcher_prompting.build_researcher_initial_messages.__module__
        == "modules.researcher_prompting"
    )
    assert (
        researcher_prompting.build_research_model.__module__
        == "modules.researcher_prompting"
    )
    assert (
        researcher_module.build_research_model_config
        is researcher_prompting.build_research_model_config
    )
    assert (
        researcher_module.build_researcher_prompt
        is researcher_prompting.build_researcher_prompt
    )
    assert (
        researcher_module.build_role_completion_guidance
        is researcher_prompting.build_role_completion_guidance
    )
    assert (
        researcher_module.build_researcher_initial_messages
        is researcher_prompting.build_researcher_initial_messages
    )
    assert (
        researcher_module.build_research_model
        is researcher_prompting.build_research_model
    )


def test_researcher_response_helpers_live_in_response_module() -> None:
    from modules import researcher_module, researcher_response

    assert (
        researcher_response.allowed_tool_names.__module__
        == "modules.researcher_response"
    )
    assert (
        researcher_response.ensure_researcher_tool_calls.__module__
        == "modules.researcher_response"
    )
    assert (
        researcher_module.allowed_tool_names
        is researcher_response.allowed_tool_names
    )
    assert (
        researcher_module.ensure_researcher_tool_calls
        is researcher_response.ensure_researcher_tool_calls
    )


def test_researcher_routing_helpers_live_in_routing_module() -> None:
    from modules import researcher_module, researcher_routing

    assert (
        researcher_routing.route_missing_tool_calls.__module__
        == "modules.researcher_routing"
    )
    assert (
        researcher_routing.route_completed_research_handoff.__module__
        == "modules.researcher_routing"
    )
    assert (
        researcher_routing.route_continue_research_loop.__module__
        == "modules.researcher_routing"
    )
    assert (
        researcher_routing.route_low_signal_search_handoff.__module__
        == "modules.researcher_routing"
    )
    assert (
        researcher_routing.route_model_timeout_handoff.__module__
        == "modules.researcher_routing"
    )
    assert (
        researcher_routing.route_repair_budget_exhausted.__module__
        == "modules.researcher_routing"
    )
    assert (
        researcher_routing.route_review_disabled.__module__
        == "modules.researcher_routing"
    )
    assert (
        researcher_routing.route_review_attempts_exhausted.__module__
        == "modules.researcher_routing"
    )
    assert (
        researcher_routing.route_review_failed.__module__
        == "modules.researcher_routing"
    )
    assert (
        researcher_routing.route_review_fallback_failed.__module__
        == "modules.researcher_routing"
    )
    assert (
        researcher_routing.route_review_fallback_passed.__module__
        == "modules.researcher_routing"
    )
    assert (
        researcher_routing.route_review_error_compression.__module__
        == "modules.researcher_routing"
    )
    assert (
        researcher_routing.route_review_passed.__module__
        == "modules.researcher_routing"
    )
    assert (
        researcher_routing.route_review_soft_failed.__module__
        == "modules.researcher_routing"
    )
    assert (
        researcher_module.route_missing_tool_calls
        is researcher_routing.route_missing_tool_calls
    )
    assert (
        researcher_module.route_completed_research_handoff
        is researcher_routing.route_completed_research_handoff
    )
    assert (
        researcher_module.route_continue_research_loop
        is researcher_routing.route_continue_research_loop
    )
    assert (
        researcher_module.route_low_signal_search_handoff
        is researcher_routing.route_low_signal_search_handoff
    )
    assert (
        researcher_module.route_model_timeout_handoff
        is researcher_routing.route_model_timeout_handoff
    )
    assert (
        researcher_module.route_repair_budget_exhausted
        is researcher_routing.route_repair_budget_exhausted
    )
    assert (
        researcher_module.route_review_disabled
        is researcher_routing.route_review_disabled
    )
    assert (
        researcher_module.route_review_attempts_exhausted
        is researcher_routing.route_review_attempts_exhausted
    )
    assert (
        researcher_module.route_review_failed
        is researcher_routing.route_review_failed
    )
    assert (
        researcher_module.route_review_fallback_failed
        is researcher_routing.route_review_fallback_failed
    )
    assert (
        researcher_module.route_review_fallback_passed
        is researcher_routing.route_review_fallback_passed
    )
    assert (
        researcher_module.route_review_error_compression
        is researcher_routing.route_review_error_compression
    )
    assert (
        researcher_module.route_review_passed
        is researcher_routing.route_review_passed
    )
    assert (
        researcher_module.route_review_soft_failed
        is researcher_routing.route_review_soft_failed
    )


def test_researcher_loop_helpers_live_in_loop_module() -> None:
    from modules import researcher_loop, researcher_module

    assert (
        researcher_loop.truncate_tool_observation.__module__
        == "modules.researcher_loop"
    )
    assert (
        researcher_loop.extend_researcher_raw_notes.__module__
        == "modules.researcher_loop"
    )
    assert (
        researcher_loop.should_retry_missing_tool_calls.__module__
        == "modules.researcher_loop"
    )
    assert (
        researcher_loop.compute_context_input_budget.__module__
        == "modules.researcher_loop"
    )
    assert (
        researcher_loop.emit_search_observation_assessment.__module__
        == "modules.researcher_loop"
    )
    assert (
        researcher_module.truncate_tool_observation
        is researcher_loop.truncate_tool_observation
    )
    assert (
        researcher_module.extend_researcher_raw_notes
        is researcher_loop.extend_researcher_raw_notes
    )
    assert (
        researcher_module.should_retry_missing_tool_calls
        is researcher_loop.should_retry_missing_tool_calls
    )
    assert (
        researcher_module.compute_context_input_budget
        is researcher_loop.compute_context_input_budget
    )
    assert (
        researcher_module.emit_search_observation_assessment
        is researcher_loop.emit_search_observation_assessment
    )
