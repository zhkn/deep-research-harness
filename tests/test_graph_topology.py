"""Tests for top-level graph topology after harness quality-node insertion."""

from core.graph import compile_graph


def test_core_graph_is_the_only_compiled_top_level_graph() -> None:
    assert compile_graph.__module__ == "core.graph"


def test_compile_graph_contains_delivery_decision_node() -> None:
    graph = compile_graph().get_graph()

    assert "build_research_plan" in graph.nodes
    assert "source_quality_scoring" in graph.nodes
    assert "conflict_resolution" in graph.nodes
    assert "delivery_decision" in graph.nodes
    assert "claim_grounding_check" in graph.nodes


def test_compile_graph_routes_structured_findings_through_delivery_decision() -> None:
    graph = compile_graph().get_graph()
    edges = {(edge.source, edge.target) for edge in graph.edges}

    assert ("build_research_plan", "research_supervisor") in edges
    assert ("research_supervisor", "evidence_synthesis") in edges
    assert ("evidence_synthesis", "source_quality_scoring") in edges
    assert ("source_quality_scoring", "conflict_resolution") in edges
    assert ("conflict_resolution", "structured_findings_generation") in edges
    assert ("structured_findings_generation", "delivery_decision") in edges
    assert ("delivery_decision", "final_report_generation") in edges
    assert ("final_report_generation", "claim_grounding_check") in edges
    assert ("structured_findings_generation", "final_report_generation") not in edges
