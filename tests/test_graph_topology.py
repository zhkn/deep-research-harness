"""Tests for top-level graph topology after delivery_decision insertion."""

from core.graph import compile_graph


def test_compile_graph_contains_delivery_decision_node() -> None:
    graph = compile_graph().get_graph()

    assert "delivery_decision" in graph.nodes


def test_compile_graph_routes_structured_findings_through_delivery_decision() -> None:
    graph = compile_graph().get_graph()
    edges = {(edge.source, edge.target) for edge in graph.edges}

    assert ("structured_findings_generation", "delivery_decision") in edges
    assert ("delivery_decision", "final_report_generation") in edges
    assert ("structured_findings_generation", "final_report_generation") not in edges
