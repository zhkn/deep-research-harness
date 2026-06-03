"""Tests for the delivery_decision node."""

import asyncio

from pipeline.delivery import delivery_decision


def test_delivery_decision_selects_standard_report_when_evidence_is_sufficient() -> None:
    result = asyncio.run(
        delivery_decision(
            {
                "research_brief": "调研固态电池商业化时间表与风险。",
                "evidence_facts": [
                    {"source": "https://example.com/a"},
                    {"source": "https://example.com/b"},
                    {"source": "https://example.com/c"},
                ],
                "evidence_clusters": [
                    {"topic": "商业化时间判断"},
                    {"topic": "风险与不确定性"},
                ],
                "coverage_matrix": {
                    "商业化时间判断": ["H1"],
                    "风险与不确定性": ["H2"],
                },
                "structured_findings_payload": {"facts": [{"statement": "x"}]},
            },
            {"configurable": {}},
        )
    )

    assert result.goto == "final_report_generation"
    assert result.update["delivery_mode"] == "standard_report"
    assert result.update["report_contract"]["mode"] == "standard_report"
    assert "standard_report thresholds satisfied" in result.update["delivery_decision_notes"]


def test_delivery_decision_selects_bounded_report_when_evidence_is_thin() -> None:
    result = asyncio.run(
        delivery_decision(
            {
                "research_brief": "调研一个公开信息很少的新赛道。",
                "evidence_facts": [],
                "evidence_clusters": [],
                "coverage_matrix": {},
                "structured_findings_payload": {},
                "search_failure_hits": 3,
            },
            {"configurable": {}},
        )
    )

    assert result.goto == "final_report_generation"
    assert result.update["delivery_mode"] == "bounded_report"
    assert result.update["search_failure_hits"] == 3
    assert "fact sources below standard threshold" in result.update["delivery_decision_notes"]


def test_delivery_decision_counts_registry_and_raw_note_urls_as_sources() -> None:
    result = asyncio.run(
        delivery_decision(
            {
                "research_brief": "调研固态电池商业化时间表与风险。",
                "evidence_facts": [],
                "evidence_clusters": [
                    {"topic": "商业化时间判断"},
                ],
                "coverage_matrix": {
                    "商业化时间判断": ["H1"],
                },
                "structured_findings_payload": {"facts": [{"statement": "x"}]},
                "source_registry": [
                    {"label": "Toyota", "url": "https://global.toyota/en/newsroom"},
                    {"label": "Nature", "url": "https://www.nature.com/articles/example"},
                ],
                "raw_notes": [
                    "Search results:\nURL: https://example.com/a\nSUMMARY:\nAlpha",
                ],
            },
            {"configurable": {}},
        )
    )

    assert result.goto == "final_report_generation"
    assert result.update["execution_summary"]["fact_source_count"] >= 2
    assert result.update["execution_summary"]["citation_candidate_count"] >= 2
