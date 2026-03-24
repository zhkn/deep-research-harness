"""Tests for compact and heuristic structured findings utilities."""

from structured_findings_utils import (
    build_compact_structured_findings_packet,
    build_heuristic_structured_findings,
    merge_structured_findings_payload,
    should_short_circuit_structured_findings,
)


def _sample_facts() -> list[dict]:
    return [
        {
            "fact_id": "F001",
            "claim": "氧化物路线在2028年可实现320-340 Wh/kg系统级能量密度。",
            "entity": "氧化物路线",
            "time": "2028",
            "source": "https://example.com/oxide",
        },
        {
            "fact_id": "F002",
            "claim": "硫化物路线首条1 GWh产线预计在2029年末投产。",
            "entity": "硫化物路线",
            "time": "2029",
            "source": "https://example.com/sulfide",
        },
        {
            "fact_id": "F003",
            "claim": "锗、镓、铟等小金属CR5超过80%，存在资源集中风险。",
            "entity": "上游原材料",
            "time": "2026-2030",
            "source": "https://example.com/materials",
        },
    ]


def _sample_clusters() -> list[dict]:
    return [
        {
            "cluster_id": "H001",
            "topic": "技术成熟度与验证进展",
            "fact_ids": ["F001"],
            "sources": ["https://example.com/oxide"],
            "conflict": False,
        },
        {
            "cluster_id": "H002",
            "topic": "量产时间与产能爬坡",
            "fact_ids": ["F002"],
            "sources": ["https://example.com/sulfide"],
            "conflict": False,
        },
        {
            "cluster_id": "H003",
            "topic": "供应链与地缘风险",
            "fact_ids": ["F003"],
            "sources": ["https://example.com/materials"],
            "conflict": True,
        },
    ]


def _sample_coverage() -> dict[str, list[str]]:
    return {
        "现状与关键事实": ["H001"],
        "驱动因素与机制": ["H002"],
        "风险与不确定性": ["H003"],
    }


def test_build_compact_structured_findings_packet_is_small_but_complete() -> None:
    packet = build_compact_structured_findings_packet(
        _sample_facts(),
        _sample_clusters(),
        _sample_coverage(),
        ["供应链风险存在不确定性"],
    )

    assert len(packet["facts"]) == 3
    assert len(packet["clusters"]) == 3
    assert packet["coverage"][0]["section"] == "现状与关键事实"
    assert packet["conflict_notes"] == ["供应链风险存在不确定性"]


def test_build_heuristic_structured_findings_never_returns_empty_lists_for_all_fields() -> None:
    payload = build_heuristic_structured_findings(
        "调研固态电池什么时候能成、谁最强、有哪些坑",
        _sample_facts(),
        _sample_clusters(),
        _sample_coverage(),
        ["供应链风险存在不确定性"],
    )

    assert payload["facts"]
    assert payload["insights"]
    assert payload["uncertainties"]
    assert payload["recommendations"]
    assert payload["argument_tree"]
    assert payload["reportable_scope"]
    assert payload["non_reportable_scope"]
    assert payload["open_questions"]


def test_merge_structured_findings_payload_uses_fallback_for_missing_lists() -> None:
    fallback_payload = build_heuristic_structured_findings(
        "调研固态电池",
        _sample_facts(),
        _sample_clusters(),
        _sample_coverage(),
        [],
    )
    merged = merge_structured_findings_payload(
        fallback_payload,
        {
            "facts": [{"id": "F1", "statement": "模型修正后的事实", "sources": ["s1"]}],
            "insights": [],
        },
    )

    assert merged["facts"][0]["statement"] == "模型修正后的事实"
    assert merged["insights"] == fallback_payload["insights"]
    assert merged["recommendations"] == fallback_payload["recommendations"]
    assert merged["reportable_scope"] == fallback_payload["reportable_scope"]


def test_should_short_circuit_structured_findings_in_auto_mode_when_evidence_is_thin() -> None:
    assert (
        should_short_circuit_structured_findings(
            evidence_fact_count=3,
            coverage_section_count=1,
            compact_packet_tokens=180,
            skip_threshold=6,
            mode="auto",
        )
        is True
    )


def test_should_not_short_circuit_structured_findings_in_full_mode() -> None:
    assert (
        should_short_circuit_structured_findings(
            evidence_fact_count=2,
            coverage_section_count=1,
            compact_packet_tokens=120,
            skip_threshold=6,
            mode="full",
        )
        is False
    )
