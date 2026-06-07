"""Tests for delivery-mode aware report contracts."""

from report_generation_utils import build_fallback_report_contract
from report.contract import (
    compute_parallel_acceptance_ratio,
    should_accept_monolithic_repair,
    should_run_monolithic_report_repair,
)


def test_fallback_contract_can_be_tagged_as_standard_report() -> None:
    contract = build_fallback_report_contract(
        "调研固态电池商业化时间表、领先企业和风险。",
        ["商业化时间判断", "风险与不确定性"],
        15000,
    )
    contract["mode"] = "standard_report"

    assert contract["mode"] == "standard_report"
    assert contract["sections"][0]["write_mode"] == "summary"


def test_fallback_contract_can_be_tagged_as_bounded_report() -> None:
    contract = build_fallback_report_contract(
        "调研一个证据稀缺的新主题。",
        ["证据边界", "补证路径"],
        6000,
    )
    contract["mode"] = "bounded_report"

    assert contract["mode"] == "bounded_report"
    assert len(contract["sections"]) >= 5


def test_compute_parallel_acceptance_ratio_keeps_bounded_threshold() -> None:
    assert compute_parallel_acceptance_ratio(0.1) == 0.25
    assert compute_parallel_acceptance_ratio(0.8) == 0.35
    assert compute_parallel_acceptance_ratio(0.6) == 0.27


def test_should_run_monolithic_report_repair_combines_contract_and_grounding() -> None:
    assert (
        should_run_monolithic_report_repair(
            report_contract={"compact_answer": False},
            used_parallel_report=True,
            hard_evidence_gap=False,
            coverage_total=8,
            coverage_ratio=0.1,
            coverage_threshold=0.6,
            body_reference_count=1,
            minimum_body_references=4,
            reference_line_count=5,
            fact_source_count=5,
        )
        is True
    )
    assert (
        should_run_monolithic_report_repair(
            report_contract={"compact_answer": True},
            used_parallel_report=True,
            hard_evidence_gap=False,
            coverage_total=8,
            coverage_ratio=0.1,
            coverage_threshold=0.6,
            body_reference_count=1,
            minimum_body_references=4,
            reference_line_count=5,
            fact_source_count=5,
        )
        is False
    )


def test_should_accept_monolithic_repair_requires_stronger_grounding() -> None:
    assert (
        should_accept_monolithic_repair(
            current_body_reference_count=2,
            current_coverage_ratio=0.3,
            candidate_body_reference_count=3,
            candidate_coverage_ratio=0.3,
        )
        is True
    )
    assert (
        should_accept_monolithic_repair(
            current_body_reference_count=2,
            current_coverage_ratio=0.3,
            candidate_body_reference_count=2,
            candidate_coverage_ratio=0.4,
        )
        is True
    )
    assert (
        should_accept_monolithic_repair(
            current_body_reference_count=2,
            current_coverage_ratio=0.3,
            candidate_body_reference_count=2,
            candidate_coverage_ratio=0.3,
        )
        is False
    )
