"""Tests for report verification helpers."""

from report_generation_utils import (
    build_report_verification_result,
    build_section_attempt_summary,
    verify_report_mode_compliance,
    verify_report_references,
)


def test_verify_report_references_counts_body_and_sources() -> None:
    report = """
# 测试报告

## 1. 执行摘要

正文[1]。

## 参考资料
[1] Example - https://example.com
""".strip()

    result = verify_report_references(report)

    assert result["has_references_section"] is True
    assert result["reference_count"] == 1
    assert result["body_reference_count"] == 1


def test_verify_report_mode_compliance_flags_numeric_heavy_bounded_report() -> None:
    report = """
# 受限报告

## 1. 执行摘要

2028 年量产概率 70%，2030 年成本 60 $/kWh，产能 15 GWh，毛利率 25%，IRR 18%。
""".strip()

    result = verify_report_mode_compliance(report, "bounded_report")

    assert "bounded_report_contains_strong_numeric_claims" in result["reasons"]


def test_build_report_verification_result_detects_missing_contract_sections() -> None:
    report = """
# 固态电池研究报告

## 1. 执行摘要

正文[1]。

## 参考资料
[1] Example - https://example.com
""".strip()
    contract = {
        "title": "固态电池研究报告",
        "sections": [
            {"title": "1. 执行摘要"},
            {"title": "2. 风险与不确定性"},
        ],
    }

    result = build_report_verification_result(
        report,
        contract,
        "standard_report",
    )

    assert result["passes"] is False
    assert "report_missing_contract_sections" in result["reasons"]


def test_build_section_attempt_summary_and_verification_metrics() -> None:
    summary = build_section_attempt_summary(
        [
            {"section": "2. 现状", "attempt": 1, "level": "normal", "status": "quality_fail"},
            {"section": "2. 现状", "attempt": 2, "level": "compact", "status": "pass"},
            {"section": "3. 风险", "attempt": 1, "level": "normal", "status": "error"},
            {"section": "3. 风险", "attempt": 2, "level": "simplified", "status": "fallback"},
        ]
    )

    assert summary["section_count"] == 2
    assert summary["sections_with_retry"] == 2
    assert summary["quality_fail_count"] == 1
    assert summary["fallback_count"] == 1
    assert summary["convergence_ratio"] == 0.5

    report = """
# 示例报告

## 1. 执行摘要

正文[1]。

## 2. 风险与不确定性

正文[1]。

## 参考资料
[1] Example - https://example.com
""".strip()
    contract = {
        "title": "示例报告",
        "sections": [{"title": "1. 执行摘要"}, {"title": "2. 风险与不确定性"}],
    }

    result = build_report_verification_result(
        report,
        contract,
        "standard_report",
        minimum_body_chars=10,
        section_attempt_summary=summary,
    )

    assert result["metrics"]["section_attempt_summary"]["section_count"] == 2
    assert result["metrics"]["section_attempt_summary"]["fallback_count"] == 1
