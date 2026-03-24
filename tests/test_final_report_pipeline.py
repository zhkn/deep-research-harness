"""Tests for the internal plan/verify stages of final report generation."""

from report_generation_utils import (
    build_report_plan,
    build_report_verification_result,
    identify_underfilled_report_sections,
)


def test_build_report_plan_preserves_contract_and_evidence_keys() -> None:
    contract = {
        "title": "固态电池研究报告",
        "sections": [
            {
                "title": "1. 执行摘要",
                "purpose": "收束关键结论",
                "write_mode": "summary",
                "target_chars": 1800,
                "evidence_keys": ["执行摘要", "风险与不确定性"],
            },
            {
                "title": "2. 风险与不确定性",
                "purpose": "说明争议与缺口",
                "write_mode": "parallel",
                "target_chars": 2600,
                "evidence_keys": ["风险与不确定性"],
            },
        ],
    }

    plan = build_report_plan(
        contract,
        "bounded_report",
        {
            "执行摘要": ["- 公开证据仍偏薄[1]"],
            "风险与不确定性": ["- 成本与量产时间存在冲突披露[2]"],
        },
        coverage_ratio=0.22,
        fact_source_count=2,
        reference_count=2,
        hard_evidence_gap=True,
    )

    assert plan["mode"] == "bounded_report"
    assert plan["outline"] == ["1. 执行摘要", "2. 风险与不确定性"]
    assert plan["sections"][0]["available_evidence_keys"] == [
        "执行摘要",
        "风险与不确定性",
    ]
    assert plan["metrics"]["hard_evidence_gap"] is True


def test_build_report_verification_result_accepts_grounded_standard_report() -> None:
    long_body = "\n\n".join(
        [
            "这一部分基于公开来源对技术路径、量产节奏、风险暴露和验证边界做系统论证，并把关键判断挂到可核验引用上[1][2]。"
            for _ in range(40)
        ]
    )
    report = """
# 固态电池研究报告

## 1. 执行摘要

{long_body}

## 2. 风险与不确定性

{long_body}

## 参考资料
[1] Example A - https://example.com/a
[2] Example B - https://example.com/b
""".strip().format(long_body=long_body)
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

    assert result["passes"] is True
    assert result["metrics"]["body_reference_count"] == 2


def test_build_report_verification_result_flags_short_standard_report_against_target() -> None:
    report = """
# 固态电池研究报告

## 1. 执行摘要

这是一段有引用的短正文[1]。

## 2. 风险与不确定性

这是一段有引用的短正文[1]。

## 参考资料
[1] Example A - https://example.com/a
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
        minimum_body_chars=2000,
    )

    assert result["passes"] is False
    assert "report_body_below_min_chars" in result["reasons"]
    assert result["metrics"]["main_body_chars"] < 2000


def test_identify_underfilled_report_sections_returns_only_materially_short_sections() -> None:
    short_summary = "这是一段较短的执行摘要[1]。" * 15
    long_body = "这一节围绕机制、时间窗口、风险约束与比较逻辑展开系统论证[1][2]。" * 80
    report = f"""
# 固态电池研究报告

## 1. 执行摘要 <a id="section-2"></a>

{short_summary}

## 2. 风险与不确定性 <a id="section-3"></a>

{long_body}

## 参考资料
[1] Example A - https://example.com/a
[2] Example B - https://example.com/b
""".strip()
    contract = {
        "title": "固态电池研究报告",
        "sections": [
            {"title": "1. 执行摘要", "target_chars": 1800},
            {"title": "2. 风险与不确定性", "target_chars": 2200},
        ],
    }

    underfilled = identify_underfilled_report_sections(
        report,
        contract,
        minimum_fill_ratio=0.7,
        minimum_shortfall_chars=300,
    )

    assert len(underfilled) == 1
    assert underfilled[0]["title"] == "1. 执行摘要"
    assert underfilled[0]["anchor"] == "section-2"
    assert underfilled[0]["shortfall_chars"] >= 300
