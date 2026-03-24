"""Tests for Phase 1 state and schema contracts."""

from core.state import ConductResearch, DeliveryDecisionResult, ReportVerificationResult


def test_conduct_research_accepts_new_contract_fields() -> None:
    payload = ConductResearch(
        research_topic="固态电池商业化时间表",
        sub_question="量产时点与验证节点",
        researcher_id="Q1",
        must_include_terms=["量产", "认证"],
        brief_anchor_excerpt="研究 2026-2030 年量产时间与风险",
    )

    assert payload.sub_question == "量产时点与验证节点"
    assert payload.must_include_terms == ["量产", "认证"]
    assert payload.brief_anchor_excerpt.startswith("研究 2026-2030")


def test_conduct_research_remains_backward_compatible() -> None:
    payload = ConductResearch(
        research_topic="主动健康管理产品架构",
        researcher_id="1",
    )

    assert payload.sub_question == ""
    assert payload.must_include_terms == []
    assert payload.brief_anchor_excerpt == ""


def test_delivery_decision_and_report_verification_models_dump_cleanly() -> None:
    decision = DeliveryDecisionResult(
        delivery_mode="bounded_report",
        delivery_decision_reason="fact_sources=0 coverage_ratio=0.00",
        delivery_decision_notes=["fact sources below threshold"],
        report_contract={"mode": "bounded_report", "sections": []},
    )
    verification = ReportVerificationResult(
        passes=False,
        mode="bounded_report",
        rewrite_applied=False,
        reasons=["missing_references_section"],
        metrics={"body_reference_count": 0},
    )

    assert decision.model_dump()["delivery_mode"] == "bounded_report"
    assert decision.model_dump()["delivery_decision_notes"] == [
        "fact sources below threshold"
    ]
    assert verification.model_dump()["reasons"] == ["missing_references_section"]
