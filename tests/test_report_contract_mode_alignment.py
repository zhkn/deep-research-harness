"""Tests for delivery-mode aware report contracts."""

from report_generation_utils import build_fallback_report_contract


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
