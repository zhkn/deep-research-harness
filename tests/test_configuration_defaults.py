"""Tests for new Phase 1 configuration defaults."""

import pytest

from core.configuration import Configuration


def test_configuration_includes_delivery_decision_defaults() -> None:
    config = Configuration()

    assert config.enable_delivery_decision is True
    assert config.delivery_standard_min_fact_sources == 2
    assert config.delivery_standard_min_reference_count == 3
    assert config.delivery_standard_min_section_coverage_ratio == 0.35
    assert config.bounded_report_when_search_failures == 2
    assert config.report_verifier_enabled is True
    assert config.report_verifier_allow_rewrite is True
    assert config.structured_findings_mode == "auto"
    assert config.structured_findings_skip_threshold == 6
    assert config.final_report_single_repair is True
    assert config.final_report_section_max_attempts == 3
    assert config.final_report_section_min_chars == 900
    assert config.final_report_allow_global_length_rewrite is False


def test_configuration_from_runnable_config_reads_new_fields() -> None:
    config = Configuration.from_runnable_config(
        {
            "configurable": {
                "enable_delivery_decision": False,
                "structured_findings_mode": "heuristic_only",
                "delivery_standard_min_fact_sources": 4,
                "structured_findings_skip_threshold": 5,
                "final_report_section_max_attempts": 2,
                "final_report_section_min_chars": 700,
                "final_report_allow_global_length_rewrite": True,
            }
        }
    )

    assert config.enable_delivery_decision is False
    assert config.structured_findings_mode == "heuristic_only"
    assert config.delivery_standard_min_fact_sources == 4
    assert config.structured_findings_skip_threshold == 5
    assert config.final_report_section_max_attempts == 2
    assert config.final_report_section_min_chars == 700
    assert config.final_report_allow_global_length_rewrite is True


def test_configuration_runnable_config_overrides_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAX_REACT_TOOL_CALLS", "5")

    config = Configuration.from_runnable_config(
        {"configurable": {"max_react_tool_calls": 1}}
    )

    assert config.max_react_tool_calls == 1


def test_configuration_rejects_invalid_structured_findings_mode() -> None:
    with pytest.raises(ValueError):
        Configuration(structured_findings_mode="invalid")
