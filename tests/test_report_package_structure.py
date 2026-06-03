"""Tests for report package boundaries."""

from __future__ import annotations

import inspect


def test_report_generation_utils_is_compatibility_shim() -> None:
    import report.generation_utils as canonical
    import report_generation_utils

    source = inspect.getsource(report_generation_utils)

    assert "from report.generation_utils import *" in source
    assert report_generation_utils.build_report_plan is canonical.build_report_plan


def test_report_category_modules_expose_report_helpers() -> None:
    from report import citations, contract, rendering, sections, verification

    assert contract.build_fallback_report_contract
    assert citations.build_reference_subset
    assert sections.build_grounded_fallback_section_body
    assert verification.build_report_verification_result
    assert rendering.render_report_markdown


def test_report_citation_helpers_are_defined_in_citation_module() -> None:
    from report import citations

    assert citations.extract_doi_identifier.__module__ == "report.citations"
    assert citations.build_reference_subset.__module__ == "report.citations"
    assert citations.strip_unsupported_numeric_references.__module__ == "report.citations"


def test_report_verification_helpers_are_defined_in_verification_module() -> None:
    from report import verification

    assert verification.verify_report_references.__module__ == "report.verification"
    assert verification.build_report_verification_result.__module__ == "report.verification"
    assert verification.report_text_looks_like_failure.__module__ == "report.verification"


def test_report_contract_helpers_are_defined_in_contract_module() -> None:
    from report import contract

    assert contract.build_fallback_report_contract.__module__ == "report.contract"
    assert contract.parse_report_contract_payload.__module__ == "report.contract"
    assert contract.build_report_plan.__module__ == "report.contract"


def test_report_rendering_helpers_are_defined_in_rendering_module() -> None:
    from report import rendering

    assert rendering.split_report_references.__module__ == "report.rendering"
    assert rendering.extract_report_sections.__module__ == "report.rendering"
    assert rendering.render_report_markdown.__module__ == "report.rendering"


def test_report_section_helpers_are_defined_in_sections_module() -> None:
    from report import sections

    assert sections.build_cluster_packets_from_clusters.__module__ == "report.sections"
    assert sections.build_grounded_fallback_section_body.__module__ == "report.sections"
    assert sections.identify_underfilled_report_sections.__module__ == "report.sections"
