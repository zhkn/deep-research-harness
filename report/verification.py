"""Report verification helpers."""

import re
from typing import Any, Optional

from report.citations import count_valid_reference_numbers


def report_text_looks_like_failure(report_text: str) -> bool:
    """Detect placeholder report text that actually means report generation failed."""

    text = str(report_text or "").strip().lower()
    if not text:
        return True
    markers = (
        "error generating final report",
        "最终报告生成超时",
        "report generation failed",
        "maximum retries exceeded",
    )
    return any(marker in text for marker in markers)


def _strip_section_title_numbering(value: str) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    text = re.sub(r"^#{1,6}\s+", "", text)
    text = re.sub(r'(?i)<a\s+id="section-[^"]+"\s*></a>', "", text).strip()
    text = re.sub(r"^\s*\d+[\.\-、:：\)\]\s]+", "", text).strip()
    return text


def _split_report_references(report_text: str) -> tuple[str, str]:
    text = str(report_text or "")
    match = re.search(
        r"(?m)^##\s+(参考资料|参考文献|References|Sources)\s*$",
        text,
    )
    if not match:
        return text.strip(), ""
    return text[: match.start()].rstrip(), text[match.start() :].lstrip()


def verify_report_contract_alignment(
    report_text: str,
    report_contract: dict[str, Any],
) -> dict[str, Any]:
    """Verify that a report roughly follows its contract title and section layout."""

    title_match = re.search(r"(?m)^#\s+(.+?)\s*$", str(report_text or ""))
    actual_title = str(title_match.group(1) or "").strip() if title_match else ""
    expected_title = str((report_contract or {}).get("title") or "").strip()
    expected_sections = [
        str(section.get("title") or "").strip()
        for section in ((report_contract or {}).get("sections") or [])
        if str(section.get("title") or "").strip()
    ]
    missing_sections = [
        section_title
        for section_title in expected_sections
        if f"## {section_title}" not in str(report_text or "")
    ]
    return {
        "title_matches": (not expected_title) or actual_title == expected_title,
        "missing_sections": missing_sections,
        "expected_section_count": len(expected_sections),
    }


def verify_report_references(report_text: str) -> dict[str, Any]:
    """Verify references section and inline citation presence."""

    main_body, references = _split_report_references(report_text)
    reference_lines = re.findall(r"(?m)^\[(\d+)\]\s+.+$", references)
    body_reference_numbers = count_valid_reference_numbers(
        main_body,
        max((int(num) for num in reference_lines), default=0),
    )
    return {
        "has_references_section": bool(references.strip()),
        "reference_count": len(reference_lines),
        "body_reference_count": len(body_reference_numbers),
    }


def verify_report_mode_compliance(
    report_text: str,
    mode: str,
    minimum_body_chars: int = 0,
) -> dict[str, Any]:
    """Verify that the report respects the selected delivery mode."""

    normalized_mode = str(mode or "").strip().lower()
    main_body, _ = _split_report_references(report_text)
    main_body_length = len(str(main_body or ""))
    numeric_claim_count = len(
        re.findall(
            r"\b(?:19|20)\d{2}\b|"
            r"\b\d+(?:\.\d+)?\s*(?:%|％|GWh|MWh|kWh|Wh/kg|Wh/L|亿元|万美元)\b|"
            r"\$\s?\d+(?:\.\d+)?(?:/\s?kWh)?|"
            r"\bIRR\s*\d+(?:\.\d+)?%?",
            main_body,
            flags=re.IGNORECASE,
        )
    )
    reasons: list[str] = []
    if normalized_mode == "bounded_report" and numeric_claim_count >= 4:
        reasons.append("bounded_report_contains_strong_numeric_claims")
    effective_min_chars = max(0, int(minimum_body_chars or 0))
    if normalized_mode == "standard_report":
        if effective_min_chars > 0:
            if main_body_length < effective_min_chars:
                reasons.append("report_body_below_min_chars")
        elif main_body_length < 4000:
            reasons.append("standard_report_body_too_short")
    return {
        "mode": normalized_mode,
        "numeric_claim_count": numeric_claim_count,
        "main_body_chars": main_body_length,
        "minimum_body_chars": effective_min_chars,
        "reasons": reasons,
    }


def build_report_verification_result(
    report_text: str,
    report_contract: dict[str, Any],
    delivery_mode: str,
    minimum_body_chars: int = 0,
    section_attempt_summary: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Build a single verification payload for final report generation."""

    contract_check = verify_report_contract_alignment(report_text, report_contract)
    reference_check = verify_report_references(report_text)
    mode_check = verify_report_mode_compliance(
        report_text,
        delivery_mode,
        minimum_body_chars=minimum_body_chars,
    )
    reasons: list[str] = []
    if not contract_check["title_matches"]:
        reasons.append("report_title_mismatch")
    if contract_check["missing_sections"]:
        reasons.append("report_missing_contract_sections")
    if not reference_check["has_references_section"]:
        reasons.append("missing_references_section")
    if reference_check["body_reference_count"] <= 0:
        reasons.append("missing_body_references")
    reasons.extend(mode_check["reasons"])
    section_summary = (
        section_attempt_summary
        if isinstance(section_attempt_summary, dict)
        else {}
    )
    return {
        "passes": not reasons,
        "mode": str(delivery_mode or ""),
        "rewrite_applied": False,
        "reasons": reasons,
        "metrics": {
            **contract_check,
            **reference_check,
            **mode_check,
            "citation_grounding": (
                round(
                    reference_check["body_reference_count"]
                    / max(1, reference_check["reference_count"]),
                    3,
                )
                if reference_check["reference_count"] > 0
                else 0.0
            ),
            "coverage": float((report_contract or {}).get("coverage_ratio") or 0.0),
            "source_quality": (
                1.0
                if reference_check["reference_count"] >= 3
                else round(reference_check["reference_count"] / 3, 3)
            ),
            "report_length": len(str(report_text or "")),
            "section_attempt_summary": section_summary,
        },
    }


__all__ = [
    "build_report_verification_result",
    "report_text_looks_like_failure",
    "verify_report_contract_alignment",
    "verify_report_mode_compliance",
    "verify_report_references",
]
