"""Small shared helpers extracted from the legacy core.utils surface."""

import json
import re
from datetime import datetime
from typing import Any, Optional, Union

from langchain_core.utils.json import parse_partial_json


def safe_ratio(numerator: Union[float, int], denominator: Union[float, int]) -> float:
    """Return a defensive ratio without raising on empty/invalid denominators."""
    try:
        denominator_value = float(denominator)
        if denominator_value == 0:
            return 0.0
        return float(numerator) / denominator_value
    except Exception:
        return 0.0


def normalize_mode_name(value: Any) -> str:
    """Normalize delivery/report mode names into stable lowercase tokens."""
    text = str(value or "").strip().lower()
    aliases = {
        "standard": "standard_report",
        "standardreport": "standard_report",
        "bounded": "bounded_report",
        "boundedreport": "bounded_report",
        "evidence_gap": "bounded_report",
        "gap": "bounded_report",
    }
    return aliases.get(text.replace(" ", "").replace("-", "_"), text)


def coerce_optional_dict(value: Any) -> dict[str, Any]:
    """Return the input when it is a dict, otherwise a safe empty dict."""
    return value if isinstance(value, dict) else {}


def _summarize_exception_message(error: Exception, max_length: int = 240) -> str:
    """Build a compact single-line error summary for logs."""
    message = str(error or "").strip().replace("\n", " ")
    if len(message) <= max_length:
        return message
    return message[: max_length - 3] + "..."


def describe_exception_for_logs(error: Exception, max_length: int = 500) -> str:
    """Build a richer log message including provider HTTP metadata when available."""
    parts = [f"{type(error).__name__}: {_summarize_exception_message(error, max_length=max_length)}"]

    status_code = getattr(error, "status_code", None)
    if status_code:
        parts.append(f"status={status_code}")

    request = getattr(error, "request", None)
    method = getattr(request, "method", None)
    url = getattr(request, "url", None)
    if method or url:
        parts.append(f"request={method or 'UNKNOWN'} {url}")

    response = getattr(error, "response", None)
    response_url = getattr(response, "url", None)
    if response_url and str(response_url) != str(url):
        parts.append(f"response_url={response_url}")

    body = getattr(error, "body", None)
    if body:
        body_text = str(body).replace("\n", " ")
        if len(body_text) > 160:
            body_text = body_text[:157] + "..."
        parts.append(f"body={body_text}")

    return " | ".join(parts)


def _extract_json_object_from_index(
    text: str, start_idx: int
) -> tuple[Optional[str], Optional[int]]:
    """从指定位置开始提取完整 JSON 对象。

    Extract a complete JSON object from the given start index.
    """
    if start_idx < 0:
        return None, None
    brace_start = text.find("{", start_idx)
    if brace_start == -1:
        return None, None

    stack = []
    for i in range(brace_start, len(text)):
        char = text[i]
        if char in "{[":
            stack.append(char)
        elif char == "}" and stack and stack[-1] == "{":
            stack.pop()
            if not stack:
                return text[brace_start : i + 1], i + 1
        elif char == "]" and stack and stack[-1] == "[":
            stack.pop()
            if not stack:
                return text[brace_start : i + 1], i + 1

    return None, None


def strip_markdown_code_fences(text: str) -> str:
    """Strip Markdown code fences around JSON payloads."""
    if not text or not isinstance(text, str):
        return ""
    cleaned = re.sub(r"^\s*```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```\s*$", "", cleaned)
    return cleaned.strip()


def extract_json_object_from_text(
    text: str, marker: Optional[str] = None
) -> Optional[str]:
    """Extract a JSON object from raw text, tolerant of code fences."""
    if not text or not isinstance(text, str):
        return None

    cleaned = strip_markdown_code_fences(text)
    if cleaned and cleaned[0] in "{[":
        try:
            json.loads(cleaned)
            return cleaned
        except json.JSONDecodeError:
            pass

    search_text = cleaned or text
    marker_positions = []
    if marker:
        marker_positions = [
            match.start() for match in re.finditer(re.escape(marker), search_text)
        ]
    if not marker_positions:
        marker_positions = [0]

    for marker_pos in marker_positions:
        start_pos = search_text.rfind("{", 0, marker_pos + 1)
        if start_pos < 0:
            start_pos = search_text.find("{", marker_pos)
        if start_pos < 0:
            continue
        json_str, _ = _extract_json_object_from_index(search_text, start_pos)
        if not json_str:
            continue
        try:
            json.loads(json_str)
            return json_str
        except json.JSONDecodeError:
            continue
    return None


def load_json_relaxed(text: str) -> Optional[Any]:
    """Load JSON with relaxed recovery for malformed control characters."""
    if text is None:
        return None
    cleaned = strip_markdown_code_fences(str(text))
    if not cleaned:
        return None

    candidates = [cleaned]
    sanitized = re.sub(r"[\x00-\x1f]", " ", cleaned)
    if sanitized != cleaned:
        candidates.append(sanitized)

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            return _sanitize_json_control_chars(parsed)
        except json.JSONDecodeError:
            pass
        try:
            parsed = parse_partial_json(candidate, strict=False)
        except Exception:
            parsed = None
        if parsed is not None:
            return _sanitize_json_control_chars(parsed)
    return None


def _sanitize_json_control_chars(value: Any) -> Any:
    """Recursively replace control characters in parsed JSON payloads."""
    if isinstance(value, str):
        sanitized = re.sub(r"[\x00-\x1f]+", " ", value)
        return re.sub(r"\s{2,}", " ", sanitized).strip()
    if isinstance(value, list):
        return [_sanitize_json_control_chars(item) for item in value]
    if isinstance(value, dict):
        return {
            key: _sanitize_json_control_chars(item) for key, item in value.items()
        }
    return value


def get_today_str() -> str:
    """Get current date formatted for display in prompts and outputs.

    Returns:
        Human-readable date string in format like 'Mon Jan 15, 2024'
    """
    now = datetime.now()
    return f"{now:%a} {now:%b} {now.day}, {now:%Y}"


def get_config_value(value):
    """Extract value from configuration, handling enums and None values."""
    if value is None:
        return None
    if isinstance(value, str):
        return value
    elif isinstance(value, dict):
        return value
    else:
        return value.value


__all__ = [
    "safe_ratio",
    "normalize_mode_name",
    "coerce_optional_dict",
    "describe_exception_for_logs",
    "strip_markdown_code_fences",
    "extract_json_object_from_text",
    "load_json_relaxed",
    "get_today_str",
    "get_config_value",
]
