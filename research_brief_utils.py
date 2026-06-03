"""Utilities for generating and normalizing research briefs."""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, get_buffer_string


def extract_latest_user_request(messages: list[Any]) -> str:
    """Recover the latest human request for deterministic brief fallback."""
    for message in reversed(messages or []):
        if isinstance(message, HumanMessage):
            content = str(message.content or "").strip()
            if content:
                return content
    buffered = get_buffer_string(messages or [])
    return str(buffered or "").strip()


def build_heuristic_research_brief(user_request: str) -> str:
    """Build a usable brief without another expensive model round-trip."""
    cleaned_request = re.sub(r"\s+", " ", str(user_request or "")).strip()
    if not cleaned_request:
        return (
            "研究对象：未明确。\n"
            "目标问题：请基于用户请求生成研究简报，并保留来源要求、关键约束、待确认项与预期输出。\n"
            "关键维度：研究对象、目标问题、关键约束、证据来源、待确认项、输出形式。"
        )
    if len(cleaned_request) > 1800:
        cleaned_request = cleaned_request[:1100] + " ... " + cleaned_request[-500:]
    return "\n".join(
        [
            f"研究对象：{cleaned_request}",
            "目标问题：围绕用户请求形成一份可执行的研究简报，保留研究范围、目标问题、关键约束与来源优先级。",
            "关键维度：研究对象、目标问题、关键指标/约束、来源要求、待确认项、输出预期。",
            "",
            f"用户原始请求：{cleaned_request}",
            "统一要求：1) 优先官方与原始来源；2) 对未公开信息标注为待确认或开放式参数；3) 输出时区分事实、判断与假设。",
        ]
    )


def extract_brief_anchor_terms(brief_text: str, max_terms: int = 24) -> list[str]:
    """Extract compact anchor terms from the normalized research brief."""
    text = str(brief_text or "").strip().lower()
    if not text:
        return []

    chinese_terms: list[str] = []
    for block in re.findall(r"[\u4e00-\u9fff]{2,24}", text):
        for part in re.split(r"[，。、；：\s/（）()\-与和及]", block):
            term = part.strip()
            if len(term) < 2:
                continue
            if term in {"研究对象", "目标问题", "关键维度", "用户原始请求", "统一要求"}:
                continue
            chinese_terms.append(term)
    mixed_terms = [
        token
        for token in re.findall(r"[\u4e00-\u9fffA-Za-z][\u4e00-\u9fffA-Za-z0-9\-\+]{2,24}", text)
        if any("\u4e00" <= ch <= "\u9fff" for ch in token) and re.search(r"[a-z]", token)
    ]

    english_terms = [
        token
        for token in re.findall(r"[a-z][a-z0-9\-\+]{2,}", text)
        if token not in {"research", "brief", "source", "sources", "requirement", "requirements"}
    ]

    merged = []
    seen = set()
    for term in sorted(set(chinese_terms + mixed_terms + english_terms), key=len, reverse=True):
        normalized = re.sub(r"\s+", "", term)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        merged.append(term)
        if len(merged) >= max_terms:
            break
    return merged


def _strip_markdown_code_fences(text: str) -> str:
    cleaned = re.sub(r"^\s*```(?:json)?\s*", "", str(text or ""), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```\s*$", "", cleaned)
    return cleaned.strip()


def _extract_json_candidate(text: str) -> str:
    cleaned = _strip_markdown_code_fences(text)
    if cleaned.startswith("{") and cleaned.endswith("}"):
        return cleaned
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    return match.group(0).strip() if match else ""


def _load_json_relaxed(text: str) -> Any:
    cleaned = _strip_markdown_code_fences(text)
    if not cleaned:
        return None
    candidates = [cleaned, re.sub(r"[\x00-\x1f]", " ", cleaned)]
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    return None


def _contains_any(text: str, patterns: tuple[str, ...]) -> bool:
    """Return true if text contains any regex pattern."""
    return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns)


def _looks_like_unsupported_scope_expansion(candidate: str, user_request: str) -> bool:
    """Detect when a generated brief invents research scope not present in the request."""
    request = str(user_request or "").strip().lower()
    brief = str(candidate or "").strip().lower()
    if not request or not brief:
        return False

    extra_scope_categories = 0
    scope_patterns = (
        (
            r"20\d{2}\s*[-—~至到]\s*20\d{2}",
            r"20\d{2}/\d{1,2}",
            r"近\s*\d+\s*年",
            r"月度",
            r"季度",
            r"日频",
        ),
        (
            r"回归",
            r"相关系数",
            r"系数",
            r"量化",
            r"解释力",
            r"显著因子",
            r"因果方向",
        ),
        (
            r"fred",
            r"imf",
            r"彭博",
            r"世界黄金协会",
            r"\bwgc\b",
            r"gold demand trends",
            r"\bdoi\b",
        ),
        (
            r"xau/usd",
            r"\btips\b",
            r"\bdxy\b",
            r"5y5y",
            r"\bgpr\b",
            r"央行购金",
            r"\betf\b",
        ),
    )
    public_source_requested = _contains_any(
        request,
        (
            r"公开",
            r"来源",
            r"引用",
            r"出处",
            r"source",
            r"citation",
            r"reference",
        ),
    )
    for idx, patterns in enumerate(scope_patterns):
        if idx == 2 and public_source_requested:
            continue
        if _contains_any(brief, patterns) and not _contains_any(request, patterns):
            extra_scope_categories += 1

    concise_request = len(request) <= 140 or _contains_any(
        request,
        (
            r"两句话",
            r"一句话",
            r"简要",
            r"极简",
            r"概括",
            r"总结",
        ),
    )
    threshold = 1 if concise_request else 2
    return extra_scope_categories >= threshold


def has_unsupported_scope_expansion(candidate: str, user_request: str) -> bool:
    """Check whether candidate adds unrequested time, method, source, or asset scope."""
    return _looks_like_unsupported_scope_expansion(candidate, user_request)


def normalize_research_brief_text(raw_text: Any, fallback_user_request: str = "") -> str:
    """Normalize brief text from structured/fallback outputs into plain research brief prose."""
    text = str(raw_text or "").strip()
    if not text:
        return build_heuristic_research_brief(fallback_user_request)

    parsed = _load_json_relaxed(text)
    if parsed is None:
        json_candidate = _extract_json_candidate(text)
        if json_candidate:
            parsed = _load_json_relaxed(json_candidate)
    if isinstance(parsed, dict):
        candidate = (
            parsed.get("research_brief")
            or parsed.get("brief")
            or parsed.get("topic")
            or ""
        )
        if candidate:
            text = str(candidate).strip()

    text = re.sub(r"\s+", " ", text).strip()
    if not text or text == "请基于用户请求生成研究简报。":
        return build_heuristic_research_brief(fallback_user_request)
    if has_unsupported_scope_expansion(text, fallback_user_request):
        return build_heuristic_research_brief(fallback_user_request)
    return text
