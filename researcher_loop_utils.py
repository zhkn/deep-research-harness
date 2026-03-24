"""Lightweight helpers for researcher loop guards."""

from __future__ import annotations

import re
from urllib.parse import urlparse


SEARCH_TOOL_NAMES = {
    "enhanced_search",
    "tavily_search",
    "web_search",
    "web_search_preview",
    "web_search_20250305",
}


def extract_urls_from_text(text: str) -> list[str]:
    """Extract unique URLs while preserving order."""
    if not text:
        return []
    raw_urls = re.findall(r"https?://[^\s\)\]\}]+", text)
    seen = set()
    urls = []
    for url in raw_urls:
        cleaned = url.rstrip(".,;:\"'<>")
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            urls.append(cleaned)
    return urls


def extract_domains_from_urls(urls: list[str], max_items: int = 4) -> list[str]:
    """Extract unique domains from URLs while preserving order."""
    if max_items <= 0:
        return []
    domains: list[str] = []
    seen: set[str] = set()
    for url in urls:
        try:
            netloc = urlparse(str(url or "")).netloc.lower().strip()
        except Exception:
            netloc = ""
        if not netloc:
            continue
        if netloc.startswith("www."):
            netloc = netloc[4:]
        if netloc in seen:
            continue
        seen.add(netloc)
        domains.append(netloc)
        if len(domains) >= max_items:
            break
    return domains


def extract_search_source_titles(text: str, max_items: int = 4) -> list[str]:
    """Extract source titles from formatted search tool output."""
    if not text or max_items <= 0:
        return []
    titles: list[str] = []
    seen: set[str] = set()

    source_heading_matches = re.findall(
        r"---\s*SOURCE\s*\d+\s*:\s*(.+?)\s*---",
        text,
        flags=re.IGNORECASE,
    )
    inventory_matches = re.findall(
        r"(?m)^-\s+(.+?)\s+\|\s+https?://",
        text,
    )
    for raw_title in source_heading_matches + inventory_matches:
        title = re.sub(r"\s{2,}", " ", str(raw_title or "")).strip()
        title = title.strip("-|: ")
        if not title or len(title) < 3:
            continue
        signature = title.lower()
        if signature in seen:
            continue
        seen.add(signature)
        titles.append(title[:120])
        if len(titles) >= max_items:
            break
    return titles


def summarize_search_observation(tool_name: str, observation: str) -> dict[str, object]:
    """Build a compact, user-safe summary for search tool traces."""
    text = str(observation or "").strip()
    urls = extract_urls_from_text(text)
    titles = extract_search_source_titles(text)
    domains = extract_domains_from_urls(urls)
    query_count = len(re.findall(r"\|\s+query:", text))
    if query_count == 0:
        query_count = len(re.findall(r'"query"\s*:', text))
    preview_lines: list[str] = []
    for raw_line in text.splitlines():
        line = re.sub(r"\s{2,}", " ", str(raw_line or "")).strip()
        if not line:
            continue
        if line.startswith("URL INVENTORY") or line.startswith("<SOURCE_REGISTRY>"):
            continue
        if line.startswith("--- SOURCE"):
            continue
        if line.startswith("SUMMARY:"):
            continue
        preview_lines.append(line)
        if len(preview_lines) >= 2:
            break
    result_preview = " | ".join(preview_lines)[:220]
    source_count = max(len(titles), len(urls))
    return {
        "tool_name": str(tool_name or ""),
        "url_count": len(urls),
        "source_count": source_count,
        "query_count": int(query_count),
        "domains": domains,
        "titles_preview": titles,
        "result_preview": result_preview,
        "low_signal": is_low_signal_search_observation(tool_name, text),
    }


def is_search_tool_name(tool_name: str) -> bool:
    return str(tool_name or "").strip() in SEARCH_TOOL_NAMES


def is_low_signal_search_observation(tool_name: str, observation: str) -> bool:
    """Detect search rounds that returned too little evidence to justify more loops."""
    if not is_search_tool_name(tool_name):
        return False
    text = str(observation or "").strip()
    if not text:
        return True
    lower_text = text.lower()
    if extract_urls_from_text(text):
        return False
    if any(
        marker in text
        for marker in ("未检索到", "无结果", "没有找到", "结果为空", "证据断裂")
    ):
        return True
    if any(
        marker in lower_text
        for marker in ("no result", "no relevant", "empty result", "no useful result")
    ):
        return True
    if "执行失败" in text or "调用超时" in text or "validation error" in lower_text:
        return True
    return len(text) <= 160


def extract_gap_focus_lines(text: str, max_items: int = 6) -> list[str]:
    """Extract short user-facing lines describing evidence gaps."""
    if not text or max_items <= 0:
        return []
    markers = (
        "未获取到",
        "未检索到",
        "未找到",
        "未披露",
        "无有效结果",
        "no valid search results",
        "no useful result",
        "证据缺口",
        "无法确认",
        "无法获取",
    )
    lines: list[str] = []
    seen: set[str] = set()
    for raw_line in re.split(r"[\n\r]+", str(text)):
        line = re.sub(r"^[\-\*\d\.\)\(、:：\s]+", "", str(raw_line or "")).strip()
        line = re.sub(r"\s{2,}", " ", line)
        if len(line) < 8 or len(line) > 220:
            continue
        lowered = line.lower()
        if not any(marker in lowered for marker in markers):
            continue
        signature = re.sub(r"[^\w\u4e00-\u9fff]+", "", lowered)
        if not signature or signature in seen:
            continue
        seen.add(signature)
        lines.append(line)
        if len(lines) >= max_items:
            break
    return lines


def merge_raw_note_fragments(
    existing_raw_notes: list[str] | None,
    messages: list[object] | None,
    max_fragments: int = 80,
) -> list[str]:
    """Accumulate raw researcher evidence without losing earlier tool outputs.

    The researcher loop keeps `researcher_messages` intentionally slim to protect
    model context size. This helper preserves a separate append-only evidence log
    for downstream compression / evidence synthesis.
    """
    fragments: list[str] = []
    seen: set[str] = set()

    def add_fragment(value: object) -> None:
        text = str(value or "").strip()
        if not text:
            return
        signature = re.sub(r"\s+", " ", text)
        if signature in seen:
            return
        seen.add(signature)
        fragments.append(text)

    for item in existing_raw_notes or []:
        add_fragment(item)

    for message in messages or []:
        content = getattr(message, "content", message)
        add_fragment(content)

    if max_fragments > 0 and len(fragments) > max_fragments:
        return fragments[-max_fragments:]
    return fragments


def observation_signal_snapshot(observation: dict) -> dict[str, int | bool]:
    """Summarize whether a researcher observation contains usable external evidence."""
    existing_snapshot = observation.get("signal_snapshot")
    if isinstance(existing_snapshot, dict) and {
        "url_count",
        "evidence_fact_count",
        "low_signal",
    }.issubset(existing_snapshot.keys()):
        return {
            "url_count": int(existing_snapshot.get("url_count", 0) or 0),
            "evidence_fact_count": int(existing_snapshot.get("evidence_fact_count", 0) or 0),
            "low_signal": bool(existing_snapshot.get("low_signal", False)),
        }
    summary = str(observation.get("compressed_research", "") or "")
    raw_notes = "\n".join(
        str(item or "") for item in (observation.get("raw_notes", []) or [])
    )
    combined = "\n".join(part for part in (summary, raw_notes) if part).strip()
    urls = extract_urls_from_text(combined)
    evidence_facts = observation.get("evidence_facts", []) or []
    text_l = combined.lower()
    gap_markers = (
        "未获取到",
        "未检索到",
        "未找到",
        "无有效结果",
        "search failed",
        "no valid search results",
        "evidence gap",
        "证据缺口",
        "研究任务超时",
        "error executing research task",
        "maximum retries exceeded",
    )
    source_markers = (
        "sec",
        "10-k",
        "20-f",
        "investor presentation",
        "business update",
        "technical workshop",
        "nature",
        "joule",
        "doi",
        "纪要",
        "财报",
        "年报",
        "公告",
        "白皮书",
        "官方",
        "presentation",
    )
    has_source_like_signal = any(marker in text_l for marker in source_markers) and bool(
        re.search(r"(19|20)\d{2}|\b\d+(?:\.\d+)?\s*(?:%|gwh|wh|kwh|次)\b", text_l)
    )
    low_signal = (
        len(urls) == 0
        and len(evidence_facts) == 0
        and not has_source_like_signal
        and any(marker in text_l for marker in gap_markers)
    )
    return {
        "url_count": len(urls),
        "evidence_fact_count": len(evidence_facts),
        "low_signal": low_signal,
    }


def build_low_signal_research_summary(
    research_topic: str,
    raw_text: str,
    role: str = "general",
) -> str:
    """Build a deterministic summary for low-signal runs without another LLM call."""
    topic = str(research_topic or "").strip()
    combined = str(raw_text or "").strip()
    chinese = bool(re.search(r"[\u4e00-\u9fff]", f"{topic}\n{combined}"))
    gap_lines = extract_gap_focus_lines(combined, max_items=6)
    if chinese:
        coverage_lines = gap_lines or [
            "当前公开检索未形成稳定的外部可引用来源链。",
            "本轮研究只能明确证据边界，不能把检索缺口写成确定结论。",
        ]
        return "\n".join(
            [
                "### 当前结论边界",
                f"- 本研究员负责主题：{topic[:200]}",
                "- 连续多轮搜索未获得足够的一手来源或稳定网页证据，因此提前止损。",
                "- 以下内容应被视为证据缺口说明，而不是可直接写入最终报告的确定性判断。",
                "",
                "### 已暴露的主要证据缺口",
                *[f"- {line}" for line in coverage_lines],
                "",
                "### 建议的下一步",
                "- 优先转向官方文档、监管文件、标准原文、原始论文或企业原始披露，而不是继续泛搜索。",
                "- 若该主题依赖内部资料、专有数据库或人工核验，应在最终报告中明确标注来源缺口。",
                f"- 当前子任务角色：{role}；可保留本轮检索范围与失败路径，供最终证据缺口报告复用。",
            ]
        ).strip()

    coverage_lines = gap_lines or [
        "Public search did not produce a stable set of directly citable sources.",
        "This subtask should remain in evidence-gap mode rather than be turned into a firm conclusion.",
    ]
    return "\n".join(
        [
            "### Current Boundary",
            f"- Assigned subtask: {topic[:200]}",
            "- Consecutive search rounds failed to recover enough primary-source evidence, so the loop was stopped early.",
            "- The items below document evidence gaps and search boundaries, not final conclusions.",
            "",
            "### Main Evidence Gaps",
            *[f"- {line}" for line in coverage_lines],
            "",
            "### Recommended Next Step",
            "- Move to official filings, standards text, primary papers, or vendor documentation instead of broader web search.",
            "- If the answer depends on internal material or paid databases, mark that dependency explicitly in the final report.",
            f"- Researcher role for this subtask: {role}.",
        ]
    ).strip()


def build_compact_timeout_handoff(
    research_topic: str,
    raw_text: str,
    role: str = "general",
    max_gap_items: int = 5,
    max_url_items: int = 6,
    max_context_items: int = 3,
) -> str:
    """Build a compact handoff packet for compression timeout fallback."""
    topic = str(research_topic or "").strip()
    combined = str(raw_text or "").strip()
    chinese = bool(re.search(r"[\u4e00-\u9fff]", f"{topic}\n{combined}"))
    gap_lines = extract_gap_focus_lines(combined, max_items=max_gap_items)
    urls = extract_urls_from_text(combined)[: max(0, max_url_items)]

    context_lines: list[str] = []
    seen_context: set[str] = set()
    for raw_line in re.split(r"[\n\r]+", combined):
        line = re.sub(r"^[\-\*\d\.\)\(、:：\s]+", "", str(raw_line or "")).strip()
        line = re.sub(r"\s{2,}", " ", line)
        if len(line) < 12 or len(line) > 180:
            continue
        if line.startswith("http://") or line.startswith("https://"):
            continue
        signature = re.sub(r"[^\w\u4e00-\u9fff]+", "", line.lower())
        if not signature or signature in seen_context:
            continue
        seen_context.add(signature)
        context_lines.append(line[:180])
        if len(context_lines) >= max_context_items:
            break

    if chinese:
        lines = [
            "### Supervisor Handoff",
            f"- 子任务：{topic[:180] or '未命名子任务'}",
            f"- 研究员角色：{role}",
            "- 压缩阶段超时，以下仅保留短摘要线索与来源入口，避免将整段原始检索文本继续回灌。",
        ]
        if gap_lines:
            lines.extend(
                [
                    "",
                    "### 关键证据缺口",
                    *[f"- {line}" for line in gap_lines],
                ]
            )
        elif context_lines:
            lines.extend(
                [
                    "",
                    "### 当前边界提示",
                    *[f"- {line}" for line in context_lines],
                ]
            )
        if urls:
            lines.extend(
                [
                    "",
                    "### 来源线索",
                    *[f"- {url}" for url in urls],
                ]
            )
        return "\n".join(lines).strip()

    lines = [
        "### Supervisor Handoff",
        f"- Subtask: {topic[:180] or 'Unnamed subtask'}",
        f"- Researcher role: {role}",
        "- Compression timed out, so only a compact summary and source leads are retained instead of the full raw notes dump.",
    ]
    if gap_lines:
        lines.extend(
            [
                "",
                "### Main Evidence Gaps",
                *[f"- {line}" for line in gap_lines],
            ]
        )
    elif context_lines:
        lines.extend(
            [
                "",
                "### Current Boundary Hints",
                *[f"- {line}" for line in context_lines],
            ]
        )
    if urls:
        lines.extend(
            [
                "",
                "### Source Leads",
                *[f"- {url}" for url in urls],
            ]
        )
    return "\n".join(lines).strip()


def looks_like_planning_only_response(response_content: str) -> bool:
    """Detect verbose planning prose that should have been a real tool call."""
    content = str(response_content or "").strip()
    if not content:
        return False
    planning_markers = (
        "研究启动声明",
        "第一步",
        "检索策略",
        "锁定官方披露渠道",
        "先对",
        "查询组",
        "任务边界",
        "研究计划",
    )
    return any(marker in content for marker in planning_markers)
