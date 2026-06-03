"""Benchmark evaluator for Deep Research end-to-end runs."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from core.shared_utils import normalize_mode_name

TIMESTAMP_RE = re.compile(
    r"(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d{3}"
)


@dataclass
class LogMetrics:
    elapsed_minutes: float = 0.0
    warning_count: int = 0
    error_count: int = 0
    supervisor_no_toolcall_retries: int = 0
    supervisor_pseudo_toolcall_responses: int = 0
    supervisor_timeout_count: int = 0
    review_timeout_count: int = 0
    compression_timeout_count: int = 0
    research_topic_missing_count: int = 0
    tool_validation_error_count: int = 0
    citation_candidates: int = 0
    fact_sources: int = 0
    coverage_ratio: float = 0.0
    body_reference_count: int = 0
    min_body_reference_count: int = 0
    evidence_gap_mode: bool = False
    topic_drift_flag: bool = False
    asks_user_again_flag: bool = False
    duplicate_report_flag: bool = False
    report_save_count: int = 0
    section_anchor_zero_count: int = 0
    weak_section_grounding_fallback_count: int = 0
    summary_section_fallback_count: int = 0
    conduct_research_blocked_count: int = 0
    supervisor_think_only_loops: int = 0
    researcher_max_iteration_handoffs: int = 0
    researcher_low_signal_handoffs: int = 0
    global_low_signal_termination_count: int = 0
    research_brief_excerpt: str = ""
    conduct_topics: list[str] = field(default_factory=list)
    drift_topics: list[str] = field(default_factory=list)
    parallel_researcher_count: int = 0
    traceable_researcher_count: int = 0
    traced_tool_call_count: int = 0
    orphan_tool_event_count: int = 0
    terminal_chain_gap_count: int = 0
    observed_trace_task_ids: list[str] = field(default_factory=list)
    researcher_trace_summaries: list[dict[str, Any]] = field(default_factory=list)
    search_result_trace_count: int = 0
    search_result_url_total: int = 0
    search_low_signal_result_count: int = 0
    search_analysis_trace_count: int = 0
    delivery_mode_selected: str = ""
    delivery_decision_reason: str = ""
    search_failure_hits: int = 0
    fast_synthesis_triggered: bool = False
    structured_findings_origin: str = ""
    search_candidate_log_count: int = 0
    search_candidate_raw_hits_total: int = 0
    search_candidate_filtered_hits_total: int = 0
    search_candidate_zero_raw_count: int = 0
    search_candidate_fallback_count: int = 0
    section_retry_count: int = 0
    section_simplified_degrade_count: int = 0
    section_quality_fail_count: int = 0
    section_fallback_count: int = 0
    section_convergence_ratio: float = 1.0


@dataclass
class ReportMetrics:
    title: str = ""
    main_body_chars: int = 0
    section_count: int = 0
    reference_count: int = 0
    body_reference_count: int = 0
    has_references_section: bool = False
    contains_internal_marker: bool = False
    numeric_claim_density: int = 0
    delivery_mode_detected: str = ""
    references_section_present: bool = False
    bounded_report_boundary_ok: bool = False


@dataclass
class BenchmarkResult:
    task_id: str = ""
    task_class: str = ""
    topic: str = ""
    scores: dict[str, int] = field(default_factory=dict)
    hard_fail: bool = False
    hard_fail_reasons: list[str] = field(default_factory=list)
    key_metrics: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    log_metrics: dict[str, Any] = field(default_factory=dict)
    report_metrics: dict[str, Any] = field(default_factory=dict)


def _parse_timestamp(line: str) -> Optional[datetime]:
    match = TIMESTAMP_RE.search(line)
    if not match:
        return None
    return datetime.strptime(match.group("ts"), "%Y-%m-%d %H:%M:%S")


def _extract_first_title(report_text: str) -> str:
    for line in report_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            title = stripped[2:].strip()
            title = re.sub(r"<a\s+id=\"[^\"]+\"></a>", "", title)
            title = re.sub(r"\s*#{2,6}\s+.*$", "", title)
            return title.strip()
    return ""


def _normalize_report_text(report_text: str) -> str:
    normalized = report_text.replace("\r\n", "\n")
    normalized = re.sub(r"(<a\s+id=\"section-\d+\"></a>)\s*(#{2,6}\s+)", r"\1\n\2", normalized)
    normalized = re.sub(r"(\S)\s+(#{2,6}\s+\d+\.\s+)", r"\1\n\2", normalized)
    normalized = re.sub(r"(\S)\s+(#{2,6}\s+(?:参考资料|参考文献|References|Sources)\s*$)", r"\1\n\2", normalized, flags=re.MULTILINE)
    return normalized


_TOPIC_STOPWORDS = {
    "研究",
    "报告",
    "详细",
    "需要",
    "给出",
    "以及",
    "进行",
    "分析",
    "商业化",
    "路线图",
    "视角",
    "报告语言",
    "原始出处",
    "general",
    "quantitative",
    "qualitative",
    "market",
}

TRACE_RESEARCHER_PREFIX = "TRACE_RESEARCHER "
TRACE_TOOL_CALL_PREFIX = "TRACE_TOOL_CALL "
TRACE_SUPERVISOR_DISPATCH_PREFIX = "TRACE_SUPERVISOR_DISPATCH "


def _extract_topic_tokens(text: str) -> set[str]:
    if not text:
        return set()
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9+\-_/]{3,}|[\u4e00-\u9fff]{2,8}", text)
    normalized: set[str] = set()
    for token in tokens:
        cleaned = token.strip().lower()
        if not cleaned or cleaned in _TOPIC_STOPWORDS:
            continue
        if re.fullmatch(r"(20\d{2}|[0-9]+)", cleaned):
            continue
        normalized.add(cleaned)
    return normalized


def _topic_overlap_ratio(brief_text: str, topic_text: str) -> float:
    brief_tokens = _extract_topic_tokens(brief_text)
    topic_tokens = _extract_topic_tokens(topic_text)
    if not brief_tokens or not topic_tokens:
        return 0.0
    overlap = len(brief_tokens & topic_tokens)
    return overlap / max(1, min(len(topic_tokens), 8))


def _topic_equivalent_to_brief(brief_text: str, topic_text: str) -> bool:
    """Accept compact paraphrases that preserve the brief's core object and intent."""
    brief = str(brief_text or "").lower()
    topic = str(topic_text or "").lower()
    if not brief or not topic:
        return False
    if topic in brief or brief in topic:
        return True
    if (
        ("黄金" in brief or "gold" in brief)
        and ("黄金" in topic or "gold" in topic)
        and ("宏观" in brief or "macro" in brief)
        and ("宏观" in topic or "macro" in topic or "驱动" in topic)
    ):
        return True
    return False


def _extract_trace_payload(line: str, prefix: str) -> Optional[dict[str, Any]]:
    if prefix not in line:
        return None
    payload_text = line.split(prefix, 1)[1].strip()
    if not payload_text:
        return None
    try:
        parsed = json.loads(payload_text)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def parse_parallel_researcher_traces(
    log_text: str,
    trace_task_id: str = "",
) -> dict[str, Any]:
    researchers: dict[str, dict[str, Any]] = {}
    orphan_tool_event_count = 0
    observed_trace_task_ids: list[str] = []
    search_result_trace_count = 0
    search_result_url_total = 0
    search_low_signal_result_count = 0
    search_analysis_trace_count = 0

    def ensure_researcher(payload: dict[str, Any]) -> Optional[dict[str, Any]]:
        task_id = str(payload.get("task_id") or "").strip()
        if trace_task_id and task_id and task_id != trace_task_id:
            return None
        task_scope = task_id or "__legacy__"
        researcher_id = str(payload.get("researcher_id") or "").strip()
        if not researcher_id:
            return None
        if task_id and task_id not in observed_trace_task_ids:
            observed_trace_task_ids.append(task_id)
        researcher_key = f"{task_scope}::{researcher_id}"
        trace = researchers.setdefault(
            researcher_key,
            {
                "task_id": task_id,
                "researcher_id": researcher_id,
                "role": str(payload.get("role") or "general").lower(),
                "topic_excerpt": "",
                "phases": [],
                "tool_calls": {},
                "dispatched": False,
                "completed": False,
            },
        )
        role = str(payload.get("role") or "").strip().lower()
        if role:
            trace["role"] = role
        topic_excerpt = str(payload.get("topic_excerpt") or "").strip()
        if topic_excerpt and not trace["topic_excerpt"]:
            trace["topic_excerpt"] = topic_excerpt
        return trace

    for raw_line in log_text.splitlines():
        line = str(raw_line or "").strip()
        if not line:
            continue

        dispatch_payload = _extract_trace_payload(line, TRACE_SUPERVISOR_DISPATCH_PREFIX)
        if dispatch_payload is not None:
            trace = ensure_researcher(dispatch_payload)
            if trace is None:
                continue
            trace["dispatched"] = True
            event = str(dispatch_payload.get("event") or "").strip()
            if event:
                trace["phases"].append(f"dispatch:{event}")
                if event == "complete":
                    trace["completed"] = True
            continue

        researcher_payload = _extract_trace_payload(line, TRACE_RESEARCHER_PREFIX)
        if researcher_payload is not None:
            trace = ensure_researcher(researcher_payload)
            if trace is None:
                continue
            phase = str(researcher_payload.get("phase") or "").strip()
            if phase:
                trace["phases"].append(phase)
                if phase == "compress_end":
                    trace["completed"] = True
                if phase == "search_observation_assessment":
                    search_analysis_trace_count += 1
            continue

        tool_payload = _extract_trace_payload(line, TRACE_TOOL_CALL_PREFIX)
        if tool_payload is not None:
            trace = ensure_researcher(tool_payload)
            if trace is None:
                orphan_tool_event_count += 1
                continue
            tool_call_id = str(tool_payload.get("tool_call_id") or "").strip()
            if not tool_call_id:
                orphan_tool_event_count += 1
                continue
            tool_trace = trace["tool_calls"].setdefault(
                tool_call_id,
                {
                    "tool_call_id": tool_call_id,
                    "tool_name": str(tool_payload.get("tool_name") or "unknown_tool"),
                    "iteration": int(tool_payload.get("iteration") or 0),
                    "tool_index": int(tool_payload.get("tool_index") or 0),
                    "events": [],
                    "status": "",
                },
            )
            event = str(tool_payload.get("event") or "").strip()
            if event:
                tool_trace["events"].append(event)
            status = str(tool_payload.get("status") or "").strip()
            if status:
                tool_trace["status"] = status
            for field_name in (
                "url_count",
                "source_count",
                "query_count",
                "low_signal",
                "domains",
                "titles_preview",
                "result_preview",
            ):
                if field_name in tool_payload:
                    tool_trace[field_name] = tool_payload.get(field_name)
            continue

    trace_summaries: list[dict[str, Any]] = []
    terminal_chain_gap_count = 0
    traced_tool_call_count = 0
    def sort_key(value: str) -> tuple[str, Any]:
        task_scope, researcher_id = value.split("::", 1)
        if researcher_id.isdigit():
            return task_scope, 0, int(researcher_id)
        return task_scope, 1, researcher_id

    for researcher_key in sorted(researchers.keys(), key=sort_key):
        trace = researchers[researcher_key]
        tool_calls = list(trace["tool_calls"].values())
        traced_tool_call_count += len(tool_calls)
        for item in tool_calls:
            if item.get("tool_name") in {
                "tavily_search",
                "web_search",
                "web_search_preview",
                "web_search_20250305",
            }:
                if item.get("result_preview") or item.get("url_count") is not None:
                    search_result_trace_count += 1
                    search_result_url_total += int(item.get("url_count") or 0)
                    if bool(item.get("low_signal")):
                        search_low_signal_result_count += 1
        completed = bool(trace.get("completed"))
        if not completed:
            terminal_chain_gap_count += 1
        trace_summaries.append(
            {
                "task_id": trace["task_id"],
                "researcher_id": trace["researcher_id"],
                "role": trace["role"],
                "topic_excerpt": trace["topic_excerpt"][:120],
                "phase_count": len(trace["phases"]),
                "phases": trace["phases"][:12],
                "tool_call_count": len(tool_calls),
                "completed": completed,
                "tool_calls": [
                    {
                        "tool_call_id": item["tool_call_id"],
                        "tool_name": item["tool_name"],
                        "iteration": item["iteration"],
                        "events": item["events"][:4],
                        "status": item["status"] or ("ok" if "finish" in item["events"] else ""),
                        "url_count": int(item.get("url_count") or 0),
                        "source_count": int(item.get("source_count") or 0),
                        "query_count": int(item.get("query_count") or 0),
                        "low_signal": bool(item.get("low_signal", False)),
                        "domains": list(item.get("domains", []) or [])[:4],
                        "titles_preview": list(item.get("titles_preview", []) or [])[:3],
                        "result_preview": str(item.get("result_preview", "") or "")[:180],
                    }
                    for item in tool_calls[:8]
                ],
            }
        )

    parallel_researcher_count = len(trace_summaries)
    traceable_researcher_count = sum(
        1
        for item in trace_summaries
        if item["phase_count"] > 0 or item["tool_call_count"] > 0
    )

    return {
        "parallel_researcher_count": parallel_researcher_count,
        "traceable_researcher_count": traceable_researcher_count,
        "traced_tool_call_count": traced_tool_call_count,
        "orphan_tool_event_count": orphan_tool_event_count,
        "terminal_chain_gap_count": terminal_chain_gap_count,
        "search_result_trace_count": search_result_trace_count,
        "search_result_url_total": search_result_url_total,
        "search_low_signal_result_count": search_low_signal_result_count,
        "search_analysis_trace_count": search_analysis_trace_count,
        "observed_trace_task_ids": observed_trace_task_ids[:24],
        "researcher_trace_summaries": trace_summaries[:12],
    }


def parse_log_metrics(log_text: str, trace_task_id: str = "") -> LogMetrics:
    metrics = LogMetrics()
    lines = log_text.splitlines()

    brief_match = re.search(
        r"研究简报生成完毕 \(前100字\):\s*(.+?)\.\.\.",
        log_text,
        flags=re.DOTALL,
    )
    if brief_match:
        metrics.research_brief_excerpt = brief_match.group(1).strip()

    conduct_topics = []
    for pattern in (
        r"'research_topic':\s*'([^']+)'",
        r'"research_topic":\s*"([^"]+)"',
        r"'topic':\s*'([^']+)'",
        r'"topic":\s*"([^"]+)"',
    ):
        for match in re.finditer(pattern, log_text):
            topic = str(match.group(1) or "").strip()
            if topic.lower() in {"general", "quantitative", "qualitative", "market"}:
                continue
            if topic and topic not in conduct_topics:
                conduct_topics.append(topic)
    metrics.conduct_topics = conduct_topics[:20]

    timestamps = [ts for line in lines if (ts := _parse_timestamp(line)) is not None]
    if timestamps:
        metrics.elapsed_minutes = round(
            (timestamps[-1] - timestamps[0]).total_seconds() / 60.0, 2
        )

    metrics.warning_count = sum(" - WARNING - " in line for line in lines)
    metrics.error_count = sum(" - ERROR - " in line for line in lines)
    metrics.supervisor_no_toolcall_retries = sum(
        "Supervisor未返回tool_calls" in line for line in lines
    )
    metrics.supervisor_pseudo_toolcall_responses = sum(
        "Supervisor 的回复: content='ConductResearch(" in line
        or 'Supervisor 的回复: content="ConductResearch(' in line
        for line in lines
    )
    metrics.supervisor_timeout_count = sum(
        "Supervisor 模型调用超时" in line for line in lines
    )
    metrics.review_timeout_count = sum(
        "审查模型调用超时" in line for line in lines
    )
    metrics.compression_timeout_count = sum(
        "压缩超时（" in line for line in lines
    )
    metrics.research_topic_missing_count = sum(
        "研究主题缺失，无法执行研究任务" in line for line in lines
    )
    metrics.tool_validation_error_count = sum(
        "validation error for tavily_search" in line for line in lines
    )
    metrics.evidence_gap_mode = any(
        "最终报告进入证据缺口报告模式" in line for line in lines
    )
    metrics.asks_user_again_flag = any(
        "您想要研究什么具体主题呢" in line for line in lines
    )
    metrics.report_save_count = sum(
        "报告已保存到:" in line or "报告已回退保存到本地" in line for line in lines
    )
    metrics.duplicate_report_flag = metrics.report_save_count > 1
    metrics.section_anchor_zero_count = sum(
        "最终报告章节锚定:" in line and "body_refs=0" in line for line in lines
    )
    metrics.weak_section_grounding_fallback_count = sum(
        "最终报告章节锚定偏弱，改用确定性证据回退:" in line for line in lines
    )
    metrics.summary_section_fallback_count = sum(
        "最终报告章节锚定偏弱，改用确定性证据回退:" in line
        and "执行摘要" in line
        for line in lines
    )
    metrics.conduct_research_blocked_count = sum(
        "拦截 ConductResearch 调用[" in line for line in lines
    )
    metrics.supervisor_think_only_loops = sum(
        "Supervisor 决定调用工具: ['think_tool']" in line
        or 'Supervisor 决定调用工具: ["think_tool"]' in line
        for line in lines
    )
    metrics.researcher_max_iteration_handoffs = sum(
        '"reason": "max_iterations"' in line or '"reason":"max_iterations"' in line
        for line in lines
    )
    metrics.researcher_low_signal_handoffs = sum(
        '"reason": "low_signal_search_streak"' in line
        or '"reason":"low_signal_search_streak"' in line
        for line in lines
    )
    metrics.global_low_signal_termination_count = sum(
        "连续 2 轮全局低信号研究" in line or "连续 3 轮全局低信号研究" in line
        for line in lines
    )
    delivery_match = re.search(
        r"交付决策完成: mode=([a-z_]+).*?search_failures=(\d+)",
        log_text,
    )
    if delivery_match:
        metrics.delivery_mode_selected = normalize_mode_name(delivery_match.group(1).strip())
        metrics.search_failure_hits = int(delivery_match.group(2))
    reason_match = re.search(
        r'"delivery_decision_reason":\s*"([^"]+)"',
        log_text,
    )
    if reason_match:
        metrics.delivery_decision_reason = reason_match.group(1).strip()
    if not metrics.delivery_decision_reason:
        reason_match = re.search(
            r"delivery_decision_reason['\"]?\s*[:=]\s*['\"]([^'\"]+)['\"]",
            log_text,
        )
        if reason_match:
            metrics.delivery_decision_reason = reason_match.group(1).strip()
    metrics.fast_synthesis_triggered = any(
        "证据综合启用极速模式" in line or "回退极速模式" in line for line in lines
    )
    for line in lines:
        candidate_match = re.search(
            r"搜索结果候选统计:\s*query=.*?raw_hits=(\d+)\s+filtered_hits=(\d+)\s+fallback_used=(True|False|true|false)",
            line,
        )
        if not candidate_match:
            continue
        raw_hits = int(candidate_match.group(1))
        filtered_hits = int(candidate_match.group(2))
        fallback_used = candidate_match.group(3).lower() == "true"
        metrics.search_candidate_log_count += 1
        metrics.search_candidate_raw_hits_total += raw_hits
        metrics.search_candidate_filtered_hits_total += filtered_hits
        if raw_hits == 0:
            metrics.search_candidate_zero_raw_count += 1
        if fallback_used:
            metrics.search_candidate_fallback_count += 1
    origin_match = re.search(
        r"structured_findings_origin['\"]?\s*[:=]\s*['\"]([a-z_]+)['\"]",
        log_text,
    )
    if origin_match:
        metrics.structured_findings_origin = origin_match.group(1).strip()

    for line in lines:
        attempt_match = re.search(
            r"FINAL_REPORT_SECTION_ATTEMPT\s+section=.*?\s+attempt=(\d+)\s+level=([a-z_]+)\s+status=([a-z_]+)",
            line,
        )
        if not attempt_match:
            continue
        attempt_no = int(attempt_match.group(1))
        level = attempt_match.group(2).strip().lower()
        status = attempt_match.group(3).strip().lower()
        if attempt_no > 1:
            metrics.section_retry_count += 1
        if level == "simplified":
            metrics.section_simplified_degrade_count += 1
        if status == "quality_fail":
            metrics.section_quality_fail_count += 1
        if status == "fallback":
            metrics.section_fallback_count += 1

    observed_sections: dict[str, dict[str, Any]] = {}
    for line in lines:
        attempt_match = re.search(
            r"FINAL_REPORT_SECTION_ATTEMPT\s+section=(.*?)\s+attempt=(\d+)\s+level=([a-z_]+)\s+status=([a-z_]+)",
            line,
        )
        if not attempt_match:
            continue
        section_name = attempt_match.group(1).strip()
        status = attempt_match.group(4).strip().lower()
        observed_sections.setdefault(section_name, {"pass": False, "fallback": False})
        if status == "pass":
            observed_sections[section_name]["pass"] = True
        if status == "fallback":
            observed_sections[section_name]["fallback"] = True
    if observed_sections:
        converged = sum(
            1
            for state in observed_sections.values()
            if state.get("pass") and not state.get("fallback")
        )
        metrics.section_convergence_ratio = converged / max(1, len(observed_sections))

    trace_metrics = parse_parallel_researcher_traces(
        log_text,
        trace_task_id=trace_task_id,
    )
    metrics.parallel_researcher_count = int(
        trace_metrics.get("parallel_researcher_count") or 0
    )
    metrics.traceable_researcher_count = int(
        trace_metrics.get("traceable_researcher_count") or 0
    )
    metrics.traced_tool_call_count = int(
        trace_metrics.get("traced_tool_call_count") or 0
    )
    metrics.orphan_tool_event_count = int(
        trace_metrics.get("orphan_tool_event_count") or 0
    )
    metrics.terminal_chain_gap_count = int(
        trace_metrics.get("terminal_chain_gap_count") or 0
    )
    metrics.search_result_trace_count = int(
        trace_metrics.get("search_result_trace_count") or 0
    )
    metrics.search_result_url_total = int(
        trace_metrics.get("search_result_url_total") or 0
    )
    metrics.search_low_signal_result_count = int(
        trace_metrics.get("search_low_signal_result_count") or 0
    )
    metrics.search_analysis_trace_count = int(
        trace_metrics.get("search_analysis_trace_count") or 0
    )
    metrics.observed_trace_task_ids = list(
        trace_metrics.get("observed_trace_task_ids") or []
    )
    metrics.researcher_trace_summaries = list(
        trace_metrics.get("researcher_trace_summaries") or []
    )

    source_match = re.search(
        r"最终报告来源注册表: cleaned=(\d+) citation_candidates=(\d+) fact_sources=(\d+)",
        log_text,
    )
    if source_match:
        metrics.citation_candidates = int(source_match.group(2))
        metrics.fact_sources = int(source_match.group(3))

    coverage_match = re.search(
        r"最终报告证据覆盖率: ratio=([0-9.]+).*?body_reference_count=(\d+)\s+min_body_reference_count=(\d+)",
        log_text,
    )
    if coverage_match:
        metrics.coverage_ratio = float(coverage_match.group(1))
        metrics.body_reference_count = int(coverage_match.group(2))
        metrics.min_body_reference_count = int(coverage_match.group(3))

    drift_topics: list[str] = []
    if metrics.research_brief_excerpt and metrics.conduct_topics:
        for topic in metrics.conduct_topics:
            if _topic_equivalent_to_brief(metrics.research_brief_excerpt, topic):
                continue
            overlap_ratio = _topic_overlap_ratio(metrics.research_brief_excerpt, topic)
            if overlap_ratio < 0.12:
                drift_topics.append(topic)
    metrics.drift_topics = drift_topics[:8]
    metrics.topic_drift_flag = (
        metrics.asks_user_again_flag
        or metrics.research_topic_missing_count > 0
        or bool(metrics.drift_topics)
    )

    return metrics


def parse_report_metrics(report_text: str) -> ReportMetrics:
    metrics = ReportMetrics()
    normalized_text = _normalize_report_text(report_text)
    metrics.title = _extract_first_title(normalized_text)
    metrics.section_count = len(
        re.findall(r"^##\s+\d+\.\s+", normalized_text, flags=re.MULTILINE)
    )
    reference_heading_match = re.search(
        r"^(?:#{2,6}\s+)?(参考资料|参考文献|References|Sources)\s*$",
        normalized_text,
        flags=re.MULTILINE,
    )
    metrics.has_references_section = bool(reference_heading_match)
    metrics.references_section_present = metrics.has_references_section

    references = re.findall(
        r"^(?:<a id=\"ref-\d+\"></a>)?\[(\d+)\]\s+.+$",
        normalized_text,
        flags=re.MULTILINE,
    )
    metrics.reference_count = len(references)

    main_body = normalized_text
    if reference_heading_match:
        main_body = normalized_text[: reference_heading_match.start()]

    metrics.main_body_chars = len(main_body.strip())
    metrics.body_reference_count = len(
        {int(num) for num in re.findall(r"\[(\d+)\]", main_body)}
    )
    metrics.contains_internal_marker = any(
        marker in normalized_text
        for marker in (
            "补充分析",
            "附加说明",
            "围绕对比",
            "围绕当前公开证据",
        )
    )
    metrics.numeric_claim_density = len(
        re.findall(r"\b(?:19|20)\d{2}\b|\b\d+(?:\.\d+)?\s*(?:%|GWh|Wh|kg|kWh|ppm|次)\b", main_body)
    )
    if re.search(r"证据缺口报告|evidence gap", normalized_text, flags=re.IGNORECASE):
        metrics.delivery_mode_detected = "bounded_report"
    elif metrics.main_body_chars >= 4000 and metrics.body_reference_count > 0:
        metrics.delivery_mode_detected = "standard_report"
    metrics.delivery_mode_detected = normalize_mode_name(metrics.delivery_mode_detected)
    metrics.bounded_report_boundary_ok = (
        metrics.delivery_mode_detected != "bounded_report"
        or metrics.numeric_claim_density < 4
    )

    return metrics


def _score_process(log_metrics: LogMetrics) -> tuple[int, list[str], list[str]]:
    score = 20
    reasons: list[str] = []
    notes: list[str] = []

    if log_metrics.topic_drift_flag:
        score -= 12
        reasons.append("research_topic_drift")
        notes.append("流程在失败后未守住原始研究目标。")
        if log_metrics.drift_topics:
            notes.append(f"疑似漂移子任务: {log_metrics.drift_topics[:2]}")

    if log_metrics.research_topic_missing_count > 0:
        score -= 6
        reasons.append("conduct_research_schema_mismatch")
        notes.append("ConductResearch 参数与执行端 schema 不一致。")

    if log_metrics.conduct_research_blocked_count >= 2:
        score -= 6
        notes.append("Supervisor 大量拦截 ConductResearch 子任务，规划守门可能过严。")

    if log_metrics.supervisor_no_toolcall_retries >= 2:
        score -= 4
        notes.append("Supervisor 多次未返回合法 tool_calls。")

    if log_metrics.supervisor_pseudo_toolcall_responses > 0:
        score -= 4
        notes.append("Supervisor 出现伪 tool-call 文本回复，结构化规划退化。")

    if log_metrics.supervisor_think_only_loops >= 2:
        score -= 4
        notes.append("Supervisor 连续只调用 think_tool，存在规划空转。")
    if not log_metrics.delivery_mode_selected:
        score -= 2
        notes.append("日志中未观测到显式 delivery_decision 结果。")

    return max(score, 0), reasons, notes


def _score_research(log_metrics: LogMetrics) -> tuple[int, list[str]]:
    score = 20
    notes: list[str] = []

    if log_metrics.research_topic_missing_count > 0:
        score -= 10
    if log_metrics.tool_validation_error_count > 0:
        score -= 4
        notes.append("搜索工具存在参数退化后的 schema 错误。")
    if log_metrics.fact_sources <= 0:
        score -= 8
    elif log_metrics.fact_sources < 4:
        score -= 4
        notes.append("有效 fact source 偏少，研究资产不够扎实。")

    if log_metrics.researcher_max_iteration_handoffs > 0:
        score -= 3
        notes.append("researcher 存在靠最大迭代数收尾的空转链路。")
    if log_metrics.researcher_low_signal_handoffs > 0:
        notes.append("researcher 已触发低信号检索止损。")
    if log_metrics.global_low_signal_termination_count > 0:
        notes.append("系统已触发全局低信号提前收口。")
    if log_metrics.fast_synthesis_triggered:
        notes.append("evidence_synthesis 已触发 fast mode。")

    return max(score, 0), notes


def _score_reliability(
    log_metrics: LogMetrics,
    report_metrics: ReportMetrics,
) -> tuple[int, list[str], list[str]]:
    score = 25
    reasons: list[str] = []
    notes: list[str] = []

    if log_metrics.citation_candidates < 2:
        score -= 10
        reasons.append("insufficient_references")
        notes.append("可用引用条目少于 2 条。")

    if 0 < log_metrics.coverage_ratio < 0.35:
        score -= 8
        notes.append("证据覆盖率低于 0.35。")
    elif log_metrics.coverage_ratio == 0 and not log_metrics.evidence_gap_mode:
        score -= 12
        reasons.append("zero_coverage_without_gap_mode")

    unsupported_deterministic = (
        log_metrics.citation_candidates < 2
        and report_metrics.main_body_chars >= 150
        and report_metrics.numeric_claim_density >= 6
    )
    if unsupported_deterministic:
        score -= 12
        reasons.append("unsupported_deterministic_claims")
        notes.append("低证据状态下仍输出大量数值化断言。")

    if report_metrics.body_reference_count == 0 and report_metrics.main_body_chars >= 4000:
        score -= 8
        reasons.append("no_body_references")
    if log_metrics.weak_section_grounding_fallback_count > 0:
        score -= min(6, log_metrics.weak_section_grounding_fallback_count * 2)
        notes.append("存在章节因锚定偏弱而回退为确定性证据稿。")
    if log_metrics.summary_section_fallback_count > 0:
        score -= 3
        notes.append("执行摘要发生章节级确定性回退，报告开头质量受损。")
    if (
        log_metrics.delivery_mode_selected == "bounded_report"
        and not report_metrics.bounded_report_boundary_ok
    ):
        score -= 8
        reasons.append("bounded_report_boundary_violation")
        notes.append("bounded_report 仍然包含过多强数值断言。")

    return max(score, 0), reasons, notes


def _score_deliverability(report_metrics: ReportMetrics) -> tuple[int, list[str], list[str]]:
    score = 20
    reasons: list[str] = []
    notes: list[str] = []

    if not report_metrics.title:
        score -= 4
        reasons.append("missing_title")
    if report_metrics.section_count < 5:
        score -= 5
        notes.append("章节数量偏少。")
    if not report_metrics.has_references_section:
        score -= 4
        reasons.append("missing_references_section")
    if report_metrics.reference_count <= 0:
        score -= 4
        reasons.append("empty_references")
    if report_metrics.main_body_chars < 12000:
        score -= 4
        notes.append("正文长度未达到基础可交付线。")
    if report_metrics.contains_internal_marker:
        score -= 4
        reasons.append("internal_report_tone")
    if (
        report_metrics.delivery_mode_detected == "bounded_report"
        and not report_metrics.bounded_report_boundary_ok
    ):
        score -= 2

    return max(score, 0), reasons, notes


def _score_stability(log_metrics: LogMetrics) -> tuple[int, list[str]]:
    score = 15
    notes: list[str] = []

    elapsed = log_metrics.elapsed_minutes
    if elapsed > 45:
        score -= 8
    elif elapsed > 30:
        score -= 5
    elif elapsed > 20:
        score -= 2

    if log_metrics.supervisor_timeout_count > 0:
        score -= 4
        notes.append("Supervisor 出现超时。")
    if log_metrics.review_timeout_count > 0:
        score -= 2
        notes.append("审查阶段出现超时。")
    if log_metrics.compression_timeout_count > 0:
        score -= 2
        notes.append("压缩阶段出现超时。")
    if log_metrics.duplicate_report_flag:
        score -= 4
        notes.append("同一任务疑似重复生成报告。")
    if log_metrics.section_fallback_count > 0:
        score -= min(4, log_metrics.section_fallback_count)
        notes.append("章节生成存在 fallback，稳定性有损。")
    if log_metrics.section_retry_count >= 4:
        score -= 2
        notes.append("章节重试次数偏高。")
    if log_metrics.section_convergence_ratio < 0.7:
        score -= 2
        notes.append("章节收敛率偏低。")
    if log_metrics.evidence_gap_mode:
        notes.append("本次运行进入了证据缺口降级模式。")

    return max(score, 0), notes


def evaluate_benchmark(
    log_metrics: LogMetrics,
    report_metrics: ReportMetrics,
    task_id: str = "",
    task_class: str = "",
    topic: str = "",
) -> BenchmarkResult:
    process_score, process_reasons, process_notes = _score_process(log_metrics)
    research_score, research_notes = _score_research(log_metrics)
    reliability_score, reliability_reasons, reliability_notes = _score_reliability(
        log_metrics,
        report_metrics,
    )
    deliverability_score, deliverability_reasons, deliverability_notes = _score_deliverability(
        report_metrics
    )
    stability_score, stability_notes = _score_stability(log_metrics)

    trace_notes: list[str] = []
    if log_metrics.parallel_researcher_count > 1:
        trace_notes.append(
            "日志中存在并行 researcher 执行；已通过结构化 trace 重建子链路。"
        )
    if log_metrics.orphan_tool_event_count > 0:
        trace_notes.append(
            f"发现 {log_metrics.orphan_tool_event_count} 条孤立 tool-call trace，日志链路存在缺口。"
        )
    if log_metrics.terminal_chain_gap_count > 0:
        trace_notes.append(
            f"发现 {log_metrics.terminal_chain_gap_count} 条 researcher 链路缺少完成事件。"
        )
    if len(log_metrics.observed_trace_task_ids) > 1:
        trace_notes.append(
            f"当前日志包含 {len(log_metrics.observed_trace_task_ids)} 个 task trace；如需单任务分析，应按 task_id 过滤。"
        )
    if log_metrics.search_result_trace_count > 0:
        trace_notes.append(
            f"已观测到 {log_metrics.search_result_trace_count} 条搜索结果 trace，累计 URL 数 {log_metrics.search_result_url_total}。"
        )
    if log_metrics.search_analysis_trace_count > 0:
        trace_notes.append(
            f"已观测到 {log_metrics.search_analysis_trace_count} 条搜索结果分析 trace，可回看 researcher 如何基于搜索结果决定继续、审查或压缩。"
        )
    if log_metrics.search_candidate_log_count > 0:
        trace_notes.append(
            f"已观测到 {log_metrics.search_candidate_log_count} 条搜索候选统计日志，raw_hits 总计 {log_metrics.search_candidate_raw_hits_total}，filtered_hits 总计 {log_metrics.search_candidate_filtered_hits_total}。"
        )
    if log_metrics.section_retry_count > 0:
        trace_notes.append(
            f"章节级重试次数 {log_metrics.section_retry_count}，收敛率 {log_metrics.section_convergence_ratio:.2f}。"
        )

    hard_fail_reasons = []
    for reason in (
        process_reasons
        + reliability_reasons
        + deliverability_reasons
    ):
        if reason not in hard_fail_reasons:
            hard_fail_reasons.append(reason)

    result = BenchmarkResult(
        task_id=task_id,
        task_class=task_class,
        topic=topic or report_metrics.title,
        scores={
            "process_correctness": process_score,
            "research_effectiveness": research_score,
            "report_reliability": reliability_score,
            "deliverability": deliverability_score,
            "stability_latency": stability_score,
            "total": process_score
            + research_score
            + reliability_score
            + deliverability_score
            + stability_score,
        },
        hard_fail=bool(hard_fail_reasons),
        hard_fail_reasons=hard_fail_reasons,
        key_metrics={
            "elapsed_minutes": log_metrics.elapsed_minutes,
            "citation_candidates": log_metrics.citation_candidates,
            "fact_sources": log_metrics.fact_sources,
            "coverage_ratio": log_metrics.coverage_ratio,
            "body_reference_count": max(
                log_metrics.body_reference_count,
                report_metrics.body_reference_count,
            ),
            "main_body_chars": report_metrics.main_body_chars,
            "section_count": report_metrics.section_count,
            "reference_count": report_metrics.reference_count,
            "conduct_research_blocked_count": log_metrics.conduct_research_blocked_count,
            "supervisor_pseudo_toolcall_responses": log_metrics.supervisor_pseudo_toolcall_responses,
            "supervisor_think_only_loops": log_metrics.supervisor_think_only_loops,
            "researcher_max_iteration_handoffs": log_metrics.researcher_max_iteration_handoffs,
            "researcher_low_signal_handoffs": log_metrics.researcher_low_signal_handoffs,
            "global_low_signal_termination_count": log_metrics.global_low_signal_termination_count,
            "parallel_researcher_count": log_metrics.parallel_researcher_count,
            "traceable_researcher_count": log_metrics.traceable_researcher_count,
            "traced_tool_call_count": log_metrics.traced_tool_call_count,
            "terminal_chain_gap_count": log_metrics.terminal_chain_gap_count,
            "trace_task_count": len(log_metrics.observed_trace_task_ids),
            "search_result_trace_count": log_metrics.search_result_trace_count,
            "search_result_url_total": log_metrics.search_result_url_total,
            "search_low_signal_result_count": log_metrics.search_low_signal_result_count,
            "search_analysis_trace_count": log_metrics.search_analysis_trace_count,
            "search_candidate_log_count": log_metrics.search_candidate_log_count,
            "search_candidate_raw_hits_total": log_metrics.search_candidate_raw_hits_total,
            "search_candidate_filtered_hits_total": log_metrics.search_candidate_filtered_hits_total,
            "search_candidate_zero_raw_count": log_metrics.search_candidate_zero_raw_count,
            "search_candidate_fallback_count": log_metrics.search_candidate_fallback_count,
            "section_retry_count": log_metrics.section_retry_count,
            "section_simplified_degrade_count": log_metrics.section_simplified_degrade_count,
            "section_quality_fail_count": log_metrics.section_quality_fail_count,
            "section_fallback_count": log_metrics.section_fallback_count,
            "section_convergence_ratio": log_metrics.section_convergence_ratio,
            "delivery_mode": log_metrics.delivery_mode_selected or report_metrics.delivery_mode_detected,
            "completion_without_error": log_metrics.error_count == 0,
            "structured_findings_origin": log_metrics.structured_findings_origin,
            "search_failure_hits": log_metrics.search_failure_hits,
        },
        notes=process_notes
        + research_notes
        + reliability_notes
        + deliverability_notes
        + stability_notes
        + trace_notes,
        log_metrics=asdict(log_metrics),
        report_metrics=asdict(report_metrics),
    )
    return result


def evaluate_files(
    log_path: str,
    report_path: str,
    task_id: str = "",
    task_class: str = "",
    topic: str = "",
    trace_task_id: str = "",
) -> BenchmarkResult:
    log_text = Path(log_path).read_text(encoding="utf-8")
    report_text = Path(report_path).read_text(encoding="utf-8")
    log_metrics = parse_log_metrics(log_text, trace_task_id=trace_task_id)
    report_metrics = parse_report_metrics(report_text)
    return evaluate_benchmark(
        log_metrics,
        report_metrics,
        task_id=task_id,
        task_class=task_class,
        topic=topic,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a Deep Research benchmark run.")
    parser.add_argument("--log", required=True, help="Path to log file")
    parser.add_argument("--report", required=True, help="Path to report file")
    parser.add_argument("--task-id", default="", help="Benchmark task identifier")
    parser.add_argument("--task-class", default="", help="Benchmark task class")
    parser.add_argument("--topic", default="", help="Optional topic override")
    parser.add_argument(
        "--trace-task-id",
        default="",
        help="Optional runtime task id used to filter structured trace lines in shared logs",
    )
    parser.add_argument(
        "--format",
        choices=("json", "summary"),
        default="json",
        help="Output format",
    )
    parser.add_argument("--output", default="", help="Optional output JSON path")
    args = parser.parse_args()

    result = evaluate_files(
        log_path=args.log,
        report_path=args.report,
        task_id=args.task_id,
        task_class=args.task_class,
        topic=args.topic,
        trace_task_id=args.trace_task_id,
    )
    payload = asdict(result)
    if args.output:
        Path(args.output).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    if args.format == "summary":
        print(
            f"{result.task_id or '-'} | total={result.scores['total']} | "
            f"hard_fail={result.hard_fail} | reasons={','.join(result.hard_fail_reasons) or '-'}"
        )
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
