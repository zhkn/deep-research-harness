"""Report contract helpers."""

import json
import re
from typing import Any, Optional


def strip_section_title_numbering(value: str) -> str:
    """Strip heading markers and leading chapter numbering.

    去掉标题层级标记与前置章节编号，便于做章节语义匹配。
    """
    text = str(value or "").strip()
    if not text:
        return ""
    text = re.sub(r"^#{1,6}\s+", "", text)
    text = re.sub(r'(?i)<a\s+id="section-[^"]+"\s*></a>', "", text).strip()
    text = re.sub(r"^\s*\d+[\.\-、:：\)\]\s]+", "", text).strip()
    return text


def _extract_json_object_from_index(
    text: str, start_idx: int
) -> tuple[Optional[str], Optional[int]]:
    """从指定位置开始提取完整 JSON 对象。

    Extract a complete JSON object from a start index.
    """
    if start_idx < 0:
        return None, None
    brace_start = text.find("{", start_idx)
    if brace_start == -1:
        return None, None

    stack = []
    for idx in range(brace_start, len(text)):
        char = text[idx]
        if char in "{[":
            stack.append(char)
        elif char == "}" and stack and stack[-1] == "{":
            stack.pop()
            if not stack:
                return text[brace_start : idx + 1], idx + 1
        elif char == "]" and stack and stack[-1] == "[":
            stack.pop()
            if not stack:
                return text[brace_start : idx + 1], idx + 1
    return None, None


def extract_json_object_from_text(text: str) -> Optional[str]:
    """从原始文本中提取 JSON 对象。

    Extract a JSON object from raw text.
    """
    if not text or not isinstance(text, str):
        return None

    cleaned = re.sub(r"^\s*```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```\s*$", "", cleaned).strip()
    if cleaned and cleaned[0] in "{[":
        try:
            json.loads(cleaned)
            return cleaned
        except json.JSONDecodeError:
            pass

    json_str, _ = _extract_json_object_from_index(cleaned or text, 0)
    if not json_str:
        return None
    try:
        json.loads(json_str)
        return json_str
    except json.JSONDecodeError:
        return None


def normalize_report_section_key(value: str) -> str:
    """规范化章节键，便于做模糊匹配。

    Normalize section keys for fuzzy matching.
    """
    normalized = re.sub(
        r"\s+",
        "",
        strip_section_title_numbering(str(value or "")).lower(),
    )
    return re.sub(r"[^\w\u4e00-\u9fff]+", "", normalized)


def contains_chinese_text(value: str) -> bool:
    """Check whether text contains Chinese characters."""
    return bool(re.search(r"[\u4e00-\u9fff]", str(value or "")))


def should_retry_with_monolithic_report(
    used_parallel_report: bool,
    hard_evidence_gap: bool,
    coverage_total: int,
    coverage_ratio: float,
    parallel_acceptance_ratio: float,
    body_reference_count: int,
    minimum_body_references: int,
    reference_line_count: int,
    fact_source_count: int,
) -> bool:
    """Retry weak parallel output with one monolithic write when evidence is available."""
    if not used_parallel_report or hard_evidence_gap or coverage_total <= 0:
        return False
    evidence_rich = reference_line_count >= 3 and fact_source_count >= 3
    if not evidence_rich:
        return False
    weak_grounding = coverage_ratio < parallel_acceptance_ratio
    severe_reference_gap = body_reference_count <= max(1, minimum_body_references // 2)
    coverage_still_soft = coverage_ratio < max(0.55, parallel_acceptance_ratio + 0.2)
    weak_references = severe_reference_gap and coverage_still_soft
    return weak_grounding or weak_references


def compute_parallel_acceptance_ratio(coverage_threshold: float) -> float:
    """Compute the lower acceptance ratio for weak parallel report retries."""
    return min(0.35, max(0.25, float(coverage_threshold or 0) * 0.45))


def should_allow_monolithic_report_repair(report_contract: dict[str, Any]) -> bool:
    """Return whether weak parallel output may be replaced by a full monolithic draft."""
    return not bool((report_contract or {}).get("compact_answer"))


def should_run_monolithic_report_repair(
    *,
    report_contract: dict[str, Any],
    used_parallel_report: bool,
    hard_evidence_gap: bool,
    coverage_total: int,
    coverage_ratio: float,
    coverage_threshold: float,
    body_reference_count: int,
    minimum_body_references: int,
    reference_line_count: int,
    fact_source_count: int,
) -> bool:
    """Return whether weak parallel output should be retried with monolithic writing."""
    if not should_allow_monolithic_report_repair(report_contract):
        return False
    return should_retry_with_monolithic_report(
        used_parallel_report=used_parallel_report,
        hard_evidence_gap=hard_evidence_gap,
        coverage_total=coverage_total,
        coverage_ratio=coverage_ratio,
        parallel_acceptance_ratio=compute_parallel_acceptance_ratio(coverage_threshold),
        body_reference_count=body_reference_count,
        minimum_body_references=minimum_body_references,
        reference_line_count=reference_line_count,
        fact_source_count=fact_source_count,
    )


def should_accept_monolithic_repair(
    *,
    current_body_reference_count: int,
    current_coverage_ratio: float,
    candidate_body_reference_count: int,
    candidate_coverage_ratio: float,
) -> bool:
    """Return whether a monolithic repair improves grounding enough to replace output."""
    return (
        int(candidate_body_reference_count or 0)
        > int(current_body_reference_count or 0)
        or float(candidate_coverage_ratio or 0) > float(current_coverage_ratio or 0)
    )


def should_enter_evidence_gap_mode(
    reference_line_count: int,
    fact_source_count: int,
    evidence_cluster_count: int,
    section_pack_count: int,
    observed_external_url_count: int,
    search_failure_hits: int,
    structured_findings_text: str = "",
    evidence_summary_text: str = "",
) -> bool:
    """Decide whether final report must switch to evidence-gap mode."""
    has_structured_evidence = bool(str(structured_findings_text or "").strip())
    has_evidence_summary = bool(str(evidence_summary_text or "").strip())
    no_grounded_evidence = (
        reference_line_count <= 0
        and fact_source_count <= 0
        and evidence_cluster_count <= 0
        and section_pack_count <= 0
    )
    if no_grounded_evidence:
        return True

    # Raw URLs in prompts or failed search traces are not enough; when the source
    # registry cannot form a usable reference list, the report should degrade
    # early instead of writing a long deterministic draft from thin evidence.
    if reference_line_count <= 0:
        if fact_source_count <= 1:
            return True
        if search_failure_hits >= 2 and (
            evidence_cluster_count <= 0
            or section_pack_count <= 0
            or (not has_structured_evidence and not has_evidence_summary)
        ):
            return True

    if reference_line_count < 2 and (
        observed_external_url_count < 4
        or fact_source_count < 3
        or evidence_cluster_count < 2
        or section_pack_count < 2
    ):
        return True

    return (
        reference_line_count <= 0
        and fact_source_count <= 0
        and not has_structured_evidence
        and not has_evidence_summary
        and observed_external_url_count <= 0
        and search_failure_hits >= 2
    )


def build_fallback_report_title(research_brief: str) -> str:
    """Build a concise deliverable title from a raw research brief."""
    raw = str(research_brief or "").strip()
    if not raw:
        return "深度研究报告"

    first_line = _extract_title_source_line(raw)
    year_match = re.search(r"(20\d{2})\s*[–-]\s*(20\d{2})", first_line)
    year_suffix = (
        f"（{year_match.group(1)}-{year_match.group(2)}）"
        if year_match
        else ""
    )

    candidate = ""
    if re.match(r"^(我需要|请|请你|麻烦你|帮我|调研|研究|分析|希望你|需要你)", first_line):
        relation_match = re.search(
            r"^(?:我需要|请|请你|麻烦你|帮我|调研|研究|分析|希望你|需要你)?\s*(?:对|关于)(.+)$",
            first_line,
        )
        if relation_match:
            candidate = str(relation_match.group(1) or "").strip()
    if not candidate:
        relation_match = re.search(r"(?:^|[，,\s])对(?!未明确部分)(.+)$", first_line)
        if relation_match:
            candidate = str(relation_match.group(1) or "").strip()
    if not candidate:
        candidate = re.sub(
            r"^(我需要|请|请你|麻烦你|帮我|调研|研究|分析|希望你|需要你)\s*",
            "",
            first_line,
        ).strip()
    if not candidate and "对" in first_line:
        candidate = first_line.split("对", 1)[-1].strip()
    candidate = re.sub(r"[（(].*?[）)]", "", candidate).strip()
    candidate = re.split(r"[，。:：;；?？!！]", candidate)[0].strip()
    candidate = re.sub(r"^(在\s*20\d{2}.*?时间窗口内[,，]?)", "", candidate).strip()
    candidate = re.sub(r"^(针对|围绕|关于)\s*", "", candidate).strip()
    candidate = re.sub(r"^(一份|一个|一套|一张|一版)\s*", "", candidate).strip()
    candidate = re.sub(
        r"(并?对未明确部分请标注为.*|若未明确.*|报告语言为.*|并保留.*|并给出.*)$",
        "",
        candidate,
    ).strip()
    candidate = re.sub(
        r"(做系统分析|做详细分析|展开分析|进行分析|进行研究|做研究|研究一下|调研一下|详细分析)$",
        "",
        candidate,
    ).strip()
    candidate = re.sub(r"\s+", " ", candidate)
    candidate = re.sub(r"^[\{\[\(<\"'“”]+", "", candidate).strip()
    candidate = re.sub(r"[\}\]\)>\"'“”]+$", "", candidate).strip()
    candidate = candidate.strip("“”\"'`~!@#$%^&*+=|\\/:;,.?？！，。；：")
    candidate = re.sub(r"\s+", " ", candidate).strip()
    if re.match(r"^(于?未明确部分|开放式|官方链接|原始出处)", candidate):
        candidate = re.sub(
            r"^(我需要|请|请你|麻烦你|帮我|调研|研究|分析|希望你|需要你)\s*",
            "",
            first_line,
        ).strip()
        candidate = re.sub(r"[（(].*?[）)]", "", candidate).strip()
        candidate = re.split(r"[，。:：;；?？!！]", candidate)[0].strip()
        candidate = re.sub(
            r"(并?对未明确部分请标注为.*|若未明确.*|报告语言为.*|并保留.*|并给出.*)$",
            "",
            candidate,
        ).strip()
        candidate = re.sub(r"^(一份|一个|一套|一张|一版)\s*", "", candidate).strip()
        candidate = candidate.strip("“”\"'`~!@#$%^&*+=|\\/:;,.?？！，。；：")
        candidate = re.sub(r"\s+", " ", candidate).strip()

    if contains_chinese_text(first_line):
        topic = re.sub(r"(研究报告|分析报告|报告)$", "", candidate or "深度研究").strip()
        topic = (topic or "深度研究")[:28].rstrip("，。、；： ")
        title = f"{topic}研究报告"
        if year_suffix and year_suffix not in title:
            title += year_suffix
        return title

    topic = re.sub(
        r"(?i)\b(research report|analysis report|report)\b\s*$",
        "",
        candidate or "Deep",
    ).strip()
    topic = (topic or "Deep")[:48].rstrip(" ,.:;")
    title = f"{topic} Research Report"
    if year_suffix:
        title += f" {year_suffix}"
    return title


def _extract_title_source_line(raw_brief: str) -> str:
    """Prefer user-facing topic fields over internal brief labels."""
    lines = [line.strip() for line in str(raw_brief or "").splitlines() if line.strip()]
    for label in ("用户原始请求", "研究对象", "目标问题"):
        for line in lines:
            match = re.match(rf"^{label}\s*[:：]\s*(.+)$", line)
            if match and str(match.group(1) or "").strip():
                return str(match.group(1)).strip()
    return lines[0].strip() if lines else ""


def is_concise_answer_request(research_brief: str) -> bool:
    """Detect tasks that ask for a short answer rather than a full default report."""
    source = _extract_title_source_line(research_brief)
    if not source:
        source = str(research_brief or "")
    lowered = source.lower()
    concise_markers = (
        "两句话",
        "一句话",
        "三句话",
        "简要",
        "极简",
        "概括",
        "总结",
        "bullet",
        "briefly",
        "short answer",
        "in one sentence",
        "in two sentences",
    )
    return any(marker in lowered for marker in concise_markers)


def build_concise_answer_title(research_brief: str) -> str:
    """Build a direct title for short-answer tasks without adding report framing."""
    candidate = _extract_title_source_line(research_brief) or str(research_brief or "")
    candidate = re.sub(r"\s+", " ", candidate).strip()
    candidate = re.sub(r"^(请|请你|帮我|麻烦你|我需要)\s*", "", candidate).strip()
    candidate = candidate.strip("“”\"'`~!@#$%^&*+=|\\/:;,.?？！，。；：")
    if not candidate:
        return "简要答案"
    if contains_chinese_text(candidate):
        return candidate[:42].rstrip("，。、；： ")
    return candidate[:72].rstrip(" ,.:;")


def report_contract_looks_misaligned(
    research_brief: str,
    contract: dict[str, Any],
) -> bool:
    """Detect report contracts that impose an unrelated default template."""
    if not is_concise_answer_request(research_brief):
        return False
    sections = contract.get("sections") if isinstance(contract, dict) else []
    if not isinstance(sections, list):
        return False
    joined_titles = " ".join(
        str(section.get("title") or "")
        for section in sections
        if isinstance(section, dict)
    )
    bad_markers = (
        "商业化",
        "产业化",
        "竞争格局",
        "领先参与者",
        "量产",
        "Commercialization",
        "Competitive Landscape",
        "Leading Players",
    )
    return any(marker.lower() in joined_titles.lower() for marker in bad_markers)


def match_report_section_keys(
    requested_keys: list[str],
    available_keys: list[str],
    section_title: str = "",
    section_purpose: str = "",
    max_matches: int = 3,
) -> list[str]:
    """根据请求键与章节语义匹配最相关的证据包键。

    Match requested keys and section semantics to available evidence-pack keys.
    """
    if not available_keys:
        return []

    available_index = {
        key: normalize_report_section_key(key) for key in available_keys if str(key).strip()
    }
    token_candidates = [
        str(item or "").strip()
        for item in [*requested_keys, section_title, section_purpose]
        if str(item or "").strip()
    ]
    normalized_candidates = [
        normalize_report_section_key(item) for item in token_candidates if item
    ]
    keyword_candidates = []
    for item in token_candidates:
        keyword_candidates.extend(
            [
                normalize_report_section_key(token)
                for token in re.split(r"[^\w\u4e00-\u9fff]+", item)
                if len(token.strip()) >= 2
            ]
        )
    substring_candidates = []
    for candidate in normalized_candidates:
        if len(candidate) >= 2:
            substring_candidates.extend(
                candidate[idx : idx + 2] for idx in range(len(candidate) - 1)
            )

    scored: list[tuple[int, str]] = []
    for original_key, normalized_key in available_index.items():
        score = 0
        for candidate in normalized_candidates:
            if not candidate:
                continue
            if candidate == normalized_key:
                score = max(score, 100 + len(candidate))
            elif candidate in normalized_key:
                score = max(score, 70 + len(candidate))
            elif normalized_key in candidate:
                score = max(score, 60 + len(normalized_key))
        for token in keyword_candidates:
            if token and token in normalized_key:
                score += min(len(token), 8)
        for token in substring_candidates:
            if token and token in normalized_key:
                score += 2
        if score > 0:
            scored.append((score, original_key))

    scored.sort(key=lambda item: (-item[0], available_keys.index(item[1])))
    matched = []
    for _, key in scored:
        if key not in matched:
            matched.append(key)
        if len(matched) >= max_matches:
            break
    return matched


def rebalance_report_section_targets(
    sections: list[dict[str, Any]],
    target_min_chars: int,
) -> list[dict[str, Any]]:
    """为各章节分配更稳定的目标字数。

    Rebalance target character budgets across sections.
    """
    if not sections:
        return sections

    total_target = max(target_min_chars, max(len(sections) * 1400, 8000))
    weighted_sections: list[tuple[dict[str, Any], float]] = []
    for idx, section in enumerate(sections):
        mode = str(section.get("write_mode", "") or "").lower()
        if idx == 0 or mode == "summary":
            weight = 1.2
        elif idx == len(sections) - 1 or mode == "conclusion":
            weight = 1.3
        else:
            weight = 1.7
        weighted_sections.append((section, weight))

    total_weight = sum(weight for _, weight in weighted_sections) or 1.0
    for section, weight in weighted_sections:
        requested_target = int(section.get("target_chars") or 0)
        balanced_target = int(total_target * weight / total_weight)
        section["target_chars"] = max(requested_target, balanced_target, 1200)
    return sections


def build_fallback_report_contract(
    research_brief: str,
    available_keys: list[str],
    target_min_chars: int,
) -> dict[str, Any]:
    """在计划模型失败时生成一个可用的默认报告契约。

    Build a usable fallback report contract when planning fails.
    """
    chinese = contains_chinese_text(research_brief)
    if is_concise_answer_request(research_brief):
        if chinese:
            compact_sections = [
                {
                    "title": "1. 简要答案",
                    "purpose": "直接给出用户请求的简短答案。",
                    "target_chars": 420,
                    "write_mode": "summary",
                    "evidence_keys": match_report_section_keys(
                        ["关键影响因素", "驱动因素", "现状与关键事实"],
                        available_keys,
                        section_title="简要答案",
                        section_purpose="直接答案",
                        max_matches=2,
                    ),
                    "must_cover": ["直接回答", "核心因素"],
                    "avoid_overlap_with": [],
                },
                {
                    "title": "2. 公开来源依据",
                    "purpose": "列出支撑回答的公开来源、引用口径与可验证边界。",
                    "target_chars": 460,
                    "write_mode": "parallel",
                    "evidence_keys": match_report_section_keys(
                        ["公开来源", "引用", "证据"],
                        available_keys,
                        section_title="公开来源依据",
                        section_purpose="来源依据",
                        max_matches=2,
                    ),
                    "must_cover": ["公开来源", "引用口径", "证据边界"],
                    "avoid_overlap_with": ["1. 简要答案"],
                },
                {
                    "title": "3. 适用边界与不确定性",
                    "purpose": "说明该简短回答不能覆盖的条件、时点与证据缺口。",
                    "target_chars": 360,
                    "write_mode": "conclusion",
                    "evidence_keys": match_report_section_keys(
                        ["风险与不确定性", "边界", "证据缺口"],
                        available_keys,
                        section_title="适用边界与不确定性",
                        section_purpose="边界",
                        max_matches=2,
                    ),
                    "must_cover": ["适用边界", "不确定性"],
                    "avoid_overlap_with": ["1. 简要答案", "2. 公开来源依据"],
                },
            ]
        else:
            compact_sections = [
                {
                    "title": "1. Direct Answer",
                    "purpose": "Give the concise answer requested by the user.",
                    "target_chars": 420,
                    "write_mode": "summary",
                    "evidence_keys": match_report_section_keys(
                        ["key factors", "drivers", "facts"],
                        available_keys,
                        section_title="Direct Answer",
                        section_purpose="direct answer",
                        max_matches=2,
                    ),
                    "must_cover": ["direct answer", "key factors"],
                    "avoid_overlap_with": [],
                },
                {
                    "title": "2. Public Source Basis",
                    "purpose": "Summarize the source basis and verification boundary.",
                    "target_chars": 460,
                    "write_mode": "parallel",
                    "evidence_keys": match_report_section_keys(
                        ["public source", "citation", "evidence"],
                        available_keys,
                        section_title="Public Source Basis",
                        section_purpose="source basis",
                        max_matches=2,
                    ),
                    "must_cover": ["public source", "citation basis", "evidence boundary"],
                    "avoid_overlap_with": ["1. Direct Answer"],
                },
                {
                    "title": "3. Boundaries and Uncertainty",
                    "purpose": "State limits, timing caveats, and evidence gaps.",
                    "target_chars": 360,
                    "write_mode": "conclusion",
                    "evidence_keys": match_report_section_keys(
                        ["risk", "uncertainty", "gap"],
                        available_keys,
                        section_title="Boundaries and Uncertainty",
                        section_purpose="boundary",
                        max_matches=2,
                    ),
                    "must_cover": ["boundary", "uncertainty"],
                    "avoid_overlap_with": ["1. Direct Answer", "2. Public Source Basis"],
                },
            ]
        return {
            "title": build_concise_answer_title(research_brief),
            "sections": compact_sections,
            "compact_answer": True,
            "target_min_chars": 1200,
            "section_min_chars": 120,
            "section_max_attempts": 1,
            "allow_length_expansion": False,
        }
    elif chinese:
        canonical_sections = [
            ("现状与关键事实", "梳理当前公开可验证的事实、信息缺口与观察边界。"),
            ("商业化时间判断", "判断落地时间窗口、前置条件与可能顺延因素。"),
            ("领先参与者与竞争格局", "比较关键参与者的路线、节奏、优势与约束。"),
            ("风险与不确定性", "总结反证、争议点、失效条件与监测信号。"),
        ]
        summary_title = "1. 执行摘要"
        conclusion_title = "结论与建议"
        summary_purpose = "概括最重要的判断、证据基础、时间窗口与边界条件。"
        conclusion_purpose = "在综合主体章节后收束结论，并给出适用条件、优先级和预期影响。"
        summary_must_cover = ["核心判断", "时间窗口", "主要支撑证据", "边界条件"]
        body_must_cover = ["事实基础", "机制或因果", "权衡或限制条件"]
        conclusion_must_cover = ["结论收束", "风险边界", "建议优先级", "预期影响"]
    else:
        canonical_sections = [
            ("Current State and Key Facts", "Summarize validated facts, key gaps, and evidence boundaries."),
            ("Commercialization Timing", "Estimate the landing window, gating conditions, and delay triggers."),
            ("Leading Players and Competitive Landscape", "Compare the main participants, routes, strengths, and constraints."),
            ("Risks and Uncertainties", "Cover counter-evidence, disputes, failure conditions, and monitoring signals."),
        ]
        summary_title = "1. Executive Summary"
        conclusion_title = "Conclusions and Recommendations"
        summary_purpose = "Summarize the most important judgments, evidence basis, timing window, and boundary conditions."
        conclusion_purpose = "Close the report after the core chapters and provide applicability, priority, and expected impact."
        summary_must_cover = ["core judgment", "timing window", "supporting evidence", "boundary conditions"]
        body_must_cover = ["factual basis", "mechanism or causality", "trade-offs or constraints"]
        conclusion_must_cover = ["conclusion", "risk boundary", "priority", "expected impact"]

    sections = [
        {
            "title": summary_title,
            "purpose": summary_purpose,
            "target_chars": 1800,
            "write_mode": "summary",
            "evidence_keys": match_report_section_keys(
                [canonical_sections[0][0], canonical_sections[1][0]],
                available_keys,
                section_title=canonical_sections[0][0],
                section_purpose=canonical_sections[1][0],
                max_matches=2,
            ),
            "must_cover": summary_must_cover,
            "avoid_overlap_with": [],
        }
    ]
    for idx, (title, purpose) in enumerate(canonical_sections, start=2):
        sections.append(
            {
                "title": f"{idx}. {title}",
                "purpose": purpose,
                "target_chars": 2200,
                "write_mode": "parallel",
                "evidence_keys": match_report_section_keys(
                    [title],
                    available_keys,
                    section_title=title,
                    section_purpose=purpose,
                ),
                "must_cover": body_must_cover,
                "avoid_overlap_with": [summary_title, f"{len(canonical_sections) + 2}. {conclusion_title}"],
            }
        )
    sections.append(
        {
            "title": f"{len(sections) + 1}. {conclusion_title}",
            "purpose": conclusion_purpose,
            "target_chars": 1800,
            "write_mode": "conclusion",
            "evidence_keys": match_report_section_keys(
                [item[0] for item in canonical_sections[:3]],
                available_keys,
                section_title=conclusion_title,
                section_purpose=conclusion_purpose,
                max_matches=3,
            ),
            "must_cover": conclusion_must_cover,
            "avoid_overlap_with": [item["title"] for item in sections[:-1]],
        }
    )
    return {
        "title": build_fallback_report_title(research_brief),
        "sections": rebalance_report_section_targets(sections, target_min_chars),
    }


def parse_report_contract_payload(
    raw_text: str,
    available_keys: list[str],
    target_min_chars: int,
) -> Optional[dict[str, Any]]:
    """解析并清洗模型返回的报告契约 JSON。

    Parse and sanitize the report contract JSON produced by the model.
    """
    if not raw_text:
        return None
    payload_text = extract_json_object_from_text(raw_text) or raw_text
    try:
        payload = json.loads(payload_text)
    except Exception:
        return None

    title = str(payload.get("title") or payload.get("report_title") or "").strip()
    raw_sections = payload.get("sections") or []
    if not title or not isinstance(raw_sections, list):
        return None

    cleaned_sections: list[dict[str, Any]] = []
    for idx, raw_section in enumerate(raw_sections):
        if not isinstance(raw_section, dict):
            continue
        section_title = str(
            raw_section.get("title")
            or raw_section.get("section_title")
            or raw_section.get("name")
            or ""
        ).strip()
        if not section_title:
            continue
        purpose = str(
            raw_section.get("purpose")
            or raw_section.get("focus")
            or raw_section.get("objective")
            or ""
        ).strip()
        try:
            target_chars = int(raw_section.get("target_chars") or 0)
        except Exception:
            target_chars = 0
        requested_keys = raw_section.get("evidence_keys") or []
        if not isinstance(requested_keys, list):
            requested_keys = []
        evidence_keys = match_report_section_keys(
            [str(item) for item in requested_keys],
            available_keys,
            section_title=section_title,
            section_purpose=purpose,
        )
        must_cover_raw = raw_section.get("must_cover") or []
        if not isinstance(must_cover_raw, list):
            must_cover_raw = []
        must_cover = [
            str(item).strip() for item in must_cover_raw if str(item or "").strip()
        ][:5]
        overlap_raw = raw_section.get("avoid_overlap_with") or []
        if not isinstance(overlap_raw, list):
            overlap_raw = []
        avoid_overlap_with = [
            str(item).strip() for item in overlap_raw if str(item or "").strip()
        ][:6]
        write_mode = str(raw_section.get("write_mode") or "").strip().lower()
        if idx == 0:
            write_mode = "summary"
        elif idx == len(raw_sections) - 1:
            write_mode = "conclusion"
        elif write_mode not in {"parallel", "serial"}:
            write_mode = "parallel"

        cleaned_sections.append(
            {
                "title": section_title,
                "purpose": purpose,
                "target_chars": target_chars,
                "write_mode": write_mode,
                "evidence_keys": evidence_keys,
                "must_cover": must_cover,
                "avoid_overlap_with": avoid_overlap_with,
            }
        )

    if len(cleaned_sections) < 3:
        return None
    return {
        "title": title,
        "sections": rebalance_report_section_targets(cleaned_sections, target_min_chars),
    }


def build_report_plan(
    report_contract: dict[str, Any],
    delivery_mode: str,
    section_evidence_packs: dict[str, list[str]],
    *,
    coverage_ratio: float = 0.0,
    fact_source_count: int = 0,
    reference_count: int = 0,
    hard_evidence_gap: bool = False,
) -> dict[str, Any]:
    """Build a compact, testable report plan for downstream writing.

    计划只描述结构与证据可用性，不直接生成正文。
    """
    contract = report_contract if isinstance(report_contract, dict) else {}
    sections = []
    for section in contract.get("sections") or []:
        if not isinstance(section, dict):
            continue
        title = str(section.get("title", "") or "").strip()
        evidence_keys = [
            str(key).strip()
            for key in (section.get("evidence_keys") or [])
            if str(key).strip()
        ]
        sections.append(
            {
                "title": title,
                "purpose": str(section.get("purpose", "") or "").strip(),
                "write_mode": str(section.get("write_mode", "") or "").strip() or "parallel",
                "target_chars": int(section.get("target_chars", 0) or 0),
                "evidence_keys": evidence_keys,
                "available_evidence_keys": [
                    key for key in evidence_keys if key in section_evidence_packs
                ],
            }
        )

    return {
        "title": str(contract.get("title", "") or "").strip(),
        "mode": str(delivery_mode or "").strip(),
        "outline": [section.get("title", "") for section in sections if section.get("title")],
        "sections": sections,
        "section_evidence_packs": {
            str(key): list(value[:8]) if isinstance(value, list) else []
            for key, value in (section_evidence_packs or {}).items()
        },
        "metrics": {
            "coverage_ratio": float(coverage_ratio or 0.0),
            "fact_source_count": int(fact_source_count or 0),
            "reference_count": int(reference_count or 0),
            "hard_evidence_gap": bool(hard_evidence_gap),
        },
    }


__all__ = [
    "strip_section_title_numbering",
    "extract_json_object_from_text",
    "normalize_report_section_key",
    "contains_chinese_text",
    "compute_parallel_acceptance_ratio",
    "should_accept_monolithic_repair",
    "should_run_monolithic_report_repair",
    "should_retry_with_monolithic_report",
    "should_allow_monolithic_report_repair",
    "should_enter_evidence_gap_mode",
    "build_fallback_report_title",
    "is_concise_answer_request",
    "build_concise_answer_title",
    "report_contract_looks_misaligned",
    "match_report_section_keys",
    "rebalance_report_section_targets",
    "build_fallback_report_contract",
    "parse_report_contract_payload",
    "build_report_plan",
]
