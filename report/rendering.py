"""Report rendering helpers."""

import re
from typing import Any

from report.contract import (
    build_fallback_report_title,
    contains_chinese_text,
    strip_section_title_numbering,
)


def split_report_references(report_text: str) -> tuple[str, str]:
    """Split report text into main body and references section."""
    text = str(report_text or "")
    match = re.search(
        r"(?m)^##\s+(参考资料|参考文献|References|Sources)\s*$",
        text,
    )
    if not match:
        return text.strip(), ""
    return text[: match.start()].rstrip(), text[match.start() :].lstrip()


def extract_report_sections(report_text: str) -> list[dict[str, Any]]:
    """Extract second-level report sections with clean titles and body lengths."""
    main_body, _ = split_report_references(report_text)
    if not main_body:
        return []

    pattern = re.compile(
        r'(?m)^##\s+(.+?)(?:\s+<a\s+id="(section-[^"]+)"\s*></a>)?\s*$'
    )
    matches = list(pattern.finditer(main_body))
    sections: list[dict[str, Any]] = []
    for idx, match in enumerate(matches):
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(main_body)
        raw_title = str(match.group(1) or "").strip()
        title = re.sub(r'<a\s+id="section-[^"]+"\s*></a>', "", raw_title).strip()
        body = str(main_body[start:end] or "").strip()
        anchor = str(match.group(2) or "").strip()
        if not title:
            continue
        sections.append(
            {
                "title": title,
                "normalized_title": strip_section_title_numbering(title),
                "anchor": anchor,
                "body": body,
                "body_chars": len(body),
            }
        )
    return sections


def extract_evidence_gap_lines(
    text: str,
    markers: list[str],
    max_items: int = 6,
) -> list[str]:
    """Extract distinct lines that describe evidence gaps or search scope.

    从日志式文本中提取与证据缺口、检索范围相关的关键句。
    """
    if not text or not markers or max_items <= 0:
        return []

    normalized_markers = [str(marker or "").lower() for marker in markers if str(marker or "").strip()]
    internal_markers = [
        "think_tool",
        "conductresearch",
        "researchcomplete",
        "tool_calls",
        "tool call",
        "professional analysis matrix",
        "research value score",
        "independent_sources_count",
        "estimated_dimension_coverage",
        "ai 研究员",
        "绩效评估",
        "维度 覆盖率",
        "独立来源数",
        "审查反馈：",
    ]
    candidates: list[str] = []
    for raw_line in re.split(r"[\n\r]+", str(text)):
        line = str(raw_line or "").strip()
        if not line:
            continue
        line = re.sub(r"^[\-\*\d\.\)\(、:：\s]+", "", line).strip()
        line = re.sub(r"<[^>]+>", "", line).strip()
        line = line.replace("**", "").replace("__", "").strip("*#` ").strip()
        line = re.sub(r"\s{2,}", " ", line).strip()
        if len(line) < 10 or len(line) > 240:
            continue
        lowered = line.lower()
        if any(marker in lowered for marker in internal_markers):
            continue
        if any(marker in lowered for marker in normalized_markers):
            candidates.append(line)

    deduped: list[str] = []
    seen: set[str] = set()
    for line in candidates:
        signature = re.sub(r"[^\w\u4e00-\u9fff]+", "", line).lower()
        if not signature or signature in seen:
            continue
        seen.add(signature)
        deduped.append(line)
        if len(deduped) >= max_items:
            break
    return deduped


def extract_research_questions(
    research_brief: str,
    max_items: int = 5,
) -> list[str]:
    """Extract compact user-facing research questions from a brief.

    从研究简报中提取适合写进报告的问题列表。
    """
    if not research_brief or max_items <= 0:
        return []

    questions: list[str] = []
    seen: set[str] = set()
    normalized = str(research_brief).replace("\r\n", "\n").replace("\r", "\n")
    enumerated_matches = re.findall(
        r"(?:^|[：:\n])\s*(\d+\)[^\n]+?)(?=(?:\s+\d+\)|$))",
        normalized,
        flags=re.MULTILINE,
    )
    if enumerated_matches:
        raw_parts = enumerated_matches
    else:
        raw_parts = re.split(r"(?:\n+|(?<=。)|(?<=\.)|(?<=；)|(?<=;))", normalized)
    for raw in raw_parts:
        item = str(raw or "").strip()
        if len(item) > 120:
            sub_parts = re.split(r"[，,、]\s*|(?<=：)", item)
            raw_parts.extend(sub_parts)
            continue
        item = re.sub(r"^\d+[\.\)、:：\s]+", "", item).strip()
        item = re.sub(r"^(请|需要|希望|目标是|要求)\s*", "", item).strip()
        item = re.sub(r"^(同时|另外|并且|最后|优先|必须)\s*", "", item).strip()
        item = re.sub(r"\s+", " ", item).strip("：:;；。.")
        if len(item) < 12 or len(item) > 120:
            continue
        if item.startswith(("B2C", "O2O", "GMV", "CRM")) and len(item) < 20:
            continue
        signature = re.sub(r"[^\w\u4e00-\u9fff]+", "", item).lower()
        if not signature or signature in seen:
            continue
        seen.add(signature)
        questions.append(item)
        if len(questions) >= max_items:
            break
    return questions


def extract_provisional_findings_lines(
    text: str,
    max_items: int = 6,
) -> list[str]:
    """Extract user-facing provisional findings that are still below citation quality bar."""
    if not text or max_items <= 0:
        return []
    lines: list[str] = []
    seen: set[str] = set()
    source_markers = (
        "官方",
        "纪要",
        "财报",
        "年报",
        "公告",
        "白皮书",
        "technical workshop",
        "business update",
        "investor presentation",
        "sec",
        "10-k",
        "nature",
        "joule",
    )
    for raw_line in re.split(r"[\n\r]+", str(text)):
        line = str(raw_line or "").strip()
        line = re.sub(r"^[\-\*\d\.\)\(、:：\s]+", "", line).strip()
        line = re.sub(r"<[^>]+>", "", line).strip()
        line = re.sub(r"\s{2,}", " ", line)
        if len(line) < 18 or len(line) > 260:
            continue
        lowered = line.lower()
        if "未获取到" in line or "未检索到" in line or "未找到" in line or "无有效结果" in lowered:
            continue
        if "|" in line and line.count("|") >= 2:
            line = re.sub(r"\|", " | ", line)
        if not any(marker in lowered for marker in source_markers):
            continue
        signature = re.sub(r"[^\w\u4e00-\u9fff]+", "", lowered)
        if not signature or signature in seen:
            continue
        seen.add(signature)
        lines.append(line)
        if len(lines) >= max_items:
            break
    return lines


def build_evidence_gap_report(
    research_brief: str,
    findings_text: str,
    messages_text: str,
) -> str:
    """Build a readable deliverable report for no-source / tool-failure cases.

    为无来源或工具失效场景生成可交付的“证据缺口报告”。
    """
    combined_text = "\n".join(
        part for part in [str(findings_text or "").strip(), str(messages_text or "").strip()] if part
    ).strip()
    chinese = contains_chinese_text(f"{research_brief}\n{combined_text}")
    title = build_fallback_report_title(research_brief)

    def build_followup_lines() -> list[str]:
        if chinese:
            return [
                "优先补抓官方文档、产品白皮书、标准原文、监管文件和原始论文，而不是继续扩大泛搜索。",
                "对需要具体数值、案例、流程或约束条件的判断，必须优先补原始披露、接口文档、官方案例或数据库原文。",
                "如需内部化或场景化数据，建议增加厂商资料、客户案例、付费数据库或人工核验链路，并明确哪些字段需要本地补录。",
            ]
        return [
            "Prioritize official documentation, product white papers, standards text, regulatory filings, and original papers over broader search expansion.",
            "For any judgment that needs hard numbers, examples, workflows, or constraints, recover original disclosures, API docs, official case studies, or database records first.",
            "If the task depends on internal or scenario-specific data, add vendor material, customer case packs, paid databases, or manual verification, and list the fields that still require local input.",
        ]

    if chinese:
        title = re.sub(r"研究报告$", "", title).strip() + "证据缺口报告"
        summary_body = (
            "本次任务未能形成常规意义上的证据型研究报告。主要原因不是结论已经明确，而是在当前运行环境下，"
            "检索工具多次返回空结果或无法提供可核验的一手网页内容，导致关键判断无法满足最基本的来源门槛。"
        )
        boundary_body = (
            "因此，凡是涉及时间点、效果评估、关键排序、成本收益、合规要求、架构取舍或商业绑定关系等需要明确来源支持的结论，"
            "当前都不能写成确定判断，只能保留为待验证问题。"
        )
        sections = [
            {
                "title": "1. 执行摘要",
                "body": summary_body + "\n\n" + boundary_body,
            },
            {
                "title": "2. 本次任务试图回答的问题",
                "body": "\n".join(
                    f"- {item}" for item in (
                        extract_research_questions(research_brief, max_items=6)
                        or ["本次任务的核心判断", "关键参与方与约束条件", "主要风险与待验证事项"]
                    )
                ),
            },
            {
                "title": "3. 本次检索范围与失败现象",
                "body": "\n".join(
                    f"- {item}" for item in (
                        extract_evidence_gap_lines(
                            combined_text,
                            markers=[
                                "检索范围",
                                "关键词",
                                "site:",
                                "搜索api",
                                "无有效结果",
                                "no valid search results",
                                "工具失效",
                                "已尝试",
                                "查询",
                            ],
                            max_items=8,
                        )
                        or [
                            "当前日志显示，研究员已多次尝试中英文关键词、公司名、技术路线、风险词和时间窗口组合查询。",
                            "检索工具在多轮调用中反复返回空结果或无有效网页内容，无法形成可追溯引用链。",
                        ]
                    )
                ),
            },
            {
                "title": "4. 当前能够确认的边界",
                "body": "\n".join(
                    f"- {item}" for item in (
                        extract_evidence_gap_lines(
                            combined_text,
                            markers=[
                                "无法",
                                "未获取到",
                                "未检索到",
                                "未披露",
                                "证据缺口",
                                "一手",
                                "双源",
                            ],
                            max_items=8,
                        )
                        or [
                            "本次运行未拿到满足质量门槛的外部可引用来源。",
                            "当前不足以支持关键判断、量化口径、流程约束或实施边界的确定性写法。",
                            "后续若没有官方文档、监管文件、标准原文、厂商资料或原始论文，相关结论仍应保持待验证状态。",
                        ]
                    )
                ),
            },
            {
                "title": "5. 已获取但尚未满足引用门槛的公开线索",
                "body": "\n".join(
                    f"- {item}" for item in (
                        extract_provisional_findings_lines(
                            combined_text,
                            max_items=6,
                        )
                        or [
                            "本次运行可能捕捉到零散的公开线索，但尚未形成可直接引用的稳定证据链。",
                            "只要来源原文、发布时间、主体身份或上下文口径仍不完整，就不应把这些线索直接写成最终结论。",
                        ]
                    )
                ),
            },
            {
                "title": "6. 当前不能下结论的关键问题",
                "body": "\n".join(
                    f"- {item}" for item in (
                        extract_research_questions(research_brief, max_items=6)
                        or ["关键结论如何成立", "哪些口径仍未公开", "哪些风险需要补充证据"]
                    )
                )
                + "\n\n"
                + "这些问题不是已经被证伪，而是当前证据条件不足，继续写成结论只会把检索缺口误写成事实。",
            },
            {
                "title": "7. 建议的补证路径",
                "body": "\n".join(
                    f"- {item}" for item in build_followup_lines()
                ),
            },
        ]
        report = render_report_markdown(title, sections)
        return report.rstrip() + "\n\n### 参考资料\n暂无可核验公开来源；本次输出仅说明证据边界、检索范围与补证方向。\n"

    title = re.sub(r"(?i)\bResearch Report\b$", "", title).strip() + " Evidence Gap Report"
    sections = [
        {
            "title": "1. Executive Summary",
            "body": (
                "This run did not produce a normal evidence-backed research report. "
                "The main issue was not that the answer had become clear, but that the search path failed to produce traceable primary web sources."
                "\n\n"
                "As a result, any claim on timing, leadership ranking, cost, regulation, or capacity should remain unconfirmed in this run."
            ),
        },
        {
            "title": "2. Questions This Run Tried to Answer",
            "body": "\n".join(
                f"- {item}" for item in (
                    extract_research_questions(research_brief, max_items=6)
                    or ["commercialization timing", "leading players", "supply-chain and geopolitical risks", "technical and regulatory pitfalls"]
                )
            ),
        },
        {
            "title": "3. Search Scope and Failure Pattern",
            "body": "\n".join(
                f"- {item}" for item in (
                    extract_evidence_gap_lines(
                        combined_text,
                        markers=[
                            "search api",
                            "no valid search results",
                            "query",
                            "keyword",
                            "site:",
                            "tool failure",
                            "attempted",
                        ],
                        max_items=8,
                    )
                    or [
                        "The log shows multiple search attempts across company names, technology routes, risk terms, and time windows.",
                        "The search path repeatedly returned empty or unusable results, so a traceable citation chain could not be built.",
                    ]
                )
            ),
        },
        {
            "title": "4. What Can Be Confirmed at This Stage",
            "body": "\n".join(
                f"- {item}" for item in (
                    extract_evidence_gap_lines(
                        combined_text,
                        markers=[
                            "unable",
                            "not obtain",
                            "not retrieve",
                            "undisclosed",
                            "evidence gap",
                            "primary",
                            "two independent sources",
                        ],
                        max_items=8,
                    )
                    or [
                        "This run did not obtain external sources that met the quality bar for direct citation.",
                        "That means timing, ranking, ROI, compliance, or architecture-tradeoff claims cannot be written as firm conclusions here.",
                    ]
                )
            ),
        },
        {
            "title": "5. Priority Follow-up Paths",
            "body": "\n".join(
                f"- {item}" for item in build_followup_lines()
            ),
        },
    ]
    report = render_report_markdown(title, sections)
    return report.rstrip() + "\n\n### References\nNo verifiable public references were available in this run; this output documents the evidence boundary, search scope, and next validation path.\n"


def render_report_markdown(
    report_title: str,
    ordered_sections: list[dict[str, str]],
) -> str:
    """组装主标题、目录与章节正文。

    Assemble the final markdown report body.
    """
    lines = [f"# {report_title} <a id=\"section-1\"></a>", "", "## 目录", ""]
    for idx, section in enumerate(ordered_sections, start=2):
        title = str(section.get("title") or "").strip()
        if title:
            lines.append(f"* [{title}](#section-{idx})")
    lines.append("")
    for idx, section in enumerate(ordered_sections, start=2):
        title = str(section.get("title") or "").strip()
        body = str(section.get("body") or "").strip()
        if not title:
            continue
        if not body:
            body = (
                "本章节未能完成独立写作，当前先保留已确认的研究边界、已检索范围与待补充证据，"
                "以保证整份报告结构完整并可继续补写。"
            )
        lines.extend(
            [
                f"## {title} <a id=\"section-{idx}\"></a>",
                "",
                body,
                "",
            ]
        )
    return "\n".join(lines).strip() + "\n"


def format_user_facing_report(report_text: str) -> str:
    """Convert an internally-assembled markdown draft into a deliverable report.

    移除内部锚点/链接与明显的拼装痕迹，让导出的报告更适合直接阅读。
    """
    if not report_text:
        return ""

    cleaned = str(report_text).replace("\r\n", "\n").replace("\r", "\n")
    has_chinese = bool(re.search(r"[\u4e00-\u9fff]", cleaned))
    cleaned = re.sub(r"\[(\d+)\]\(#ref-\d+\)", r"[\1]", cleaned)
    cleaned = re.sub(r'(?m)^([*+-]\s*)\[([^\]]+)\]\(#section-\d+\)\s*$', r"\1\2", cleaned)
    cleaned = re.sub(r'\s*<a\s+id="section-[^"]+"\s*></a>', "", cleaned)
    cleaned = re.sub(r'\s*<a\s+id="ref-\d+"\s*></a>', "", cleaned)
    cleaned = re.sub(r"(?m)^\s*---+\s*$", "", cleaned)

    cleaned = re.sub(
        r"(?im)^#{2,3}\s*(参考资料|参考文献|来源|來源|references?|sources?)\s*$",
        "## 参考资料" if has_chinese else "## References",
        cleaned,
    )
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip() + "\n"


__all__ = [
    "split_report_references",
    "extract_report_sections",
    "extract_evidence_gap_lines",
    "extract_research_questions",
    "extract_provisional_findings_lines",
    "build_evidence_gap_report",
    "render_report_markdown",
    "format_user_facing_report",
]
