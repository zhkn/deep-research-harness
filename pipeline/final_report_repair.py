"""Final-report repair and expansion helpers.

最终报告定稿修复与增量扩写 helper。
"""

from __future__ import annotations

import re
from collections.abc import Container
from typing import Any

from langchain_core.messages import HumanMessage

from core.model_clients import invoke_with_timeout_and_retries
from core.token_utils import truncate_content_preserving_head_tail
from pipeline.final_report_prompt_fields import truncate_prompt_field
from pipeline.final_report_prompting import build_section_expansion_context
from pipeline.final_report_text import (
    clean_section_supplement,
    find_section_anchors,
    insert_section_supplements,
    split_sources_section,
)
from pipeline.final_report_grounding import ensure_sources_in_report
from pipeline.final_report_grounding import (
    apply_report_grounding,
    measure_report_grounding,
)
from pipeline.final_report_sources import finalize_report_citations
from report.contract import should_accept_monolithic_repair
from report.rendering import format_user_facing_report


def build_section_budget_repair_prompt(
    *,
    current_body: str,
    underfilled_sections: list[dict[str, Any]],
    rendered_sections: list[dict[str, Any]],
    section_evidence_packs_text: str,
    structured_findings_guardrails: str,
    reference_list: str,
    model_name: str,
) -> tuple[str, set[str]]:
    """Build the prompt for targeted underfilled-section repair.

    构造定向章节补写 prompt，并返回允许写入的章节锚点。
    """

    rendered_section_map = {
        str(item.get("anchor") or "").strip(): item
        for item in rendered_sections
        if str(item.get("anchor") or "").strip()
    }
    allowed_ids = {
        str(item.get("anchor") or "").strip()
        for item in underfilled_sections
        if str(item.get("anchor") or "").strip()
    }
    section_specs = "\n".join(
        (
            f'- {item.get("anchor")} | {item.get("title")} '
            f'| current={item.get("body_chars")} '
            f'| target={item.get("target_chars")} '
            f'| shortfall={item.get("shortfall_chars")}'
        )
        for item in underfilled_sections
    )
    selected_contexts: list[str] = []
    for item in underfilled_sections:
        anchor = str(item.get("anchor") or "").strip()
        rendered = rendered_section_map.get(anchor)
        if not rendered:
            continue
        section_body = str(rendered.get("body") or "")
        selected_contexts.append(
            f'<SECTION id="{anchor}">\n'
            f"<Heading>\n## {rendered.get('title', '')}\n</Heading>\n"
            f"<Current Section>\n"
            f"{truncate_content_preserving_head_tail(section_body, 1600, model_name)}\n"
            f"</Current Section>\n"
            f"</SECTION>"
        )
    selected_contexts_text = "\n\n".join(selected_contexts)
    prompt = f"""你将收到一份已经成稿但部分章节明显偏短的研究报告。你的任务不是重写全篇，而是只为指定章节补写正文段落。

硬性规则：
1) 只输出指定章节的补写内容，不要输出整篇报告。
2) 只允许输出 `<SUPPLEMENTS>` 块，格式与现有增量扩写一致。
3) 每个章节补写 2-5 段普通正文，必须直接融入原章节，不要写“补充分析/附录/延伸阅读”。
4) 不要新增 URL；引用只能使用已有编号（如 `[12]`）。
5) 禁止新增未在 `<Current Section>`、`<Section Evidence Packs>`、`<Structured Findings Guardrails>` 中出现或可直接推出的精确数字。
6) 你的目标是补足机制说明、时间窗口边界、比较逻辑、风险传导链和限制条件，使章节更接近目标字数。

目标章节：
{section_specs}

输出格式：
<SUPPLEMENTS>
<SUPPLEMENT id="section-2">
第一段。

第二段。
</SUPPLEMENT>
</SUPPLEMENTS>

<Draft Report Body>
{truncate_prompt_field(current_body, 7000, "head_tail", model_name)}
</Draft Report Body>

<Target Section Contexts>
{selected_contexts_text}
</Target Section Contexts>

<Section Evidence Packs>
{section_evidence_packs_text}
</Section Evidence Packs>

<Structured Findings Guardrails>
{structured_findings_guardrails}
</Structured Findings Guardrails>

<Reference List>
{reference_list}
</Reference List>"""
    return prompt, allowed_ids


def build_incremental_expansion_prompt(
    *,
    current_body: str,
    target_min_chars: int,
    section_evidence_packs_text: str,
    structured_findings_guardrails: str,
    reference_list: str,
    model_name: str,
) -> tuple[str, set[str]]:
    """Build the prompt for incremental report-body expansion.

    构造最终报告增量扩写 prompt，并返回允许写入的章节锚点。
    """

    section_ids = find_section_anchors(current_body)
    allowed_ids = set(section_ids)
    section_hint = ", ".join(section_ids) if section_ids else "N/A"
    draft_body = truncate_prompt_field(
        current_body,
        6500,
        "head_tail",
        model_name,
    )
    section_contexts = build_section_expansion_context(current_body, model_name)
    prompt = f"""你将收到一份研究报告正文（不含参考资料）。正文长度不足，需要进行“增量扩写”。

硬性目标：扩写后正文（不含参考资料）不少于 {target_min_chars} 字符。

扩写规则（必须遵守）：
1) 禁止重写原文，不要输出整篇报告，只输出“每个章节的补充段落”。
2) 不要新增任何 URL；引用只能使用 Reference List 中的编号（如 `[12]`）。
3) 补充内容必须是“可直接并入正文的普通段落”，不要添加“补充分析/延伸阅读/附加说明”等任何小节标题。
4) 不要输出新的 `##/###/####` 标题，不要输出任何 `<a id=\"section-...\">` 锚点。
5) 尽量使用自然衔接词（例如“进一步看”“相较之下”“这意味着”“在成本端”），让内容读起来像原章节正文的延续，而不是后贴备注。
6) 不要使用项目符号；优先输出 2-4 段普通正文，每段 2-4 句。
7) 必须严格沿用原章节的写作口径：如果原章节偏“研究报告/分析报告”风格，你就继续写正式正文；不要写成备忘录、批注、附加材料、专家旁注或脑暴。
8) 禁止新增未在 `<Current Section>`、`<Section Evidence Packs>`、`<Structured Findings Guardrails>` 中出现或可直接推出的精确数字、百分比、法规阈值、资本开支、IRR、利润影响、蒙特卡洛结果等；证据不足时只能解释机制、边界和影响，或明确“暂无公开数据”。
9) 你的目标是“把原文写完整、写顺、写透”，不是“额外提出一批新的判断”；因此优先补足表格解释、上下文过渡、机制说明、限制条件和对结论的影响。
10) 每个段落都应该能直接接在原章节后面，不要出现“另外补充”“再补一条”“以下继续”“进一步补充分析如下”这类显眼的追加口吻。
11) 禁止出现“从补充证据看”“结合本节直接证据”“这些事实进一步提高了本节与原始证据簇之间的对应关系”等任何元说明句，补充内容必须直接写成正文。

输出格式（必须严格一致，便于程序解析；只允许输出这一个块）：
<SUPPLEMENTS>
<SUPPLEMENT id="section-2">
第一段普通正文。

第二段普通正文。
</SUPPLEMENT>
...（对每个 id 各输出一个 SUPPLEMENT；允许少量缺失，但越全越好）...
</SUPPLEMENTS>

需要扩写的章节锚点列表：
{section_hint}

<Draft Report Body>
{draft_body}
</Draft Report Body>

<Section Local Contexts>
{section_contexts}
</Section Local Contexts>

<Section Evidence Packs>
{section_evidence_packs_text}
</Section Evidence Packs>

<Structured Findings Guardrails>
{structured_findings_guardrails}
</Structured Findings Guardrails>

<Reference List>
{reference_list}
</Reference List>"""
    return prompt, allowed_ids


def build_global_length_repair_prompt(
    *,
    final_report_content: str,
    target_min_chars: int,
    section_evidence_packs_text: str,
    structured_findings_guardrails: str,
    reference_list: str,
    model_name: str,
) -> str:
    """Build the prompt for full-report length repair.

    构造整稿长度修复 prompt。
    """

    return f"""你将收到一份已经成稿但正文偏短的研究报告，请在不改变主题、章节结构和引用编号体系的前提下，重写为更完整、更可交付的最终报告。

硬性要求：
1) 输出完整报告，保留现有一级标题与二级章节结构。
2) 正文（不含参考资料）不少于 {target_min_chars} 字符。
3) 禁止新增任何 URL；引用只能使用 Reference List 中已有的数字编号，如 [1][2]。
4) 禁止新增“补充分析/附录/延伸阅读/附加说明”等补丁式小节，所有补充内容必须融入原章节正文。
5) 禁止编造未在 Structured Findings、Section Evidence Packs、Draft Report 中出现或可直接推出的精确数字。
6) 优先补足：机制解释、时间窗口边界、公司比较逻辑、风险传导链、为何这些证据支持当前判断。

<Draft Report>
{truncate_prompt_field(final_report_content, 9000, "head_tail", model_name)}
</Draft Report>

<Section Evidence Packs>
{section_evidence_packs_text}
</Section Evidence Packs>

<Structured Findings Guardrails>
{structured_findings_guardrails}
</Structured Findings Guardrails>

<Reference List>
{reference_list}
</Reference List>"""


def should_accept_length_repair(
    *,
    repaired_body: str,
    current_body: str,
) -> bool:
    """Return whether a full-report length repair should replace the current draft.

    仅当修复稿正文更长时接受整稿长度修复。
    """

    return len(str(repaired_body or "")) > len(str(current_body or ""))


def prepare_length_repair_output(
    *,
    repaired_report_text: str,
    reference_lines: list[str],
    current_body: str,
) -> dict[str, Any]:
    """Normalize a full-report length repair and decide whether to accept it.

    规范化整稿长度修复输出，并判断是否应替换当前稿。
    """

    report_content = format_user_facing_report(
        finalize_report_citations(
            ensure_sources_in_report(
                str(repaired_report_text or ""),
                reference_lines,
            ),
            reference_lines,
        )
    )
    repaired_body, _ = split_sources_section(report_content)
    return {
        "accepted": should_accept_length_repair(
            repaired_body=repaired_body,
            current_body=current_body,
        ),
        "report_content": report_content,
        "body": repaired_body,
    }


def prepare_single_repair_output(
    *,
    final_report_content: str,
    reference_lines: list[str],
) -> dict[str, Any]:
    """Normalize the current final report for a single repair pass.

    规范化当前最终报告，并标记是否发生变化。
    """

    repaired_report = format_user_facing_report(
        finalize_report_citations(
            ensure_sources_in_report(final_report_content, reference_lines),
            reference_lines,
        )
    )
    return {
        "changed": repaired_report != final_report_content,
        "report_content": repaired_report,
    }


def parse_section_supplements(
    supplements_text: str,
    *,
    allowed_ids: Container[str],
    reject_urls: bool = True,
) -> dict[str, str]:
    """Parse model-produced section supplements into cleaned appendable text.

    解析模型输出的章节补写块，过滤非法章节、URL 和空内容。
    """

    supplements: dict[str, str] = {}
    allowed_id_set = set(allowed_ids)
    for match in re.finditer(
        r'<SUPPLEMENT\s+id="(section-[^"]+)">\s*(.*?)\s*</SUPPLEMENT>',
        str(supplements_text or ""),
        flags=re.DOTALL | re.IGNORECASE,
    ):
        anchor_id = str(match.group(1) or "").strip()
        content = str(match.group(2) or "").strip()
        if not anchor_id or anchor_id not in allowed_id_set:
            continue
        if not content:
            continue
        if reject_urls and re.search(r"https?://", content):
            continue
        cleaned = clean_section_supplement(content)
        if cleaned:
            supplements[anchor_id] = cleaned
    return supplements


def apply_section_supplements_to_report_body(
    *,
    current_body: str,
    supplement_text: str,
    allowed_ids: Container[str],
    reference_lines: list[str],
) -> dict[str, Any]:
    """Parse and apply section supplements to a report body.

    解析章节补写并合并回正文，同时恢复参考资料区。
    """

    supplements = parse_section_supplements(
        supplement_text,
        allowed_ids=allowed_ids,
    )
    if not supplements:
        return {
            "report_content": current_body,
            "supplements": {},
        }
    repaired_body = insert_section_supplements(
        current_body,
        supplements,
    )
    return {
        "report_content": ensure_sources_in_report(repaired_body, reference_lines),
        "supplements": supplements,
    }


async def run_section_budget_repair(
    *,
    current_body: str,
    underfilled_sections: list[dict[str, Any]],
    rendered_sections: list[dict[str, Any]],
    section_evidence_packs_text: str,
    structured_findings_guardrails: str,
    reference_list: str,
    model_name: str,
    configurable_model: Any,
    writer_model_config: dict[str, Any],
    reference_lines: list[str],
) -> dict[str, Any]:
    """Run one targeted underfilled-section repair pass.

    执行一次章节预算不足的定向补写。
    """

    section_repair_prompt, allowed_ids = build_section_budget_repair_prompt(
        current_body=current_body,
        underfilled_sections=underfilled_sections,
        rendered_sections=rendered_sections,
        section_evidence_packs_text=section_evidence_packs_text,
        structured_findings_guardrails=structured_findings_guardrails,
        reference_list=reference_list,
        model_name=model_name,
    )
    section_repair = await invoke_with_timeout_and_retries(
        lambda: configurable_model.with_config(writer_model_config).ainvoke(
            [HumanMessage(content=section_repair_prompt)]
        ),
        timeout_seconds=420,
        max_retries=0,
        log_label="最终报告章节预算修复模型调用",
    )
    section_repair_text = str(
        getattr(section_repair, "content", section_repair) or ""
    ).strip()
    repair_result = apply_section_supplements_to_report_body(
        current_body=current_body,
        supplement_text=section_repair_text,
        allowed_ids=allowed_ids,
        reference_lines=reference_lines,
    )
    return {
        "changed": bool(repair_result["supplements"]),
        "report_content": repair_result["report_content"],
        "supplements": repair_result["supplements"],
    }


async def run_incremental_expansion(
    *,
    final_report_content: str,
    target_min_chars: int,
    expand_rounds: int,
    section_evidence_packs_text: str,
    structured_findings_guardrails: str,
    reference_list: str,
    model_name: str,
    configurable_model: Any,
    writer_model_config: dict[str, Any],
    reference_lines: list[str],
) -> dict[str, Any]:
    """Run incremental section-supplement expansion rounds.

    执行最终报告增量扩写轮次。
    """

    current_report_content = final_report_content
    rounds_completed = 0
    stopped_reason = ""
    for round_idx in range(max(0, int(expand_rounds or 0))):
        current_body, _ = split_sources_section(current_report_content)
        if len(current_body) >= target_min_chars:
            stopped_reason = "target_reached"
            break

        expand_prompt, allowed_ids = build_incremental_expansion_prompt(
            current_body=current_body,
            target_min_chars=target_min_chars,
            section_evidence_packs_text=section_evidence_packs_text,
            structured_findings_guardrails=structured_findings_guardrails,
            reference_list=reference_list,
            model_name=model_name,
        )
        expanded = await invoke_with_timeout_and_retries(
            lambda: configurable_model.with_config(writer_model_config).ainvoke(
                [HumanMessage(content=expand_prompt)]
            ),
            timeout_seconds=600,
            max_retries=0,
            log_label=f"最终报告增量扩写模型调用[{round_idx + 1}/{expand_rounds}]",
        )
        expanded_text = str(getattr(expanded, "content", expanded) or "").strip()
        if not expanded_text:
            stopped_reason = "empty_response"
            break

        expansion_result = apply_section_supplements_to_report_body(
            current_body=current_body,
            supplement_text=expanded_text,
            allowed_ids=allowed_ids,
            reference_lines=reference_lines,
        )
        if not expansion_result["supplements"]:
            stopped_reason = "no_valid_supplements"
            break

        current_report_content = str(expansion_result["report_content"])
        rounds_completed += 1

    return {
        "changed": current_report_content != final_report_content,
        "report_content": current_report_content,
        "rounds_completed": rounds_completed,
        "stopped_reason": stopped_reason,
    }


async def run_global_length_repair(
    *,
    final_report_content: str,
    target_min_chars: int,
    section_evidence_packs_text: str,
    structured_findings_guardrails: str,
    reference_list: str,
    model_name: str,
    configurable_model: Any,
    writer_model_config: dict[str, Any],
    reference_lines: list[str],
    current_body: str,
) -> dict[str, Any]:
    """Run the full-report length repair rewrite.

    执行整稿长度修复重写。
    """

    length_repair_prompt = build_global_length_repair_prompt(
        final_report_content=final_report_content,
        target_min_chars=target_min_chars,
        section_evidence_packs_text=section_evidence_packs_text,
        structured_findings_guardrails=structured_findings_guardrails,
        reference_list=reference_list,
        model_name=model_name,
    )
    repaired_long_report = await invoke_with_timeout_and_retries(
        lambda: configurable_model.with_config(writer_model_config).ainvoke(
            [HumanMessage(content=length_repair_prompt)]
        ),
        timeout_seconds=420,
        max_retries=0,
        log_label="最终报告长度修复模型调用",
    )
    length_repair_result = prepare_length_repair_output(
        repaired_report_text=str(
            getattr(repaired_long_report, "content", repaired_long_report) or ""
        ),
        reference_lines=reference_lines,
        current_body=current_body,
    )
    return {
        "changed": bool(length_repair_result["accepted"]),
        "accepted": bool(length_repair_result["accepted"]),
        "report_content": length_repair_result["report_content"],
        "body": length_repair_result["body"],
    }


async def run_monolithic_report_repair(
    *,
    final_report_prompt: str,
    configurable_model: Any,
    writer_model_config: dict[str, Any],
    evidence_clusters: list[dict[str, Any]],
    citation_map: dict[str, Any],
    reference_lines: list[str],
    coverage_threshold: float,
    coverage_matrix: dict[str, Any],
    fact_lookup: dict[str, Any],
    current_body_reference_count: int,
    current_coverage_ratio: float,
) -> dict[str, Any]:
    """Run a full-report repair pass and return acceptance metrics.

    执行整稿修复候选生成、证据锚定评估和采纳判断。
    """

    monolithic_report = await invoke_with_timeout_and_retries(
        lambda: configurable_model.with_config(writer_model_config).ainvoke(
            [HumanMessage(content=final_report_prompt)]
        ),
        timeout_seconds=420,
        max_retries=0,
        log_label="最终报告整稿修复模型调用",
    )
    raw_content = str(getattr(monolithic_report, "content", monolithic_report) or "")
    (
        coverage_ratio,
        uncovered_clusters,
        coverage_total,
        covered_count,
        body_reference_count,
        _,
    ) = measure_report_grounding(
        raw_content,
        evidence_clusters=evidence_clusters,
        citation_map=citation_map,
        reference_lines=reference_lines,
    )
    (
        report_with_appendix,
        coverage_ratio,
        uncovered_clusters,
        coverage_total,
        covered_count,
        body_reference_count,
    ) = apply_report_grounding(
        raw_content,
        coverage_threshold_value=coverage_threshold,
        evidence_clusters=evidence_clusters,
        citation_map=citation_map,
        reference_lines=reference_lines,
        coverage_matrix=coverage_matrix,
        fact_lookup=fact_lookup,
        enforce_reference_floor=False,
    )
    accepted = should_accept_monolithic_repair(
        current_body_reference_count=current_body_reference_count,
        current_coverage_ratio=current_coverage_ratio,
        candidate_body_reference_count=body_reference_count,
        candidate_coverage_ratio=coverage_ratio,
    )
    return {
        "accepted": accepted,
        "report_with_appendix": report_with_appendix,
        "raw_content": raw_content,
        "coverage_ratio": coverage_ratio,
        "uncovered_clusters": uncovered_clusters,
        "coverage_total": coverage_total,
        "covered_count": covered_count,
        "body_reference_count": body_reference_count,
    }
