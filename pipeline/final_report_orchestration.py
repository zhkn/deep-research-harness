"""Final-report writing orchestration helpers.

最终报告写作编排 helper。
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any, Optional

from report.rendering import render_report_markdown

SectionWriter = Callable[
    [dict[str, Any], str, list[dict[str, Any]]],
    Awaitable[str],
]
TerminalSectionWriter = Callable[
    [dict[str, Any], str, list[dict[str, Any]], str, list[dict[str, str]]],
    Awaitable[str],
]
MiddleSectionFallback = Callable[[dict[str, Any], str], str]


async def generate_parallel_report_from_contract(
    *,
    contract: dict[str, Any],
    section_writer: SectionWriter,
    terminal_section_writer: TerminalSectionWriter,
    middle_section_fallback: MiddleSectionFallback,
    section_concurrency: int,
    logger: Optional[logging.Logger] = None,
) -> Optional[str]:
    """Generate a sectioned report from a contract using parallel middle sections.

    根据报告契约并行生成主体章节，并串行生成摘要与结论。
    """

    contract_sections = contract.get("sections") or []
    report_title = str(contract.get("title") or "").strip() or "深度研究报告"
    if len(contract_sections) < 3:
        if logger:
            logger.warning("报告契约章节数不足，回退整稿生成")
        return None

    summary_section = contract_sections[0]
    conclusion_section = contract_sections[-1]
    middle_sections = contract_sections[1:-1]
    if not middle_sections:
        if logger:
            logger.warning("报告契约缺少可并行主体章节，回退整稿生成")
        return None

    if logger:
        logger.info(
            "最终报告进入分章并行写作: sections=%d parallel_middle=%d concurrency=%d",
            len(contract_sections),
            len(middle_sections),
            section_concurrency,
        )

    semaphore = asyncio.Semaphore(max(1, int(section_concurrency or 1)))

    async def generate_middle_section(
        section: dict[str, Any],
    ) -> tuple[str, Optional[str], Optional[Exception]]:
        async with semaphore:
            section_title = str(section.get("title") or "")
            try:
                body = await section_writer(
                    section,
                    report_title,
                    contract_sections,
                )
                return section_title, body, None
            except Exception as error:
                return section_title, None, error

    middle_results = await asyncio.gather(
        *(generate_middle_section(section) for section in middle_sections)
    )
    middle_bodies: dict[str, str] = {}
    failed_sections: list[str] = []
    for title, body, error in middle_results:
        if body:
            middle_bodies[title] = body
        else:
            failed_sections.append(f"{title}: {error}")

    if failed_sections and logger:
        logger.warning(
            "分章并行写作存在失败章节，使用章节级回退补齐: %s",
            " | ".join(failed_sections),
        )

    rendered_middle_sections = [
        {
            "title": str(section.get("title") or ""),
            "body": middle_bodies.get(str(section.get("title") or ""))
            or middle_section_fallback(section, report_title),
        }
        for section in middle_sections
    ]
    completed_body = "\n\n".join(
        f"## {item['title']}\n\n{item['body']}" for item in rendered_middle_sections
    )

    summary_body = await terminal_section_writer(
        summary_section,
        report_title,
        contract_sections,
        completed_body,
        rendered_middle_sections,
    )
    conclusion_body = await terminal_section_writer(
        conclusion_section,
        report_title,
        contract_sections,
        completed_body + "\n\n" + summary_body,
        rendered_middle_sections,
    )

    ordered_sections = [
        {"title": str(summary_section.get("title") or ""), "body": summary_body},
        *rendered_middle_sections,
        {"title": str(conclusion_section.get("title") or ""), "body": conclusion_body},
    ]
    return render_report_markdown(report_title, ordered_sections)
