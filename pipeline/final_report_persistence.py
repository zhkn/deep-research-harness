"""Persistence helpers for final report generation.

最终报告生成的本地落盘辅助函数。
"""

import logging
import os
import re
from datetime import datetime
from typing import Any

from langchain_core.messages import HumanMessage


def save_final_report_locally(
    final_report_content: str,
    state: dict[str, Any],
    output_directory: str | None,
    logger: logging.Logger,
) -> str:
    """Persist the final report to the configured output directory.

    将最终报告落盘到配置输出目录，失败时回退到默认 `research_outputs`。
    """
    raw_topic = ""
    for msg in reversed(state.get("messages", []) or []):
        if isinstance(msg, HumanMessage):
            raw_topic = str(msg.content or "")
            break
    if not raw_topic:
        raw_topic = str(state.get("research_brief") or "")
    if not raw_topic:
        raw_topic = "Research_Report"

    raw_topic = re.sub(r"\s+", " ", raw_topic).strip()
    raw_topic = re.sub(r'[\\/*?:"<>|]', "", raw_topic)
    raw_topic = raw_topic.replace("{", "").replace("}", "")
    safe_topic = raw_topic[:40].strip().replace(" ", "_")
    safe_topic = re.sub(r"_+", "_", safe_topic).strip("_") or "Research_Report"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{safe_topic}_{timestamp}.txt"
    candidate_dirs = []
    preferred_dir = output_directory or "./research_outputs"
    if preferred_dir:
        candidate_dirs.append(preferred_dir)
    if "./research_outputs" not in candidate_dirs:
        candidate_dirs.append("./research_outputs")

    saved_filepath = None
    last_output_error = None
    for output_dir in candidate_dirs:
        try:
            os.makedirs(output_dir, exist_ok=True)
            filepath = os.path.join(output_dir, filename)
            with open(filepath, "w", encoding="utf-8") as handle:
                handle.write(final_report_content)
            saved_filepath = filepath
            break
        except OSError as error:
            last_output_error = error
            logger.warning(f"报告输出目录不可用，尝试回退: {output_dir} - {error}")

    if not saved_filepath:
        raise last_output_error or OSError("未找到可写的报告输出目录")

    logger.info(f"报告文件已保存至: {saved_filepath}")
    logger.info(f"报告内容长度: {len(final_report_content)} 字符")
    return saved_filepath
