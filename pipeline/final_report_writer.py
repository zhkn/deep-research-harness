"""Writer model helpers for final report generation.

最终报告生成的写作模型调用 helper。
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage

from core.model_clients import invoke_with_timeout_and_retries


async def call_report_writer(
    *,
    configurable_model: Any,
    writer_model_config: dict[str, Any],
    prompt: str,
    log_label: str,
    timeout_seconds: int,
) -> str:
    """Invoke the configured report writer and return stripped text.

    调用配置好的报告写作模型并返回清理后的文本。
    """

    response = await invoke_with_timeout_and_retries(
        lambda: configurable_model.with_config(writer_model_config).ainvoke(
            [HumanMessage(content=prompt)]
        ),
        timeout_seconds=timeout_seconds,
        max_retries=0,
        log_label=log_label,
    )
    return str(getattr(response, "content", response) or "").strip()
