"""Researcher prompt and model assembly helpers."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from langchain_core.messages import BaseMessage, SystemMessage

from core.configuration import Configuration
from core.model_clients import get_api_key_for_model
from core.shared_utils import get_today_str
from modules.researcher_planning import (
    build_query_variants_hint,
    build_subquestion_plan,
)
from modules.researcher_tools import build_available_tools_block
from prompts.templates import research_system_prompt


def build_research_model_config(
    configurable: Configuration,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Build runtime config for the researcher model.

    构造研究员模型运行配置。
    """

    return {
        "model": configurable.research_model,
        "max_tokens": configurable.research_model_max_tokens,
        "api_key": get_api_key_for_model(configurable.research_model, config),
        "tags": ["langsmith:nostream"],
        "streaming": False,
        "temperature": 0.1,
        "top_p": 1,
    }


def build_researcher_prompt(
    *,
    configurable: Configuration,
    tools: list[Any],
    research_topic: str,
    role: str,
    current_year: int | None = None,
) -> str:
    """Build the main researcher system prompt.

    构造研究员主系统 prompt。
    """

    resolved_year = int(current_year or datetime.now().year)
    recent_five_years_range = f"{resolved_year - 4}-{resolved_year}"
    recent_five_years_list = ", ".join(
        str(year) for year in range(resolved_year - 4, resolved_year + 1)
    )
    recent_three_years_range = f"{resolved_year - 2}-{resolved_year}"

    base_researcher_prompt = research_system_prompt.format(
        mcp_prompt=configurable.mcp_prompt or "",
        date=get_today_str(),
        current_year=resolved_year,
        recent_five_years_range=recent_five_years_range,
        recent_five_years_list=recent_five_years_list,
        recent_three_years_range=recent_three_years_range,
        available_tools_block=build_available_tools_block(tools),
    )
    quality_constraints = (
        "<Quality Constraints>\n"
        "1) 先做检索再下结论，禁止无依据断言；\n"
        "2) 区分事实与判断；\n"
        "3) 尽量提供反证或冲突信息；\n"
        "4) 每个关键结论优先提供2条独立来源，若不足需明确说明；\n"
        "5) 输出中保留来源线索与关键原句，便于最终报告引用闭环；\n"
        "6) 当主题包含比较/选型/评估时，必须输出横向对比维度与适用边界；\n"
        "7) 优先抽取可验证硬信息：时间、数值、机构、样本口径；\n"
        "8) 仅在检索失败、需要调整策略或准备降级时调用 think_tool；\n"
        "9) 结论应包含适用条件，避免绝对化表达；\n"
        "10) 内容应覆盖至少4个关键分析维度（如现状/驱动/对比/风险）。\n"
        "</Quality Constraints>"
    )
    return "\n\n".join(
        [
            base_researcher_prompt,
            build_subquestion_plan(research_topic, role),
            build_query_variants_hint(research_topic, role),
            quality_constraints,
        ]
    )


def build_role_completion_guidance() -> str:
    """Build the role-specific completion gate prompt.

    构造角色完成门槛 prompt。
    """

    return (
        "<Role-specific Completion Gate>\n"
        "在调用 ResearchComplete 前，必须先在 think_tool 中自检并确认：\n"
        "1) 至少覆盖4个关键分析维度（可按主题自适配）；\n"
        "2) 关键结论尽量具备2条独立来源，若不足需说明检索缺口；\n"
        "3) 至少1条反证/争议/限制条件（若无，需说明检索范围）；\n"
        "4) 至少1处横向对比（竞品/方案/行业基准）或说明无法获取。\n"
        "若未满足上述要求，不要调用 ResearchComplete。\n"
        "</Role-specific Completion Gate>"
    )


def build_researcher_initial_messages(
    *,
    researcher_prompt: str,
    role_completion_guidance: str,
    researcher_messages: list[BaseMessage],
) -> list[BaseMessage]:
    """Prepend researcher system prompts to the conversation history.

    将研究员系统 prompt 添加到会话历史前。
    """

    return [
        SystemMessage(content=researcher_prompt),
        SystemMessage(content=role_completion_guidance),
    ] + researcher_messages


def build_research_model(
    *,
    configurable_model: Any,
    tools: list[Any],
    configurable: Configuration,
    config: dict[str, Any],
) -> Any:
    """Bind tools and runtime config to the researcher model.

    为研究员模型绑定工具和运行配置。
    """

    return (
        configurable_model.bind_tools(tools, parallel_tool_calls=True, tool_choice="any")
        .with_retry(stop_after_attempt=configurable.max_structured_output_retries)
        .with_config(build_research_model_config(configurable, config))
    )
