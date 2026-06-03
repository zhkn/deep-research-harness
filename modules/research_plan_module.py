"""Structured research-plan module for Deep Research.

为 Deep Research 生成稳定的结构化研究计划。
"""

from __future__ import annotations

from typing import Literal

from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from core.state import AgentState


def build_heuristic_research_plan(research_brief: str) -> dict:
    """Build a deterministic research plan from a brief.

    从研究简报构建确定性的研究计划，降低后续任务拆分随机性。
    """
    brief = str(research_brief or "").strip()
    topic = brief[:240] or "未命名研究任务"
    return {
        "intent": topic,
        "sub_questions": [
            "核心事实、时间线与定义是什么？",
            "哪些来源能直接支撑关键判断？",
            "不同来源之间有哪些冲突或不确定性？",
            "结论对用户决策有什么影响？",
        ],
        "source_requirements": [
            "优先使用官方公告、监管文件、论文、公司披露与一手数据。",
            "避免以聚合站、SEO软文或无出处摘要作为关键证据。",
        ],
        "success_criteria": [
            "关键结论均可回溯到 evidence table。",
            "引用、来源质量、覆盖范围和不确定性均在报告中显式呈现。",
            "停止条件：主要子问题已有可引用证据，或证据缺口已明确标注。",
        ],
        "stop_conditions": [
            "达到配置的研究迭代上限。",
            "新增搜索无法提供更高质量或新增独立来源。",
            "剩余问题只能作为公开证据缺口呈现。",
        ],
    }


async def build_research_plan(
    state: AgentState,
    config: RunnableConfig,
) -> Command[Literal["research_supervisor"]]:
    """LangGraph node that attaches a structured research plan.

    LangGraph 节点：写入结构化研究计划并进入监督器。
    """
    research_brief = str(state.get("research_brief", "") or "")
    return Command(
        goto="research_supervisor",
        update={"research_plan": build_heuristic_research_plan(research_brief)},
    )
