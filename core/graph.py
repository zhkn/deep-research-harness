"""Graph builder for Deep Research agent."""

import os
import sys

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from core.state import AgentState, AgentInputState
from core.configuration import Configuration

from deep_researcher import (
    clarify_with_user,
    delivery_decision,
    structured_findings_generation,
    write_research_brief,
    final_report_generation,
)
from modules.supervisor_module import supervisor_subgraph
from modules.evidence_module import evidence_synthesis


def compile_graph():
    """构建并编译 LangGraph"""
    builder = StateGraph(
        AgentState,
        input_schema=AgentInputState,
        context_schema=Configuration,
    )
    
    # 添加节点
    builder.add_node("clarify_with_user", clarify_with_user)
    builder.add_node("write_research_brief", write_research_brief)
    builder.add_node("research_supervisor", supervisor_subgraph)
    builder.add_node("evidence_synthesis", evidence_synthesis)
    builder.add_node("structured_findings_generation", structured_findings_generation)
    builder.add_node("delivery_decision", delivery_decision)
    builder.add_node("final_report_generation", final_report_generation)
    
    # 定义边
    builder.add_edge(START, "clarify_with_user")
    builder.add_edge("research_supervisor", "evidence_synthesis")
    builder.add_edge("evidence_synthesis", "structured_findings_generation")
    builder.add_edge("structured_findings_generation", "delivery_decision")
    builder.add_edge("delivery_decision", "final_report_generation")
    builder.add_edge("final_report_generation", END)
    
    # 使用内存检查点（无状态服务）
    memory = MemorySaver()
    
    return builder.compile(checkpointer=memory)
