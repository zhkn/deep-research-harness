"""Graph builder for Deep Research agent."""

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from core.state import AgentState, AgentInputState
from core.configuration import Configuration

from pipeline.brief import clarify_with_user, write_research_brief
from pipeline.delivery import delivery_decision
from pipeline.final_report import final_report_generation
from pipeline.findings import structured_findings_generation
from modules.claim_grounding_module import claim_grounding_check
from modules.conflict_resolution_module import conflict_resolution
from modules.research_plan_module import build_research_plan
from modules.source_quality_module import source_quality_scoring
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
    builder.add_node("build_research_plan", build_research_plan)
    builder.add_node("research_supervisor", supervisor_subgraph)
    builder.add_node("source_quality_scoring", source_quality_scoring)
    builder.add_node("evidence_synthesis", evidence_synthesis)
    builder.add_node("conflict_resolution", conflict_resolution)
    builder.add_node("structured_findings_generation", structured_findings_generation)
    builder.add_node("delivery_decision", delivery_decision)
    builder.add_node("final_report_generation", final_report_generation)
    builder.add_node("claim_grounding_check", claim_grounding_check)
    
    # 定义边
    builder.add_edge(START, "clarify_with_user")
    builder.add_edge("build_research_plan", "research_supervisor")
    builder.add_edge("research_supervisor", "evidence_synthesis")
    builder.add_edge("evidence_synthesis", "source_quality_scoring")
    builder.add_edge("source_quality_scoring", "conflict_resolution")
    builder.add_edge("conflict_resolution", "structured_findings_generation")
    builder.add_edge("structured_findings_generation", "delivery_decision")
    builder.add_edge("delivery_decision", "final_report_generation")
    builder.add_edge("final_report_generation", "claim_grounding_check")
    builder.add_edge("claim_grounding_check", END)
    
    # 使用内存检查点（无状态服务）
    memory = MemorySaver()
    
    return builder.compile(checkpointer=memory)
