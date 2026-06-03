"""State and structured-output models for the Deep Research graph."""

from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field
from typing_extensions import TypedDict


class ClarifyWithUser(BaseModel):
    """Structured response for clarification gate."""

    need_clarification: bool = False
    question: str = ""
    verification: str = ""


class ResearchQuestion(BaseModel):
    """Structured response for research-brief generation."""

    research_brief: str = ""


class ConductResearch(BaseModel):
    """Tool schema for spawning a researcher task."""

    research_topic: str = Field(..., description="Research topic for the sub-researcher")
    sub_question: str = Field(
        default="",
        description="Focused sub-question within the broader research topic",
    )
    researcher_id: str = Field(
        default="1",
        description="Stable researcher identifier for logging and tracking",
    )
    must_include_terms: List[str] = Field(
        default_factory=list,
        description="Terms that must remain present in downstream search/planning",
    )
    brief_anchor_excerpt: str = Field(
        default="",
        description="Compact anchor excerpt from the original research brief",
    )


class ResearchComplete(BaseModel):
    """Tool schema used to end supervisor or researcher execution."""

    pass


class EvidenceFact(BaseModel):
    """Atomic evidence fact extracted from notes."""

    fact_id: str = ""
    claim: str = ""
    entity: str = ""
    time: str = ""
    value: str = ""
    unit: str = ""
    source: str = ""
    excerpt: str = ""


class EvidenceFactBatch(BaseModel):
    """Structured evidence-extraction output."""

    facts: List[EvidenceFact] = Field(default_factory=list)


class EvidenceCluster(BaseModel):
    """Grouped evidence cluster used by synthesis and reporting."""

    cluster_id: str = ""
    topic: str = ""
    fact_ids: List[str] = Field(default_factory=list)
    sources: List[str] = Field(default_factory=list)
    conflict: bool = False
    conflict_notes: str = ""


class EvidenceSynthesisResult(BaseModel):
    """Structured output for evidence synthesis."""

    evidence_summary: str = ""
    coverage_matrix: Dict[str, List[str]] = Field(default_factory=dict)
    conflict_notes: List[str] = Field(default_factory=list)
    evidence_clusters: List[EvidenceCluster] = Field(default_factory=list)
    section_coverage_ratio: float = 0.0
    fact_source_count: int = 0
    citation_candidate_count: int = 0


class CoverageSections(BaseModel):
    """Structured output for extracting report sections from brief."""

    sections: List[str] = Field(default_factory=list)


class CoverageMatrixResult(BaseModel):
    """Structured output for section-to-cluster coverage mapping."""

    coverage_matrix: Dict[str, List[str]] = Field(default_factory=dict)


class Summary(BaseModel):
    """Summary payload used in compression and evidence reduce flows."""

    summary: str = ""
    key_excerpts: Union[List[str], str] = Field(default_factory=list)


class DeliveryDecisionResult(BaseModel):
    """Structured output for the pre-report delivery decision node."""

    delivery_mode: str = "bounded_report"
    delivery_decision_reason: str = ""
    delivery_decision_notes: List[str] = Field(default_factory=list)
    report_contract: Dict[str, Any] = Field(default_factory=dict)


class ReportVerificationResult(BaseModel):
    """Structured output for final report verification."""

    passes: bool = True
    mode: str = ""
    rewrite_applied: bool = False
    reasons: List[str] = Field(default_factory=list)
    metrics: Dict[str, Any] = Field(default_factory=dict)


class AgentInputState(TypedDict):
    """Input state for the top-level agent graph."""

    messages: List[Any]


class AgentState(TypedDict, total=False):
    """Shared top-level graph state."""

    messages: List[Any]
    supervisor_messages: List[Any]
    research_iterations: int
    supervisor_retry_count: int
    supervisor_reflection_required: bool
    supervisor_think_streak: int
    supervisor_low_signal_rounds: int
    notes: List[str]
    raw_notes: List[str]
    research_brief: str
    research_plan: Dict[str, Any]
    final_report: str
    structured_findings: str
    structured_findings_payload: Dict[str, Any]
    evidence_summary: str
    evidence_digest: str
    evidence_clusters: List[Dict[str, Any]]
    evidence_facts: List[Dict[str, Any]]
    conflict_notes: List[str]
    coverage_matrix: Dict[str, List[str]]
    section_coverage_ratio: float
    fact_source_count: int
    citation_candidate_count: int
    source_registry: List[Dict[str, Any]]
    delivery_mode: str
    delivery_decision_reason: str
    delivery_decision_notes: List[str]
    report_contract: Dict[str, Any]
    report_plan: Dict[str, Any]
    report_verification: Dict[str, Any]
    claim_grounding: Dict[str, Any]
    resolved_conflicts: List[Dict[str, Any]]
    structured_findings_origin: str
    search_failure_hits: int
    execution_summary: Dict[str, Any]


class SupervisorState(TypedDict, total=False):
    """State passed through the supervisor subgraph."""

    supervisor_messages: List[Any]
    research_brief: str
    research_iterations: int
    supervisor_retry_count: int
    supervisor_reflection_required: bool
    supervisor_think_streak: int
    supervisor_low_signal_rounds: int
    notes: List[str]
    raw_notes: List[str]
    evidence_facts: List[Dict[str, Any]]


class ResearcherState(TypedDict, total=False):
    """State used inside the researcher subgraph."""

    messages: List[Any]
    researcher_messages: List[Any]
    research_topic: str
    researcher_id: str
    role: str
    tool_call_iterations: int
    low_signal_search_streak: int
    skip_review_due_to_low_signal: bool
    researcher_retry_count: int
    review_count: int
    review_feedback: str
    last_review_decision: str
    in_repair_mode: bool
    repair_tool_calls_used: int
    compressed_research: str
    raw_notes: List[str]
    evidence_facts: List[Dict[str, Any]]


class ResearcherOutputState(TypedDict, total=False):
    """Output produced by the researcher subgraph."""

    compressed_research: str
    raw_notes: List[str]
    evidence_facts: List[Dict[str, Any]]
    signal_snapshot: Dict[str, Any]
    review_feedback: str
    last_review_decision: str
