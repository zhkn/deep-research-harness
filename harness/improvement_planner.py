"""Generate bounded improvement proposals from judge diagnostics.

基于诊断结果生成小范围改进 proposal。
"""

from __future__ import annotations

from datetime import datetime, timezone

from pydantic import BaseModel, Field

from harness.judge_runner import JudgeDiagnosis


class ImprovementProposal(BaseModel):
    """One bounded improvement proposal."""

    proposal_id: str
    title: str
    target_files: list[str] = Field(default_factory=list)
    expected_gain: dict[str, float] = Field(default_factory=dict)
    risk: str = "low"
    status: str = "pending"


def build_improvement_proposals(diagnosis: JudgeDiagnosis) -> list[ImprovementProposal]:
    """Build at most three small proposals from root causes."""
    proposals: list[ImprovementProposal] = []
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    for index, cause in enumerate(diagnosis.root_causes[:3], start=1):
        if cause.tag == "no_major_failure_detected":
            continue
        proposals.append(
            ImprovementProposal(
                proposal_id=f"proposal-{stamp}-{index}",
                title=f"Improve {cause.tag.replace('_', ' ')}",
                target_files=list(cause.affected_files),
                expected_gain={cause.tag: 0.05},
                risk="medium" if len(cause.affected_files) > 1 else "low",
            )
        )
    return proposals
