"""LLM-as-Judge compatible deterministic diagnostics.

第一版使用规则诊断生成结构化根因，后续可替换为 LLM-as-Judge。
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class RootCause(BaseModel):
    """One diagnosed root cause."""

    tag: str
    evidence: str
    affected_files: list[str] = Field(default_factory=list)
    confidence: float = 0.7


class JudgeDiagnosis(BaseModel):
    """Structured diagnosis for one eval result."""

    report_id: str
    root_causes: list[RootCause] = Field(default_factory=list)


def diagnose_eval_result(eval_result: dict[str, Any]) -> JudgeDiagnosis:
    """Diagnose failures from eval metrics and failure tags."""
    metrics = eval_result.get("metrics") or {}
    tags = list(eval_result.get("failure_tags") or [])
    notes = list(eval_result.get("notes") or [])
    causes: list[RootCause] = []
    if "research_topic_drift" in tags:
        causes.append(
            RootCause(
                tag="research_topic_drift",
                evidence="; ".join(notes[:2]) or "failure_tags includes research_topic_drift",
                affected_files=[
                    "modules/research_plan_module.py",
                    "modules/supervisor_module.py",
                    "harness/eval_runner.py",
                ],
                confidence=0.86,
            )
        )
    if "citation_grounding_failure" in tags or float(metrics.get("citation_grounding", 1.0) or 0.0) < 0.5:
        causes.append(
            RootCause(
                tag="citation_grounding_failure",
                evidence=f"citation_grounding={metrics.get('citation_grounding', 0)}",
                affected_files=["modules/claim_grounding_module.py", "pipeline/final_report.py"],
                confidence=0.82,
            )
        )
    if float(metrics.get("source_quality", 1.0) or 0.0) < 0.6:
        causes.append(
            RootCause(
                tag="source_quality_failure",
                evidence=f"source_quality={metrics.get('source_quality', 0)}",
                affected_files=["modules/source_quality_module.py", "modules/evidence_module.py"],
                confidence=0.76,
            )
        )
    if float(metrics.get("coverage", 1.0) or 0.0) < 0.35:
        causes.append(
            RootCause(
                tag="coverage_failure",
                evidence=f"coverage={metrics.get('coverage', 0)}",
                affected_files=["modules/research_plan_module.py", "modules/evidence_module.py"],
                confidence=0.72,
            )
        )
    if eval_result.get("hard_fail") and not causes:
        causes.append(
            RootCause(
                tag="hard_fail_unclassified",
                evidence="; ".join(tags + notes[:1]) or "eval_result hard_fail=true",
                affected_files=["harness/eval_runner.py", "harness/judge_runner.py"],
                confidence=0.68,
            )
        )
    if not causes:
        causes.append(
            RootCause(
                tag="no_major_failure_detected",
                evidence="Rule-based diagnostics found no metric below threshold.",
                affected_files=[],
                confidence=0.6,
            )
        )
    return JudgeDiagnosis(
        report_id=str(eval_result.get("report_id") or eval_result.get("run_id") or ""),
        root_causes=causes[:3],
    )
