"""Tests for core-quality modules and self-evolution safety gates."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from harness.approval_gate import approve_proposal, load_proposals, reject_proposal
from harness.budget_controller import BudgetController
from harness.code_evolver import (
    decide_patch_retention,
    evolve_patch_from_proposal,
    run_verification_command,
    validate_patch_safety,
    write_patch_file,
)
from harness.cost_meter import CostMeter
from harness.improvement_planner import build_improvement_proposals
from harness.judge_runner import diagnose_eval_result
from modules.claim_grounding_module import compute_claim_grounding_metrics
from modules.conflict_resolution_module import resolve_evidence_conflicts
from modules.research_plan_module import build_heuristic_research_plan
from modules.source_quality_module import score_source_quality, source_quality_scoring


def test_research_plan_preserves_intent_and_success_criteria() -> None:
    plan = build_heuristic_research_plan("分析 2026 年固态电池商业化风险和主要玩家")

    assert plan["intent"].startswith("分析 2026 年固态电池")
    assert plan["sub_questions"]
    assert "停止条件" in " ".join(plan["success_criteria"])


def test_source_quality_scores_authoritative_fresh_relevant_source() -> None:
    score = score_source_quality(
        {
            "url": "https://www.sec.gov/Archives/example",
            "title": "2026 annual filing",
            "published_at": "2026-03-01",
            "query": "annual filing",
        }
    )

    assert score.authority >= 0.85
    assert score.freshness >= 0.9
    assert score.composite >= 0.75


@pytest.mark.asyncio
async def test_source_quality_node_enriches_registry_and_facts() -> None:
    result = await source_quality_scoring(
        {
            "source_registry": [
                {"url": "https://www.sec.gov/example", "title": "2026 filing"}
            ],
            "evidence_facts": [
                {"claim": "Company filed in 2026", "source": "https://www.sec.gov/example"}
            ],
        },
        {},
    )

    assert result.goto == "conflict_resolution"
    assert result.update["source_registry"][0]["source_quality"]["authority"] >= 0.85
    assert result.update["evidence_facts"][0]["source_quality"]["authority"] >= 0.85


def test_claim_grounding_counts_supported_and_unsupported_claims() -> None:
    report = "QuantumScape 披露 2026 年测试数据。未支撑的新结论。"
    facts = [
        {
            "claim": "QuantumScape 披露 2026 年测试数据",
            "source": "https://example.com",
        }
    ]

    metrics = compute_claim_grounding_metrics(report, facts)

    assert metrics["supported_claim_count"] == 1
    assert metrics["unsupported_claim_count"] >= 1
    assert 0 < metrics["grounding_ratio"] < 1


def test_conflict_resolution_groups_conflicting_facts() -> None:
    conflicts = resolve_evidence_conflicts(
        [
            {
                "entity": "Company A",
                "claim": "Company A will mass produce in 2027",
                "source": "https://sec.gov/a",
            },
            {
                "entity": "Company A",
                "claim": "Company A may delay mass production until 2030",
                "source": "https://blog.example/a",
            },
        ]
    )

    assert conflicts
    assert conflicts[0]["entity"] == "Company A"
    assert conflicts[0]["preferred_source"] == "https://sec.gov/a"


def test_judge_and_planner_generate_small_proposals() -> None:
    diagnosis = diagnose_eval_result(
        {
            "report_id": "run-a",
            "metrics": {
                "overall_score": 45,
                "citation_grounding": 0.2,
                "source_quality": 0.4,
            },
            "failure_tags": ["citation_grounding_failure"],
        }
    )
    proposals = build_improvement_proposals(diagnosis)

    assert diagnosis.root_causes[0].tag == "citation_grounding_failure"
    assert 1 <= len(proposals) <= 3
    assert proposals[0].target_files


def test_judge_diagnoses_research_topic_drift_hard_fail() -> None:
    diagnosis = diagnose_eval_result(
        {
            "report_id": "run-drift",
            "metrics": {
                "overall_score": 64,
                "coverage": 0.44,
                "citation_grounding": 0.538,
                "source_quality": 1.0,
            },
            "failure_tags": ["research_topic_drift"],
            "hard_fail": True,
            "notes": ["疑似漂移子任务: 2016-2026 宏观因子解释力"],
        }
    )

    assert diagnosis.root_causes[0].tag == "research_topic_drift"
    assert diagnosis.root_causes[0].affected_files


def test_approval_gate_persists_approve_and_reject(tmp_path: Path) -> None:
    proposals_path = tmp_path / "proposals.jsonl"
    proposals_path.write_text(
        json.dumps(
            {
                "proposal_id": "proposal-1",
                "title": "Improve grounding",
                "status": "pending",
                "target_files": ["modules/claim_grounding_module.py"],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    approved = approve_proposal(proposals_path, "proposal-1", approver="tester")
    rejected = reject_proposal(proposals_path, "proposal-1", reason="too broad")
    proposals = load_proposals(proposals_path)

    assert approved.status == "approved"
    assert rejected.status == "rejected"
    assert proposals[0].status == "rejected"
    assert proposals[0].rejection_reason == "too broad"


def test_code_evolver_rejects_secret_and_test_bypass_changes() -> None:
    unsafe_patch = """
diff --git a/.env b/.env
--- a/.env
+++ b/.env
@@ -1 +1 @@
-TOKEN=old
+TOKEN=new
diff --git a/tests/test_example.py b/tests/test_example.py
deleted file mode 100644
"""

    result = validate_patch_safety(unsafe_patch)

    assert not result.allowed
    assert "secrets_or_environment" in result.reasons
    assert "test_deletion" in result.reasons


def test_code_evolver_writes_safe_patch_file(tmp_path: Path) -> None:
    patch_path = write_patch_file(
        patch_text=(
            "diff --git a/modules/example.py b/modules/example.py\n"
            "--- a/modules/example.py\n"
            "+++ b/modules/example.py\n"
            "@@ -1 +1 @@\n"
            "-old\n"
            "+new\n"
        ),
        output_dir=tmp_path,
        proposal_id="proposal-1",
    )

    assert patch_path.exists()
    assert patch_path.name == "proposal-1.patch"


def test_code_evolver_requires_approved_proposal(tmp_path: Path) -> None:
    proposals_path = tmp_path / "proposals.jsonl"
    proposals_path.write_text(
        json.dumps(
            {
                "proposal_id": "proposal-1",
                "title": "Improve grounding",
                "status": "pending",
                "target_files": ["modules/claim_grounding_module.py"],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(PermissionError):
        evolve_patch_from_proposal(
            proposals_path=proposals_path,
            proposal_id="proposal-1",
            patch_text="diff --git a/modules/a.py b/modules/a.py\n",
            output_dir=tmp_path / "patches",
        )

    approve_proposal(proposals_path, "proposal-1")
    patch_path = evolve_patch_from_proposal(
        proposals_path=proposals_path,
        proposal_id="proposal-1",
        patch_text="diff --git a/modules/a.py b/modules/a.py\n",
        output_dir=tmp_path / "patches",
    )
    assert patch_path.exists()


def test_code_evolver_decides_keep_or_rollback_from_regression_metrics() -> None:
    keep = decide_patch_retention(
        test_returncode=0,
        baseline_metrics={
            "overall_score": 70,
            "citation_grounding": 0.8,
            "source_quality": 0.7,
            "cost": 1.0,
            "latency_minutes": 10.0,
        },
        current_metrics={
            "overall_score": 73,
            "citation_grounding": 0.8,
            "source_quality": 0.72,
            "cost": 1.1,
            "latency_minutes": 11.0,
        },
    )
    rollback = decide_patch_retention(
        test_returncode=1,
        baseline_metrics={"overall_score": 70, "citation_grounding": 0.8, "source_quality": 0.7},
        current_metrics={"overall_score": 80, "citation_grounding": 0.9, "source_quality": 0.8},
    )

    assert keep.keep
    assert not rollback.keep
    assert "tests_failed" in rollback.reasons


def test_code_evolver_runs_verification_command() -> None:
    result = run_verification_command(["python3", "-c", "print('ok')"])

    assert result.returncode == 0
    assert result.stdout.strip() == "ok"


def test_cost_meter_and_budget_controller_record_limits(tmp_path: Path) -> None:
    meter = CostMeter(tmp_path / "cost.jsonl")
    meter.record(
        run_id="run-a",
        stage="judge",
        provider="openai",
        model="gpt-test",
        input_tokens=100,
        output_tokens=50,
        estimated_cost_usd=0.03,
        latency_ms=1200,
    )
    controller = BudgetController(per_task_max_usd=0.02, per_round_max_usd=1.0)

    records = meter.read_records()

    assert records[0].estimated_cost_usd == 0.03
    assert not controller.allow_task(records)


@pytest.mark.parametrize(
    "method,path",
    [
        ("get", "/api/v1/harness/runs/missing"),
        ("get", "/api/v1/harness/runs/missing/trace"),
        ("get", "/api/v1/harness/proposals"),
    ],
)
def test_harness_api_contracts_are_mounted(method: str, path: str) -> None:
    import main_fastapi

    client = TestClient(main_fastapi.app)
    response = getattr(client, method)(path)

    assert response.status_code in {200, 404}
