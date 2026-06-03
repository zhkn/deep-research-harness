"""Harness API routes."""

import json
import os
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException

from api.schemas import HarnessEvalRequest, HarnessRunRequest, ProposalRejectRequest
from harness.approval_gate import approve_proposal, load_proposals, reject_proposal
from harness.eval_runner import run_eval_for_artifacts
from harness.run_manager import run_dataset_once_async

router = APIRouter(prefix="/api/v1/harness", tags=["harness"])


def _harness_run_dir(run_id: str) -> Path:
    return Path(os.getenv("HARNESS_TRACES_DIR", "traces/runs")) / run_id


def _proposal_path() -> Path:
    return Path(os.getenv("HARNESS_PROPOSALS_PATH", "evals/reports/proposals.jsonl"))


def _read_json_file(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8") or "{}")
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=500, detail=f"invalid json artifact: {path.name}") from exc


def _read_optional_json(path: Path) -> Any:
    if not path.exists():
        return None
    return _read_json_file(path)


def _read_optional_text(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8")


@router.post("/runs")
async def submit_harness_run(request: HarnessRunRequest) -> dict[str, Any]:
    """启动一次 Harness dataset run / Start one harness dataset run."""

    summary = await run_dataset_once_async(
        dataset_path=request.dataset_path,
        config_path=request.config_path,
        traces_dir=os.getenv("HARNESS_TRACES_DIR", "traces/runs"),
        reports_dir=os.getenv("HARNESS_REPORTS_DIR", "evals/reports"),
        use_fixtures_only=not request.live,
    )
    return summary.model_dump()


@router.get("/runs")
async def list_harness_runs() -> dict[str, Any]:
    """列出本地 Harness run / List local harness runs."""

    root = Path(os.getenv("HARNESS_TRACES_DIR", "traces/runs"))
    if not root.exists():
        return {"runs": []}
    runs = [
        {"run_id": path.name, "run_directory": str(path)}
        for path in sorted(root.iterdir())
        if path.is_dir()
    ]
    return {"runs": runs}


@router.get("/runs/{run_id}")
async def get_harness_run(run_id: str) -> dict[str, Any]:
    """读取 Harness run summary / Read harness run summary."""

    summary_path = _harness_run_dir(run_id) / "execution_summary.json"
    if not summary_path.exists():
        raise HTTPException(status_code=404, detail="harness run not found")
    return json.loads(summary_path.read_text(encoding="utf-8"))


@router.get("/runs/{run_id}/artifacts")
async def get_harness_artifacts(run_id: str) -> dict[str, Any]:
    """读取 Harness run artifacts / Read harness run artifacts."""

    run_dir = _harness_run_dir(run_id)
    if not run_dir.exists():
        raise HTTPException(status_code=404, detail="harness run not found")
    reports_dir = Path(os.getenv("HARNESS_REPORTS_DIR", "evals/reports"))
    return {
        "run_id": run_id,
        "run_directory": str(run_dir),
        "final_report": _read_optional_text(run_dir / "final_report.md"),
        "final_state": _read_optional_json(run_dir / "final_state.json"),
        "execution_summary": _read_optional_json(run_dir / "execution_summary.json"),
        "eval_result": _read_optional_json(reports_dir / f"{run_id}.eval.json"),
        "eval_summary": _read_optional_text(reports_dir / f"{run_id}.summary.md"),
        "paths": {
            "final_report": str(run_dir / "final_report.md"),
            "final_state": str(run_dir / "final_state.json"),
            "execution_summary": str(run_dir / "execution_summary.json"),
            "eval_json": str(reports_dir / f"{run_id}.eval.json"),
            "eval_summary": str(reports_dir / f"{run_id}.summary.md"),
        },
    }


@router.get("/runs/{run_id}/trace")
async def get_harness_trace(run_id: str) -> dict[str, Any]:
    """读取 Harness trace / Read harness trace."""

    trace_path = _harness_run_dir(run_id) / "trace.jsonl"
    if not trace_path.exists():
        raise HTTPException(status_code=404, detail="harness trace not found")
    events = [
        json.loads(line)
        for line in trace_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return {"run_id": run_id, "events": events}


@router.post("/evals/run")
async def run_harness_eval(request: HarnessEvalRequest) -> dict[str, Any]:
    """运行 Harness eval / Run harness eval for existing artifacts."""

    result = run_eval_for_artifacts(
        run_id=request.run_id,
        task_id=request.task_id,
        topic=request.topic,
        log_path=request.log_path,
        report_path=request.report_path,
        reports_dir=os.getenv("HARNESS_REPORTS_DIR", "evals/reports"),
    )
    return result.model_dump()


@router.get("/proposals")
async def list_harness_proposals() -> dict[str, Any]:
    """列出 Harness proposals / List harness proposals."""

    return {"proposals": [proposal.model_dump() for proposal in load_proposals(_proposal_path())]}


@router.post("/proposals/{proposal_id}/approve")
async def approve_harness_proposal(proposal_id: str) -> dict[str, Any]:
    """审批 proposal / Approve one proposal."""

    try:
        proposal = approve_proposal(_proposal_path(), proposal_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="proposal not found")
    return proposal.model_dump()


@router.post("/proposals/{proposal_id}/reject")
async def reject_harness_proposal(
    proposal_id: str,
    request: ProposalRejectRequest,
) -> dict[str, Any]:
    """拒绝 proposal / Reject one proposal."""

    try:
        proposal = reject_proposal(_proposal_path(), proposal_id, request.reason)
    except KeyError:
        raise HTTPException(status_code=404, detail="proposal not found")
    return proposal.model_dump()

