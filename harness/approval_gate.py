"""Human approval gate for self-evolution proposals.

自进化 proposal 的人工审批门禁。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pydantic import BaseModel, Field


class StoredProposal(BaseModel):
    """Proposal persisted in JSONL storage."""

    proposal_id: str
    title: str
    status: str = "pending"
    target_files: list[str] = Field(default_factory=list)
    approver: str = ""
    rejection_reason: str = ""


def load_proposals(path: Path | str) -> list[StoredProposal]:
    """Load proposals from JSONL."""
    proposal_path = Path(path)
    if not proposal_path.exists():
        return []
    proposals: list[StoredProposal] = []
    for raw_line in proposal_path.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        proposals.append(StoredProposal(**json.loads(raw_line)))
    return proposals


def save_proposals(path: Path | str, proposals: list[StoredProposal]) -> None:
    """Save proposals as JSONL."""
    proposal_path = Path(path)
    proposal_path.parent.mkdir(parents=True, exist_ok=True)
    proposal_path.write_text(
        "\n".join(json.dumps(item.model_dump(), ensure_ascii=False) for item in proposals) + ("\n" if proposals else ""),
        encoding="utf-8",
    )


def _update_status(
    path: Path | str,
    proposal_id: str,
    *,
    status: str,
    approver: str = "",
    reason: str = "",
) -> StoredProposal:
    proposals = load_proposals(path)
    for proposal in proposals:
        if proposal.proposal_id == proposal_id:
            proposal.status = status
            proposal.approver = approver
            proposal.rejection_reason = reason
            save_proposals(path, proposals)
            return proposal
    raise KeyError(f"Proposal not found: {proposal_id}")


def approve_proposal(path: Path | str, proposal_id: str, approver: str = "human") -> StoredProposal:
    """Approve one proposal."""
    return _update_status(path, proposal_id, status="approved", approver=approver)


def reject_proposal(path: Path | str, proposal_id: str, reason: str) -> StoredProposal:
    """Reject one proposal."""
    return _update_status(path, proposal_id, status="rejected", reason=reason)


def main() -> None:
    """CLI for proposal approval."""
    parser = argparse.ArgumentParser(description="Harness proposal approval gate.")
    parser.add_argument("action", choices=["list", "approve", "reject"])
    parser.add_argument("proposal_id", nargs="?")
    parser.add_argument("--path", default="evals/reports/proposals.jsonl")
    parser.add_argument("--reason", default="")
    args = parser.parse_args()
    if args.action == "list":
        print(json.dumps([item.model_dump() for item in load_proposals(args.path)], ensure_ascii=False, indent=2))
    elif args.action == "approve":
        print(approve_proposal(args.path, str(args.proposal_id)).model_dump_json())
    else:
        print(reject_proposal(args.path, str(args.proposal_id), args.reason).model_dump_json())


if __name__ == "__main__":
    main()
