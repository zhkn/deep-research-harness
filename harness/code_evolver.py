"""Patch safety checks for the code evolver.

代码进化器的 patch 安全边界。
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from pydantic import BaseModel, Field

from harness.approval_gate import load_proposals


class PatchSafetyResult(BaseModel):
    """Patch safety validation result."""

    allowed: bool
    reasons: list[str] = Field(default_factory=list)
    touched_files: list[str] = Field(default_factory=list)


class PatchRetentionDecision(BaseModel):
    """Keep-or-rollback decision after tests and regression eval."""

    keep: bool
    reasons: list[str] = Field(default_factory=list)
    metrics: dict[str, float] = Field(default_factory=dict)


class VerificationResult(BaseModel):
    """Result from a test or verification command."""

    command: list[str]
    returncode: int
    stdout: str = ""
    stderr: str = ""


SECRET_PATTERNS = re.compile(r"(^|\s)(\.env|.*secret.*|.*credential.*|.*token.*)(\s|$)", re.IGNORECASE)


def _extract_touched_files(patch_text: str) -> list[str]:
    files: list[str] = []
    for match in re.finditer(r"^diff --git a/(.*?) b/(.*?)$", patch_text, flags=re.MULTILINE):
        files.append(match.group(2))
    return files


def validate_patch_safety(patch_text: str, max_files: int = 8, max_changed_lines: int = 600) -> PatchSafetyResult:
    """Validate patch safety before apply."""
    text = str(patch_text or "")
    files = _extract_touched_files(text)
    reasons: list[str] = []
    if any(SECRET_PATTERNS.search(path) or path.startswith(".env") for path in files):
        reasons.append("secrets_or_environment")
    if "deleted file mode" in text and any(path.startswith("tests/") for path in files):
        reasons.append("test_deletion")
    if re.search(r"pytest\.skip|return\s+0\s*#\s*skip|AUTO_RUN_TASK_TESTS.*false", text):
        reasons.append("test_or_eval_bypass")
    if len(files) > max_files:
        reasons.append("too_many_files")
    changed_lines = sum(1 for line in text.splitlines() if line.startswith(("+", "-")) and not line.startswith(("+++", "---")))
    if changed_lines > max_changed_lines:
        reasons.append("too_many_changed_lines")
    return PatchSafetyResult(allowed=not reasons, reasons=reasons, touched_files=files)


def write_patch_file(
    *,
    patch_text: str,
    output_dir: Path | str = "evals/reports/patches",
    proposal_id: str,
) -> Path:
    """Write a safe patch file for human review."""
    safety = validate_patch_safety(patch_text)
    if not safety.allowed:
        raise ValueError(f"Unsafe patch rejected: {', '.join(safety.reasons)}")
    safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(proposal_id or "proposal")).strip("-")
    path = Path(output_dir) / f"{safe_id or 'proposal'}.patch"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(patch_text or ""), encoding="utf-8")
    return path


def evolve_patch_from_proposal(
    *,
    proposals_path: Path | str,
    proposal_id: str,
    patch_text: str,
    output_dir: Path | str = "evals/reports/patches",
) -> Path:
    """Generate a patch file only after human approval."""
    proposals = load_proposals(proposals_path)
    proposal = next(
        (item for item in proposals if item.proposal_id == proposal_id),
        None,
    )
    if proposal is None:
        raise KeyError(f"Proposal not found: {proposal_id}")
    if proposal.status != "approved":
        raise PermissionError(f"Proposal is not approved: {proposal_id}")
    return write_patch_file(
        patch_text=patch_text,
        output_dir=output_dir,
        proposal_id=proposal_id,
    )


def decide_patch_retention(
    *,
    test_returncode: int,
    baseline_metrics: dict[str, float],
    current_metrics: dict[str, float],
    min_overall_gain_ratio: float = 0.03,
    max_cost_increase_ratio: float = 0.25,
    max_latency_increase_ratio: float = 0.30,
) -> PatchRetentionDecision:
    """Decide whether a patch should be kept after regression eval."""
    reasons: list[str] = []
    if int(test_returncode) != 0:
        reasons.append("tests_failed")

    baseline_overall = float(baseline_metrics.get("overall_score", 0.0) or 0.0)
    current_overall = float(current_metrics.get("overall_score", 0.0) or 0.0)
    required_gain = baseline_overall * float(min_overall_gain_ratio)
    if current_overall - baseline_overall < required_gain:
        reasons.append("overall_score_gain_below_threshold")

    for metric_name in ("citation_grounding", "source_quality"):
        if float(current_metrics.get(metric_name, 0.0) or 0.0) < float(
            baseline_metrics.get(metric_name, 0.0) or 0.0
        ):
            reasons.append(f"{metric_name}_regressed")

    baseline_cost = float(baseline_metrics.get("cost", 0.0) or 0.0)
    current_cost = float(current_metrics.get("cost", 0.0) or 0.0)
    if baseline_cost > 0 and current_cost > baseline_cost * (1.0 + max_cost_increase_ratio):
        reasons.append("cost_increase_too_high")

    baseline_latency = float(baseline_metrics.get("latency_minutes", 0.0) or 0.0)
    current_latency = float(current_metrics.get("latency_minutes", 0.0) or 0.0)
    if baseline_latency > 0 and current_latency > baseline_latency * (1.0 + max_latency_increase_ratio):
        reasons.append("latency_increase_too_high")

    return PatchRetentionDecision(
        keep=not reasons,
        reasons=reasons,
        metrics={
            "overall_score_delta": round(current_overall - baseline_overall, 6),
            "required_overall_gain": round(required_gain, 6),
        },
    )


def run_verification_command(
    command: list[str],
    *,
    cwd: Path | str | None = None,
) -> VerificationResult:
    """Run a verification command and capture its output."""
    completed = subprocess.run(
        command,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        check=False,
    )
    return VerificationResult(
        command=list(command),
        returncode=int(completed.returncode),
        stdout=completed.stdout or "",
        stderr=completed.stderr or "",
    )
