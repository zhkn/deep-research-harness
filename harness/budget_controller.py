"""Budget control for Harness runs.

Harness 预算控制。
"""

from __future__ import annotations

from harness.cost_meter import CostRecord


class BudgetController:
    """Simple hard-budget controller."""

    def __init__(
        self,
        *,
        per_task_max_usd: float = 0.2,
        per_round_max_usd: float = 5.0,
        max_llm_calls_per_task: int = 40,
    ) -> None:
        self.per_task_max_usd = float(per_task_max_usd)
        self.per_round_max_usd = float(per_round_max_usd)
        self.max_llm_calls_per_task = int(max_llm_calls_per_task)

    def task_cost(self, records: list[CostRecord]) -> float:
        """Return total task cost."""
        return round(sum(float(record.estimated_cost_usd or 0.0) for record in records), 6)

    def allow_task(self, records: list[CostRecord]) -> bool:
        """Return whether current task is within budget."""
        return (
            self.task_cost(records) <= self.per_task_max_usd
            and len(records) <= self.max_llm_calls_per_task
        )

    def allow_round(self, records: list[CostRecord]) -> bool:
        """Return whether current round is within budget."""
        return self.task_cost(records) <= self.per_round_max_usd
