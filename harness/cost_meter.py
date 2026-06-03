"""Cost recording for Harness runs.

Harness 运行成本记录。
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel


class CostRecord(BaseModel):
    """One LLM or external-call cost record."""

    run_id: str
    task_id: str = ""
    stage: str
    provider: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    prompt_cache_hit_tokens: int = 0
    prompt_cache_miss_tokens: int = 0
    estimated_cost_usd: float = 0.0
    latency_ms: int = 0
    request_id: str = ""


class CostMeter:
    """Append-only cost recorder."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)

    def record(self, **kwargs: object) -> CostRecord:
        """Append one cost record."""
        record = CostRecord(**kwargs)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record.model_dump(), ensure_ascii=False) + "\n")
        return record

    def read_records(self) -> list[CostRecord]:
        """Read all cost records."""
        if not self.path.exists():
            return []
        return [
            CostRecord(**json.loads(line))
            for line in self.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
