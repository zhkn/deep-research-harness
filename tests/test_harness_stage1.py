"""Tests for the self-evolving harness stage 1 runtime."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pytest

from harness.evolution_loop import load_harness_environment
from harness.eval_runner import compare_eval_results, run_eval_for_artifacts
from harness.run_manager import load_eval_dataset, run_dataset_once, run_dataset_once_async
from harness.schemas import EvalTask, TraceEvent
from harness.trace_collector import collect_trace_events_from_log


def test_trace_event_serializes_datetime_and_payload() -> None:
    event = TraceEvent(
        run_id="run-1",
        task_id="task-1",
        ts=datetime(2026, 5, 30, tzinfo=timezone.utc),
        stage="researcher",
        event_type="tool_call",
        agent="researcher-1",
        input={"query": "solid state battery"},
        output={"status": "ok"},
        metrics={"url_count": 3},
    )

    payload = event.model_dump(mode="json")

    assert payload["run_id"] == "run-1"
    assert payload["ts"] == "2026-05-30T00:00:00Z"
    assert payload["metrics"]["url_count"] == 3


def test_load_eval_dataset_reads_jsonl_tasks(tmp_path: Path) -> None:
    dataset = tmp_path / "smoke.jsonl"
    dataset.write_text(
        json.dumps(
            {
                "task_id": "task-a",
                "topic": "固态电池商业化路线图",
                "expected_delivery_mode": "standard_report",
                "metadata": {"tier": "smoke"},
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    tasks = load_eval_dataset(dataset)

    assert tasks == [
        EvalTask(
            task_id="task-a",
            topic="固态电池商业化路线图",
            expected_delivery_mode="standard_report",
            metadata={"tier": "smoke"},
        )
    ]


def test_harness_cli_loads_dotenv_like_backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text("OPENAI_API_KEY=from-dotenv\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    loaded = load_harness_environment()

    assert loaded is True
    assert os.environ["OPENAI_API_KEY"] == "from-dotenv"


def test_collect_trace_events_from_existing_log_prefixes() -> None:
    log_text = """
2026-05-30 10:00:00,000 - INFO - TRACE_SUPERVISOR_DISPATCH {"event":"dispatch","researcher_id":"1","role":"general","task_id":"task-a","topic_excerpt":"固态电池"}
2026-05-30 10:00:01,000 - INFO - TRACE_RESEARCHER {"phase":"enter","researcher_id":"1","role":"general","task_id":"task-a"}
2026-05-30 10:00:02,000 - INFO - TRACE_TOOL_CALL {"event":"finish","tool_name":"tavily_search","tool_call_id":"call-1","iteration":1,"researcher_id":"1","role":"general","task_id":"task-a","status":"ok","url_count":2}
""".strip()

    events = collect_trace_events_from_log(log_text, run_id="run-a")

    assert [event.event_type for event in events] == [
        "metric",
        "node_start",
        "tool_result",
    ]
    assert events[0].stage == "research_supervisor"
    assert events[2].metrics["url_count"] == 2


def test_eval_runner_writes_standard_report_files(tmp_path: Path) -> None:
    run_dir = tmp_path / "traces" / "runs" / "run-a"
    report_path = run_dir / "final_report.md"
    log_path = run_dir / "logs.txt"
    report_path.parent.mkdir(parents=True)
    report_path.write_text(
        "# 固态电池研究\n\n正文包含事实 [1]。\n\n## References\n\n[1] [Source](https://example.com)\n",
        encoding="utf-8",
    )
    log_path.write_text(
        "2026-05-30 10:00:00,000 - INFO - delivery_decision result: mode=standard_report search_failure_hits=0\n",
        encoding="utf-8",
    )

    result = run_eval_for_artifacts(
        run_id="run-a",
        task_id="task-a",
        topic="固态电池研究",
        log_path=log_path,
        report_path=report_path,
        reports_dir=tmp_path / "evals" / "reports",
    )

    assert result.report_id == "run-a"
    assert result.metrics["overall_score"] >= 0
    assert Path(result.output_json_path).exists()
    assert Path(result.output_summary_path).exists()


def test_compare_eval_results_outputs_dimension_diffs() -> None:
    diff = compare_eval_results(
        {
            "report_id": "before",
            "metrics": {"overall_score": 70, "citation_grounding": 0.5, "source_quality": 0.7},
        },
        {
            "report_id": "after",
            "metrics": {"overall_score": 75, "citation_grounding": 0.6, "source_quality": 0.65},
        },
    )

    assert diff["overall_score_delta"] == 5
    assert diff["dimension_deltas"]["citation_grounding"] == 0.1
    assert diff["regressions"] == ["source_quality"]


def test_run_dataset_once_archives_fixture_artifacts(tmp_path: Path) -> None:
    source_report = tmp_path / "source_report.md"
    source_log = tmp_path / "source.log"
    source_report.write_text(
        "# 测试报告\n\n正文 [1]。\n\n## References\n\n[1] [Source](https://example.com)\n",
        encoding="utf-8",
    )
    source_log.write_text(
        '2026-05-30 10:00:00,000 - INFO - TRACE_RESEARCHER {"phase":"enter","researcher_id":"1","role":"general","task_id":"task-fixture"}\n',
        encoding="utf-8",
    )
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text(
        json.dumps(
            {
                "task_id": "task-fixture",
                "topic": "测试任务",
                "fixture_report_path": str(source_report),
                "fixture_log_path": str(source_log),
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    summary = run_dataset_once(
        dataset_path=dataset,
        config_path=None,
        traces_dir=tmp_path / "traces" / "runs",
        reports_dir=tmp_path / "evals" / "reports",
    )

    run_id = summary.run_ids[0]
    run_dir = tmp_path / "traces" / "runs" / run_id
    assert (run_dir / "trace.jsonl").exists()
    assert (run_dir / "final_report.md").exists()
    assert (run_dir / "final_state.json").exists()
    assert (run_dir / "execution_summary.json").exists()
    assert (tmp_path / "evals" / "reports" / f"{run_id}.eval.json").exists()


@pytest.mark.asyncio
async def test_run_dataset_once_async_executes_live_graph_when_no_fixture(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text(
        json.dumps({"task_id": "task-live", "topic": "实时研究任务"}, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )

    class FakeGraph:
        async def ainvoke(self, inputs, config):
            assert inputs["messages"][0].content == "实时研究任务"
            assert config["configurable"]["thread_id"] == "task-live"
            return {
                "final_report": "# 实时研究任务\n\n正文 [1]。\n\n## References\n\n[1] [Source](https://example.com)\n",
                "evidence_facts": [{"claim": "正文", "source": "https://example.com"}],
            }

    summary = await run_dataset_once_async(
        dataset_path=dataset,
        config_path=None,
        traces_dir=tmp_path / "traces" / "runs",
        reports_dir=tmp_path / "evals" / "reports",
        graph=FakeGraph(),
        use_fixtures_only=False,
    )

    run_id = summary.run_ids[0]
    run_dir = tmp_path / "traces" / "runs" / run_id
    state = json.loads((run_dir / "final_state.json").read_text(encoding="utf-8"))
    assert state["result"]["evidence_facts"][0]["source"] == "https://example.com"
    assert (run_dir / "final_report.md").read_text(encoding="utf-8").startswith("# 实时研究任务")
