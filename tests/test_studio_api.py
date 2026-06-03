"""Tests for Studio API endpoints."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient


def test_task_registry_and_report_endpoints_read_local_artifacts(
    tmp_path: Path, monkeypatch
) -> None:
    import main_fastapi

    runs_dir = tmp_path / "task_runs"
    run_dir = runs_dir / "20260530" / "001"
    run_dir.mkdir(parents=True)
    report_path = run_dir / "report.txt"
    metadata_path = run_dir / "task.json"
    report_path.write_text("Final research report", encoding="utf-8")
    metadata_path.write_text(
        json.dumps(
            {
                "task_id": "task-1",
                "topic": "固态电池",
                "status": "completed",
                "report_path": str(report_path),
            }
        ),
        encoding="utf-8",
    )
    (runs_dir / "registry.jsonl").write_text(
        json.dumps(
            {
                "task_id": "task-1",
                "topic": "固态电池",
                "status": "completed",
                "run_directory": str(run_dir),
                "metadata_path": str(metadata_path),
                "completed_at": "2026-05-30T00:00:00",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("TASK_RUNS_DIR", str(runs_dir))
    client = TestClient(main_fastapi.app)

    list_response = client.get("/api/v1/tasks")
    detail_response = client.get("/api/v1/tasks/task-1")
    report_response = client.get("/api/v1/tasks/task-1/report")

    assert list_response.status_code == 200
    assert list_response.json()["tasks"][0]["task_id"] == "task-1"
    assert detail_response.status_code == 200
    assert detail_response.json()["metadata"]["report_path"] == str(report_path)
    assert report_response.status_code == 200
    assert report_response.json()["report"] == "Final research report"


def test_task_endpoints_handle_empty_and_missing_resources(tmp_path: Path, monkeypatch) -> None:
    import main_fastapi

    monkeypatch.setenv("TASK_RUNS_DIR", str(tmp_path / "missing_task_runs"))
    client = TestClient(main_fastapi.app)

    assert client.get("/api/v1/tasks").json() == {"tasks": []}
    assert client.get("/api/v1/tasks/missing").status_code == 404
    assert client.get("/api/v1/tasks/missing/report").status_code == 404


def test_harness_artifacts_endpoint_returns_readable_run_outputs(
    tmp_path: Path, monkeypatch
) -> None:
    import main_fastapi

    run_id = "run-1"
    traces_dir = tmp_path / "traces"
    reports_dir = tmp_path / "reports"
    run_dir = traces_dir / run_id
    run_dir.mkdir(parents=True)
    (run_dir / "final_report.md").write_text("# Report", encoding="utf-8")
    (run_dir / "final_state.json").write_text('{"state": "ok"}', encoding="utf-8")
    (run_dir / "execution_summary.json").write_text(
        '{"task_id": "task-1"}', encoding="utf-8"
    )
    reports_dir.mkdir()
    (reports_dir / f"{run_id}.eval.json").write_text(
        '{"scores": {"overall_score": 88}}', encoding="utf-8"
    )
    (reports_dir / f"{run_id}.summary.md").write_text("summary", encoding="utf-8")
    monkeypatch.setenv("HARNESS_TRACES_DIR", str(traces_dir))
    monkeypatch.setenv("HARNESS_REPORTS_DIR", str(reports_dir))
    client = TestClient(main_fastapi.app)

    response = client.get(f"/api/v1/harness/runs/{run_id}/artifacts")

    assert response.status_code == 200
    payload = response.json()
    assert payload["run_id"] == run_id
    assert payload["final_report"] == "# Report"
    assert payload["final_state"]["state"] == "ok"
    assert payload["eval_result"]["scores"]["overall_score"] == 88
    assert payload["eval_summary"] == "summary"


def test_harness_artifacts_endpoint_returns_404_for_missing_run(
    tmp_path: Path, monkeypatch
) -> None:
    import main_fastapi

    monkeypatch.setenv("HARNESS_TRACES_DIR", str(tmp_path / "traces"))
    client = TestClient(main_fastapi.app)

    assert client.get("/api/v1/harness/runs/missing/artifacts").status_code == 404
