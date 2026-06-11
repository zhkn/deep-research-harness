"""Research task routes and background runner."""

import logging
import os
import uuid
from datetime import datetime
from typing import Any

import aiohttp
from fastapi import APIRouter, BackgroundTasks, HTTPException
from langchain_core.messages import HumanMessage

from api.schemas import ResearchRequest, ResearchResponse, WebhookPayload
from core.local_runtime_defaults import LOCAL_DEFAULT_MAX_REACT_TOOL_CALLS
from core.task_artifacts import archive_task_run
from report.verification import report_text_looks_like_failure

router = APIRouter(prefix="/api/v1", tags=["research"])

_research_app: Any = None
_logger = logging.getLogger("DeepResearchService")
_log_dir = os.getenv("LOG_DIR", os.path.join(os.getcwd(), "logs"))


def configure_research_runtime(
    research_app: Any,
    logger: logging.Logger,
    log_dir: str,
) -> None:
    """注入研究运行时依赖 / Configure graph, logger, and log directory."""

    global _research_app, _logger, _log_dir
    _research_app = research_app
    _logger = logger
    _log_dir = log_dir


async def run_research_task(task_id: str, request: ResearchRequest) -> None:
    """后台执行 LangGraph 并交付 webhook / Run graph task and deliver webhook."""

    if _research_app is None:
        raise RuntimeError("research runtime is not configured")

    started_at = datetime.now()
    final_report = ""
    status = "completed"
    error_message = ""

    _logger.info("Task [%s] STARTED. Topic: %s", task_id, request.topic)

    async def deliver_webhook(report: str, task_status: str) -> None:
        payload = WebhookPayload(
            task_id=task_id,
            topic=request.topic,
            report=report,
            status=task_status,
            completed_at=datetime.now().isoformat(),
        )
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    str(request.webhook_url),
                    json=payload.model_dump(),
                    timeout=aiohttp.ClientTimeout(total=20),
                ) as response:
                    response_text = await response.text()
                    if response.status >= 400:
                        _logger.error(
                            "Task [%s] webhook delivery failed: status=%s body=%s",
                            task_id,
                            response.status,
                            response_text[:500],
                        )
                    else:
                        _logger.info(
                            "Task [%s] webhook delivered successfully: status=%s",
                            task_id,
                            response.status,
                        )
        except Exception as webhook_error:
            _logger.error("Task [%s] webhook delivery FAILED: %s", task_id, webhook_error)

    config = {
        "recursion_limit": 60,
        "configurable": {
            "thread_id": task_id,
            "webhook_url": str(request.webhook_url),
            "max_researcher_iterations": request.max_iterations,
            "max_concurrent_research_units": request.concurrent_units,
            "enable_context_pruning": True,
            "max_react_tool_calls": LOCAL_DEFAULT_MAX_REACT_TOOL_CALLS,
            "max_repair_tool_calls": 1,
            "max_researcher_tool_call_retries": 1,
            "llm_request_timeout_seconds": 75,
            "llm_request_timeout_retries": 0,
            "tool_call_timeout_seconds": 45,
            "search_tool_timeout_seconds": 180,
            "tool_call_timeout_retries": 0,
            "researcher_task_timeout_seconds": 420,
            "researcher_task_timeout_retries": 0,
            "max_research_review_attempts": 1,
            "review_soft_fail_max_rounds": 0,
            "compression_timeout_seconds": 75,
            "evidence_synthesis_timeout_seconds": 90,
            "evidence_synthesis_timeout_retries": 0,
            "compression_map_reduce_merge_batch_size": 2,
            "evidence_synthesis_reduce_facts_per_batch": 16,
            "evidence_synthesis_summary_batch_size": 2,
            "evidence_synthesis_coverage_clusters_per_batch": 30,
            "context_hot_size": 6,
            "context_prune_threshold": 0.25,
        },
    }
    inputs = {"messages": [HumanMessage(content=request.topic)]}

    try:
        result = await _research_app.ainvoke(inputs, config)
        final_report = str(result.get("final_report", "") or "")
        if report_text_looks_like_failure(final_report):
            _logger.error(
                "Task [%s] COMPLETED with degraded report output. final_report_length=%s",
                task_id,
                len(final_report),
            )
        else:
            _logger.info("Task [%s] COMPLETED successfully.", task_id)
        await deliver_webhook(final_report, status)
    except Exception as exc:
        status = "failed"
        error_message = str(exc)
        _logger.error("Task [%s] FAILED: %s", task_id, exc)
        await deliver_webhook(final_report, status)
    finally:
        completed_at = datetime.now()
        try:
            bundle = archive_task_run(
                task_id=task_id,
                topic=request.topic,
                status=status,
                started_at=started_at,
                completed_at=completed_at,
                report_content=final_report,
                log_dir=_log_dir,
                runs_dir=os.getenv(
                    "TASK_RUNS_DIR",
                    os.path.join(os.path.dirname(os.path.dirname(__file__)), "task_runs"),
                ),
                error_message=error_message,
                run_benchmark=os.getenv("AUTO_RUN_TASK_BENCHMARK", "true").lower()
                != "false",
                run_tests=os.getenv("AUTO_RUN_TASK_TESTS", "true").lower() != "false",
            )
            _logger.info(
                "Task [%s] artifacts archived: run_dir=%s sequence=%03d",
                task_id,
                bundle.run_directory,
                bundle.sequence,
            )
        except Exception as artifact_error:
            _logger.error("Task [%s] artifact archive FAILED: %s", task_id, artifact_error)


@router.post("/research", response_model=ResearchResponse, status_code=202)
async def submit_research(
    request: ResearchRequest,
    background_tasks: BackgroundTasks,
) -> ResearchResponse:
    """提交研究任务 / Submit an asynchronous research task."""

    if _research_app is None:
        raise HTTPException(status_code=503, detail="research runtime is not configured")

    task_id = str(uuid.uuid4())
    background_tasks.add_task(run_research_task, task_id, request)
    _logger.info("Task [%s] QUEUED. Topic: %s", task_id, request.topic)

    return ResearchResponse(
        task_id=task_id,
        status="accepted",
        message="Research task has been queued. Results will be sent to webhook.",
    )
