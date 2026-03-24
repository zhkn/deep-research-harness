"""
FastAPI Service for Deep Research Agent.
无状态、Fire-and-Forget 异步计算服务。
"""

import uuid
import logging
import sys
import os
from datetime import datetime
from fastapi import FastAPI, BackgroundTasks, HTTPException
from pydantic import BaseModel, HttpUrl, Field
from typing import Any
import aiohttp
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

# 加载环境变量
load_dotenv()

from core.local_runtime_defaults import (
    LOCAL_DEFAULT_MAX_REACT_TOOL_CALLS,
    LOCAL_DEFAULT_MAX_RESEARCH_ROUNDS,
)
from core.task_artifacts import archive_task_run
from report_generation_utils import report_text_looks_like_failure

# 禁用 LangSmith 追踪
os.environ["LANGCHAIN_TRACING_V2"] = "false"

log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
log_dir = os.getenv("LOG_DIR", os.path.join(os.path.dirname(__file__), "logs"))

try:
    os.makedirs(log_dir, exist_ok=True)
except OSError:
    pass

log_file = os.path.join(log_dir, "deep_research_service.log")

logger = logging.getLogger("DeepResearchService")
logger.setLevel(logging.INFO)

try:
    file_handler = logging.FileHandler(log_file, encoding="utf-8", mode="a")
    file_handler.setFormatter(logging.Formatter(log_format))
    logger.addHandler(file_handler)
except (OSError, FileNotFoundError):
    pass

console_handler = logging.StreamHandler(sys.stdout)
console_handler.setFormatter(logging.Formatter(log_format))
logger.addHandler(console_handler)

# 导入图构建器
from core import compile_graph

app = FastAPI(
    title="Deep Research Background Service",
    description="无状态深度研究代理服务 - Fire-and-Forget模式",
    version="1.0.0",
)

# 全局编译图（使用内存存储，无状态）
# 这样做的好处是图对象复用，减少开销
research_app = compile_graph()
logger.info("Research graph compiled successfully.")


# === 请求模型 ===
class ResearchRequest(BaseModel):
    """研究任务请求模型"""

    topic: str = Field(..., description="研究主题", min_length=1)
    webhook_url: HttpUrl = Field(..., description="Webhook回调地址")
    max_iterations: int = Field(
        default=LOCAL_DEFAULT_MAX_RESEARCH_ROUNDS,
        ge=1,
        le=20,
        description="最大研究迭代次数",
    )
    concurrent_units: int = Field(default=5, ge=1, le=10, description="并发研究员数量")


class ResearchResponse(BaseModel):
    """研究任务响应模型"""

    task_id: str
    status: str
    message: str


class WebhookPayload(BaseModel):
    """Webhook 载荷模型"""

    task_id: str
    topic: str
    report: str
    status: str
    completed_at: str


# === 后台任务逻辑 ===
async def run_research_task(task_id: str, request: ResearchRequest):
    """
    后台执行 LangGraph，完成后自动触发 Webhook。

    Args:
        task_id: 任务唯一标识符
        request: 研究请求对象
    """
    started_at = datetime.now()
    final_report = ""
    status = "completed"
    error_message = ""

    logger.info(f"Task [{task_id}] STARTED. Topic: {request.topic}")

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
                        logger.error(
                            "Task [%s] webhook delivery failed: status=%s body=%s",
                            task_id,
                            response.status,
                            response_text[:500],
                        )
                    else:
                        logger.info(
                            "Task [%s] webhook delivered successfully: status=%s",
                            task_id,
                            response.status,
                        )
        except Exception as webhook_error:
            logger.error(f"Task [{task_id}] webhook delivery FAILED: {webhook_error}")

    # 构造 LangGraph 配置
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
            "search_tool_timeout_seconds": 90,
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
        }
    }

    inputs = {"messages": [HumanMessage(content=request.topic)]}

    try:
        # 直接调用 ainvoke (非流式，直到结束)
        result = await research_app.ainvoke(inputs, config)
        final_report = str(result.get("final_report", "") or "")
        if report_text_looks_like_failure(final_report):
            logger.error(
                f"Task [{task_id}] COMPLETED with degraded report output. "
                f"final_report_length={len(final_report)}"
            )
        else:
            logger.info(f"Task [{task_id}] COMPLETED successfully.")
        await deliver_webhook(final_report, status)

    except Exception as e:
        status = "failed"
        error_message = str(e)
        logger.error(f"Task [{task_id}] FAILED: {e}")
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
                log_dir=log_dir,
                runs_dir=os.getenv(
                    "TASK_RUNS_DIR",
                    os.path.join(os.path.dirname(__file__), "task_runs"),
                ),
                error_message=error_message,
                run_benchmark=os.getenv("AUTO_RUN_TASK_BENCHMARK", "true").lower() != "false",
                run_tests=os.getenv("AUTO_RUN_TASK_TESTS", "true").lower() != "false",
            )
            logger.info(
                f"Task [{task_id}] artifacts archived: run_dir={bundle.run_directory} "
                f"sequence={bundle.sequence:03d}"
            )
        except Exception as artifact_error:
            logger.error(
                f"Task [{task_id}] artifact archive FAILED: {artifact_error}"
            )


# === API 接口 ===
@app.post("/api/v1/research", response_model=ResearchResponse, status_code=202)
async def submit_research(request: ResearchRequest, background_tasks: BackgroundTasks):
    """
    提交研究任务。

    返回 202 Accepted 和 task_id。
    结果将异步推送至 webhook_url。

    Args:
        request: 研究请求对象
        background_tasks: FastAPI 后台任务管理器

    Returns:
        ResearchResponse: 包含 task_id 的响应
    """
    task_id = str(uuid.uuid4())

    # 将任务加入 FastAPI 后台队列
    background_tasks.add_task(run_research_task, task_id, request)

    logger.info(f"Task [{task_id}] QUEUED. Topic: {request.topic}")

    return ResearchResponse(
        task_id=task_id,
        status="accepted",
        message=f"Research task has been queued. Results will be sent to webhook.",
    )


@app.get("/health")
async def health_check():
    """健康检查接口"""
    return {"status": "healthy", "service": "deep-research-service"}


@app.get("/")
async def root():
    """根路径"""
    return {
        "service": "Deep Research Service",
        "version": "1.0.0",
        "endpoints": {"submit": "/api/v1/research", "health": "/health"},
    }


if __name__ == "__main__":
    import uvicorn

    # 从环境变量读取配置
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "5000"))

    logger.info(f"Starting server on {host}:{port}")

    uvicorn.run(app, host=host, port=port, log_level="info")
