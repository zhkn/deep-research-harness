"""FastAPI request and response schemas."""

from pydantic import BaseModel, Field, HttpUrl

from core.local_runtime_defaults import LOCAL_DEFAULT_MAX_RESEARCH_ROUNDS


class ResearchRequest(BaseModel):
    """研究任务请求模型 / Research task request model."""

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
    """研究任务响应模型 / Research task response model."""

    task_id: str
    status: str
    message: str


class WebhookPayload(BaseModel):
    """Webhook 载荷模型 / Webhook payload model."""

    task_id: str
    topic: str
    report: str
    status: str
    completed_at: str


class HarnessRunRequest(BaseModel):
    """Harness 批量运行请求模型 / Harness dataset run request."""

    dataset_path: str = Field(default="evals/datasets/smoke_5.jsonl")
    config_path: str = Field(default="configs/baseline.yaml")
    live: bool = Field(default=False)


class HarnessEvalRequest(BaseModel):
    """Harness 单次评测请求模型 / Harness single eval request."""

    run_id: str
    task_id: str
    topic: str
    log_path: str
    report_path: str


class ProposalRejectRequest(BaseModel):
    """Proposal 拒绝请求模型 / Proposal rejection request."""

    reason: str = Field(default="")

