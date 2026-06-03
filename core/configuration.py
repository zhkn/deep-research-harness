"""Configuration management for the Open Deep Research system."""

import os
from enum import Enum
from typing import Any, List, Optional

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, ConfigDict, Field as PydanticField, field_validator


def Field(*args: Any, **kwargs: Any) -> Any:
    """兼容旧版 Field 参数并迁移到 json_schema_extra。

    Compatibility wrapper to migrate deprecated Field extras to json_schema_extra.
    """
    metadata = kwargs.pop("metadata", None)
    optional = kwargs.pop("optional", None)
    json_schema_extra = kwargs.pop("json_schema_extra", None)

    extra: dict[str, Any] = {}
    if metadata:
        extra.update(metadata)
    if optional is not None:
        extra["optional"] = optional
    if json_schema_extra:
        extra.update(json_schema_extra)
    if extra:
        kwargs["json_schema_extra"] = extra

    return PydanticField(*args, **kwargs)


class SearchAPI(Enum):
    """Enumeration of available search API providers."""

    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    TAVILY = "tavily"
    BING = "bing"
    BAIDU = "baidu"
    BOCHA = "bocha"
    GLM = "glm"
    SOUGOU = "sougou"
    NONE = "none"


class MCPConfig(BaseModel):
    """Configuration for Model Context Protocol (MCP) servers."""

    url: Optional[str] = Field(
        default=None,
        optional=True,
    )
    """The URL of the MCP server"""
    tools: Optional[List[str]] = Field(
        default=None,
        optional=True,
    )
    """The tools to make available to the LLM"""
    auth_required: Optional[bool] = Field(
        default=False,
        optional=True,
    )
    """Whether the MCP server requires authentication"""


class Configuration(BaseModel):
    """Main configuration class for the Deep Research agent."""

    # General Configuration
    max_structured_output_retries: int = Field(
        default=1,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 1,
                "min": 1,
                "max": 10,
                "description": "Maximum number of retries for structured output calls from models",
            }
        },
    )
    allow_clarification: bool = Field(
        default=False,
        metadata={
            "x_oap_ui_config": {
                "type": "boolean",
                "default": True,
                "description": "Whether to allow the researcher to ask the user clarifying questions before starting research",
            }
        },
    )
    max_concurrent_research_units: int = Field(
        default=5,
        metadata={
            "x_oap_ui_config": {
                "type": "slider",
                "default": 5,
                "min": 1,
                "max": 20,
                "step": 1,
                "description": "Maximum number of research units to run concurrently. This will allow the researcher to use multiple sub-agents to conduct research. Note: with more concurrency, you may run into rate limits.",
            }
        },
    )
    # Research Configuration
    search_api: SearchAPI = Field(
        default=SearchAPI.TAVILY,
        metadata={
            "x_oap_ui_config": {
                "type": "select",
                "default": "tavily",
                "description": "Search API to use for research. NOTE: Make sure your Researcher Model supports the selected search API.",
                "options": [
                    {"label": "Tavily", "value": SearchAPI.TAVILY.value},
                    {"label": "JDCloud Bing", "value": SearchAPI.BING.value},
                    {"label": "JDCloud Baidu", "value": SearchAPI.BAIDU.value},
                    {"label": "JDCloud Bocha", "value": SearchAPI.BOCHA.value},
                    {"label": "JDCloud GLM", "value": SearchAPI.GLM.value},
                    {"label": "JDCloud Sougou", "value": SearchAPI.SOUGOU.value},
                    {
                        "label": "OpenAI Native Web Search",
                        "value": SearchAPI.OPENAI.value,
                    },
                    {
                        "label": "Anthropic Native Web Search",
                        "value": SearchAPI.ANTHROPIC.value,
                    },
                    {"label": "None", "value": SearchAPI.NONE.value},
                ],
            }
        },
    )
    max_researcher_iterations: int = Field(
        default=7,
        metadata={
            "x_oap_ui_config": {
                "type": "slider",
                "default": 3,
                "min": 1,
                "max": 10,
                "step": 1,
                "description": "Maximum number of research iterations for the Research Supervisor. This is the number of times the Research Supervisor will reflect on the research and ask follow-up questions.",
            }
        },
    )
    max_react_tool_calls: int = Field(
        default=7,
        metadata={
            "x_oap_ui_config": {
                "type": "slider",
                "default": 5,
                "min": 1,
                "max": 20,
                "step": 1,
                "description": "Maximum number of tool calling iterations to make in a single researcher step.",
            }
        },
    )
    max_repair_tool_calls: int = Field(
        default=2,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 2,
                "min": 0,
                "max": 10,
                "description": "Additional tool calling iterations allowed after review failure when the main tool budget is exhausted.",
            }
        },
    )
    max_researcher_tool_call_retries: int = Field(
        default=3,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 3,
                "min": 1,
                "max": 10,
                "description": "Maximum retry attempts for researcher when no tool calls are returned. Researcher must make tool calls in every round per architectural design.",
            }
        },
    )
    # Model Configuration
    summarization_model: str = Field(
        default="openai:" + os.environ.get("SUPER_LITE_MODEL_NAME", ""),
        metadata={
            "x_oap_ui_config": {
                "type": "text",
                "default": "openai:" + os.environ.get("SUPER_LITE_MODEL_NAME", ""),
                "description": "Model for summarizing research results from Tavily search results",
            }
        },
    )
    summarization_model_max_tokens: int = Field(
        default=8192,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 8192,
                "description": "Maximum output tokens for summarization model",
            }
        },
    )
    summarization_timeout_seconds: int = Field(
        default=300,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 300,
                "min": 10,
                "max": 600,
                "description": "网页总结超时时间（秒） / Summarization timeout (seconds)",
            }
        },
    )
    max_content_length: int = Field(
        default=100000,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 100000,
                "min": 1000,
                "max": 200000,
                "description": "Maximum character length for webpage content before summarization",
            }
        },
    )
    max_input_tokens: int = Field(
        default=220000,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 220000,
                "min": 1000,
                "max": 240000,
                "description": "Maximum input tokens for summarization (includes safety margin). Set lower than model's actual context limit.",
            }
        },
    )
    research_model: str = Field(
        default="openai:" + os.environ.get("MODEL_NAME", ""),
        metadata={
            "x_oap_ui_config": {
                "type": "text",
                "default": "openai:" + os.environ.get("MODEL_NAME", ""),
                "description": "Model for conducting research. NOTE: Make sure your Researcher Model supports the selected search API.",
            }
        },
    )
    research_model_max_tokens: int = Field(
        default=10000,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 10000,
                "description": "Maximum output tokens for research model",
            }
        },
    )
    compression_model: str = Field(
        default="openai:" + os.environ.get("LITE_MODEL_NAME", ""),
        metadata={
            "x_oap_ui_config": {
                "type": "text",
                "default": "openai:" + os.environ.get("LITE_MODEL_NAME", ""),
                "description": "Model for compressing research findings from sub-agents. NOTE: Make sure your Compression Model supports the selected search API.",
            }
        },
    )
    compression_model_max_tokens: int = Field(
        default=8192,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 8192,
                "description": "Maximum output tokens for compression model",
            }
        },
    )
    compression_map_reduce_threshold_tokens: int = Field(
        default=80000,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 80000,
                "min": 10000,
                "max": 240000,
                "description": "Token threshold to enable map-reduce compression",
            }
        },
    )
    compression_map_reduce_chunk_tokens: int = Field(
        default=20000,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 20000,
                "min": 2000,
                "max": 200000,
                "description": "Chunk token limit for map-reduce compression",
            }
        },
    )
    compression_map_reduce_overlap_ratio: float = Field(
        default=0.05,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 0.05,
                "min": 0.0,
                "max": 0.4,
                "step": 0.01,
                "description": "Overlap ratio between adjacent map-reduce chunks",
            }
        },
    )
    compression_map_reduce_merge_batch_size: int = Field(
        default=4,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 4,
                "min": 2,
                "max": 10,
                "description": "Batch size for map-reduce merge iterations",
            }
        },
    )
    evidence_synthesis_model: str = Field(
        default="openai:" + os.environ.get("LITE_MODEL_NAME", ""),
        metadata={
            "x_oap_ui_config": {
                "type": "text",
                "default": "openai:" + os.environ.get("LITE_MODEL_NAME", ""),
                "description": "Model for evidence synthesis (map/reduce over raw notes)",
            }
        },
    )
    evidence_synthesis_model_max_tokens: int = Field(
        default=8192,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 8192,
                "description": "Maximum output tokens for evidence synthesis model",
            }
        },
    )
    evidence_synthesis_fact_max_tokens: int = Field(
        default=2048,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 2048,
                "min": 256,
                "max": 8192,
                "description": "Maximum output tokens for evidence fact extraction",
            }
        },
    )
    evidence_synthesis_max_facts_per_chunk: int = Field(
        default=60,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 60,
                "min": 10,
                "max": 200,
                "description": "Maximum number of facts to extract per chunk",
            }
        },
    )
    evidence_synthesis_reduce_facts_per_batch: int = Field(
        default=60,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 120,
                "min": 50,
                "max": 500,
                "description": "Number of facts per reduce batch for large evidence sets",
            }
        },
    )
    evidence_synthesis_summary_batch_size: int = Field(
        default=4,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 4,
                "min": 2,
                "max": 10,
                "description": "Batch size for iterative summary merging",
            }
        },
    )
    evidence_synthesis_coverage_clusters_per_batch: int = Field(
        default=120,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 120,
                "min": 50,
                "max": 500,
                "description": "Cluster count per coverage matrix mapping batch",
            }
        },
    )
    evidence_synthesis_chunk_tokens: int = Field(
        default=6000,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 6000,
                "min": 1000,
                "max": 200000,
                "description": "Chunk token limit for evidence synthesis over raw notes",
            }
        },
    )
    evidence_synthesis_timeout_seconds: int = Field(
        default=480,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 240,
                "min": 10,
                "max": 1200,
                "description": "Evidence synthesis request timeout (seconds)",
            }
        },
    )
    evidence_synthesis_timeout_retries: int = Field(
        default=1,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 1,
                "min": 0,
                "max": 5,
                "description": "Retries for evidence synthesis calls",
            }
        },
    )
    evidence_coverage_threshold: float = Field(
        default=0.8,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 0.8,
                "min": 0.5,
                "max": 1.0,
                "step": 0.05,
                "description": "Minimum coverage ratio for evidence clusters in report body",
            }
        },
    )
    compression_timeout_seconds: int = Field(
        default=180,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 120,
                "min": 10,
                "max": 600,
                "description": "压缩模型请求超时时间（秒） / Compression request timeout (seconds)",
            }
        },
    )
    final_report_model: str = Field(
        default="openai:" + os.environ.get("FINAL_MODEL_NAME", ""),
        metadata={
            "x_oap_ui_config": {
                "type": "text",
                "default": "openai:" + os.environ.get("FINAL_MODEL_NAME", ""),
                "description": "Model for writing the final report from all research findings",
            }
        },
    )
    final_report_model_max_tokens: int = Field(
        default=20000,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 10000,
                "description": "Maximum output tokens for final report model",
            }
        },
    )
    final_report_min_chars: int = Field(
        default=15000,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 15000,
                "min": 2000,
                "max": 120000,
                "description": "Minimum character length for final report body (excluding references). If the first pass is shorter, the writer may run one expansion pass.",
            }
        },
    )
    final_report_expand_rounds: int = Field(
        default=2,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 2,
                "min": 0,
                "max": 4,
                "description": "Maximum incremental expansion passes for the final report if it is too short. 0 disables expansion.",
            }
        },
    )
    final_report_parallel_sections_enabled: bool = Field(
        default=True,
        metadata={
            "x_oap_ui_config": {
                "type": "boolean",
                "default": True,
                "description": "Whether to use report-contract planning plus section-level parallel writing before falling back to monolithic report generation.",
            }
        },
    )
    enable_delivery_decision: bool = Field(
        default=True,
        metadata={
            "x_oap_ui_config": {
                "type": "boolean",
                "default": True,
                "description": "Whether to run an explicit delivery decision before final report generation.",
            }
        },
    )
    delivery_standard_min_fact_sources: int = Field(
        default=2,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 2,
                "min": 0,
                "max": 20,
                "description": "Minimum fact-source count required before the run qualifies for standard report delivery.",
            }
        },
    )
    delivery_standard_min_reference_count: int = Field(
        default=3,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 3,
                "min": 0,
                "max": 20,
                "description": "Minimum reference count required before the run qualifies for standard report delivery.",
            }
        },
    )
    delivery_standard_min_section_coverage_ratio: float = Field(
        default=0.35,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 0.35,
                "min": 0.0,
                "max": 1.0,
                "step": 0.05,
                "description": "Minimum section coverage ratio required before the run qualifies for standard report delivery.",
            }
        },
    )
    bounded_report_when_search_failures: int = Field(
        default=2,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 2,
                "min": 0,
                "max": 10,
                "description": "Search-failure threshold that should force bounded report mode when evidence is thin.",
            }
        },
    )
    report_verifier_enabled: bool = Field(
        default=True,
        metadata={
            "x_oap_ui_config": {
                "type": "boolean",
                "default": True,
                "description": "Whether to verify final-report contract alignment before returning the report.",
            }
        },
    )
    report_verifier_allow_rewrite: bool = Field(
        default=True,
        metadata={
            "x_oap_ui_config": {
                "type": "boolean",
                "default": True,
                "description": "Whether the final-report stage may apply one deterministic cleanup when verification fails.",
            }
        },
    )
    structured_findings_mode: str = Field(
        default="auto",
        metadata={
            "x_oap_ui_config": {
                "type": "select",
                "default": "auto",
                "description": "Structured findings generation mode.",
                "options": [
                    {"label": "Auto", "value": "auto"},
                    {"label": "Full", "value": "full"},
                    {"label": "Heuristic Only", "value": "heuristic_only"},
                ],
            }
        },
    )
    structured_findings_skip_threshold: int = Field(
        default=6,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 6,
                "min": 1,
                "max": 20,
                "description": "When evidence is thinner than this threshold, structured findings may short-circuit to heuristic mode.",
            }
        },
    )
    final_report_single_repair: bool = Field(
        default=True,
        metadata={
            "x_oap_ui_config": {
                "type": "boolean",
                "default": True,
                "description": "Allow at most one deterministic cleanup pass when report verification fails.",
            }
        },
    )
    final_report_section_concurrency: int = Field(
        default=3,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 3,
                "min": 1,
                "max": 6,
                "description": "Maximum number of report body sections to generate concurrently during final report writing.",
            }
        },
    )
    final_report_section_timeout_seconds: int = Field(
        default=240,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 240,
                "min": 60,
                "max": 600,
                "description": "Timeout for each section-level report generation call.",
            }
        },
    )
    final_report_section_max_attempts: int = Field(
        default=3,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 3,
                "min": 1,
                "max": 5,
                "description": "Maximum chapter-level generation attempts (normal/compact/simplified) before deterministic fallback.",
            }
        },
    )
    final_report_section_min_chars: int = Field(
        default=900,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 900,
                "min": 200,
                "max": 4000,
                "description": "Minimum acceptable chapter body length before chapter-quality fallback.",
            }
        },
    )
    final_report_allow_global_length_rewrite: bool = Field(
        default=False,
        metadata={
            "x_oap_ui_config": {
                "type": "boolean",
                "default": False,
                "description": "Allow full-report length rewrite pass when body is below minimum chars.",
            }
        },
    )
    llm_request_timeout_seconds: int = Field(
        default=120,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 120,
                "min": 10,
                "max": 600,
                "description": "LLM 请求超时时间（秒） / LLM request timeout (seconds)",
            }
        },
    )
    llm_request_timeout_retries: int = Field(
        default=1,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 1,
                "min": 0,
                "max": 5,
                "description": "LLM 超时重试次数 / LLM timeout retry attempts",
            }
        },
    )
    tool_call_timeout_seconds: int = Field(
        default=120,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 120,
                "min": 10,
                "max": 600,
                "description": "工具调用超时时间（秒） / Tool call timeout (seconds)",
            }
        },
    )
    search_tool_timeout_seconds: int = Field(
        default=300,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 300,
                "min": 10,
                "max": 600,
                "description": "搜索工具超时时间（秒） / Search tool timeout (seconds)",
            }
        },
    )
    tool_call_timeout_retries: int = Field(
        default=1,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 1,
                "min": 0,
                "max": 5,
                "description": "工具调用超时重试次数 / Tool call timeout retry attempts",
            }
        },
    )
    researcher_task_timeout_seconds: int = Field(
        default=900,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 600,
                "min": 30,
                "max": 3600,
                "description": "单个研究任务超时时间（秒） / Research task timeout (seconds)",
            }
        },
    )
    researcher_task_timeout_retries: int = Field(
        default=1,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 1,
                "min": 0,
                "max": 3,
                "description": "研究任务超时重试次数 / Research task timeout retry attempts",
            }
        },
    )
    # MCP server configuration
    mcp_config: Optional[MCPConfig] = Field(
        default=None,
        optional=True,
        metadata={
            "x_oap_ui_config": {
                "type": "mcp",
                "description": "MCP server configuration",
            }
        },
    )
    mcp_prompt: Optional[str] = Field(
        default=None,
        optional=True,
        metadata={
            "x_oap_ui_config": {
                "type": "text",
                "description": "Any additional instructions to pass along to the Agent regarding the MCP tools that are available to it.",
            }
        },
    )
    # URL验证配置
    enable_url_validation: bool = Field(
        default=False,
        metadata={
            "x_oap_ui_config": {
                "type": "boolean",
                "default": False,
                "description": "是否启用URL验证功能",
            }
        },
    )
    url_validation_timeout: int = Field(
        default=10,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 10,
                "min": 1,
                "max": 60,
                "description": "URL验证请求超时时间（秒）",
            }
        },
    )
    max_concurrent_url_checks: int = Field(
        default=5,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 5,
                "min": 1,
                "max": 20,
                "step": 1,
                "description": "并发URL验证的最大数量",
            }
        },
    )
    url_validation_allowed_content_types: List[str] = Field(
        default=[
            "text/html",
            "application/json",
            "text/xml",
            "application/xml",
            "text/plain",
        ],
        metadata={
            "x_oap_ui_config": {"type": "text", "description": "允许的URL内容类型列表"}
        },
    )
    output_directory: Optional[str] = Field(
        default="./research_outputs",
        optional=True,
        metadata={
            "x_oap_ui_config": {
                "type": "text",
                "default": "./research_outputs",
                "description": "输出目录路径，用于保存生成的报告文件。生产环境可设置为 /export/Logs/research_outputs",
            }
        },
    )
    enable_research_review: bool = Field(
        default=True,
        metadata={
            "x_oap_ui_config": {
                "type": "boolean",
                "default": True,
                "description": "Enable research quality review before compression.",
            }
        },
    )
    preserve_failed_research: bool = Field(
        default=False,
        metadata={
            "x_oap_ui_config": {
                "type": "boolean",
                "default": False,
                "description": "Whether to preserve research notes even when review fails.",
            }
        },
    )
    max_research_review_attempts: int = Field(
        default=2,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 2,
                "min": 1,
                "max": 10,
                "description": "Maximum number of review attempts before forcing compression.",
            }
        },
    )
    research_review_confidence_threshold: float = Field(
        default=0.7,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 0.7,
                "min": 0.0,
                "max": 1.0,
                "step": 0.1,
                "description": "Minimum confidence score to pass review (0.0 to 1.0).",
            }
        },
    )
    review_soft_fail_max_rounds: int = Field(
        default=0,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 0,
                "min": 0,
                "max": 3,
                "description": "Maximum extra soft-fail补证 rounds after passing review. 0 means disable soft-fail loops.",
            }
        },
    )

    # 上下文管理配置
    enable_context_pruning: bool = Field(
        default=False,
        metadata={
            "x_oap_ui_config": {
                "type": "boolean",
                "default": True,
                "description": "是否启用智能上下文剪枝",
            }
        },
    )
    context_hot_size: int = Field(
        default=8,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 8,
                "min": 4,
                "max": 20,
                "description": "热上下文大小（保留最近 N 条消息）",
            }
        },
    )
    context_prune_threshold: float = Field(
        default=0.3,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": 0.3,
                "min": 0.0,
                "max": 1.0,
                "step": 0.1,
                "description": "上下文剪枝阈值（相关性低于此值的消息将被移除）",
            }
        },
    )

    @classmethod
    def from_runnable_config(
        cls, config: Optional[RunnableConfig] = None
    ) -> "Configuration":
        """Create a Configuration instance from a RunnableConfig."""
        configurable = config.get("configurable", {}) if config else {}
        field_names = list(cls.model_fields.keys())
        values: dict[str, Any] = {}
        for field_name in field_names:
            if field_name in configurable and configurable.get(field_name) is not None:
                values[field_name] = configurable.get(field_name)
            else:
                values[field_name] = os.environ.get(field_name.upper())
        return cls(**{k: v for k, v in values.items() if v is not None})

    @field_validator("structured_findings_mode")
    @classmethod
    def validate_structured_findings_mode(cls, value: str) -> str:
        allowed = {"auto", "full", "heuristic_only"}
        normalized = str(value or "").strip().lower()
        if normalized not in allowed:
            raise ValueError(
                f"structured_findings_mode must be one of {sorted(allowed)}"
            )
        return normalized

    model_config = ConfigDict(arbitrary_types_allowed=True)
