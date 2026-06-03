"""Supervisor module for research task delegation and coordination."""

import asyncio
import json
import logging
import re
from contextvars import ContextVar
from datetime import datetime
from typing import Literal, Optional

from langchain.chat_models import init_chat_model
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    MessageLikeRepresentation,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from core.configuration import Configuration
from core.model_clients import (
    get_api_key_for_model,
    get_model_input_token_limit,
    invoke_with_timeout_and_retries,
    is_token_limit_exceeded,
)
from core.shared_utils import describe_exception_for_logs, get_today_str
from core.state import ConductResearch, ResearchComplete, SupervisorState
from core.token_utils import truncate_content_by_tokens_preserving_urls
from core.tool_protocol import (
    extract_tool_calls_with_llm,
    get_notes_from_tool_calls,
    normalize_think_tool_args,
    parse_tool_calls_from_content,
    recover_tool_calls_from_invalid,
    think_tool,
)
from modules.researcher_module import compute_context_input_budget, researcher_subgraph
from researcher_loop_utils import observation_signal_snapshot
from core.utils import (
    truncate_topic_for_logging,
)
from prompts.templates import lead_researcher_prompt
from research_brief_utils import (
    extract_brief_anchor_terms as extract_brief_anchor_terms_from_brief,
    has_unsupported_scope_expansion,
)

logger = logging.getLogger("DeepResearch")
TRACE_SUPERVISOR_DISPATCH_PREFIX = "TRACE_SUPERVISOR_DISPATCH"
TRACE_TASK_ID_CTX: ContextVar[str] = ContextVar("supervisor_trace_task_id", default="")

GENERIC_TOPIC_TERMS = {
    "研究",
    "调研",
    "分析",
    "报告",
    "问题",
    "主题",
    "任务",
    "数据",
    "信息",
    "来源",
    "官方",
    "用户",
    "结论",
    "要求",
    "方案",
    "执行",
    "标准",
    "策略",
    "当前",
    "负责",
    "子任务",
    "背景",
    "补充",
    "确认",
    "开放式",
}

TOPIC_ALIAS_KEYS = (
    "research_topic",
    "topic",
    "subject",
    "query",
    "task",
    "prompt",
    "title",
)


def emit_supervisor_dispatch_trace(
    researcher_id: str,
    role: str,
    event: str,
    **extra: object,
) -> None:
    """Emit compact dispatch traces for benchmark chain reconstruction."""
    task_id = TRACE_TASK_ID_CTX.get().strip()
    payload = {
        "researcher_id": str(researcher_id or "N/A"),
        "role": str(role or "general").lower(),
        "event": event,
        **extra,
    }
    if task_id and "task_id" not in payload:
        payload["task_id"] = task_id
    logger.info(
        "%s %s",
        TRACE_SUPERVISOR_DISPATCH_PREFIX,
        json.dumps(payload, ensure_ascii=False, sort_keys=True),
    )


def set_trace_task_id_from_config(config: RunnableConfig) -> str:
    """Bind current top-level task id for structured supervisor trace logging."""
    configurable = {}
    if isinstance(config, dict):
        configurable = config.get("configurable", {}) or {}
    task_id = str(
        configurable.get("thread_id")
        or configurable.get("task_id")
        or ""
    ).strip()
    TRACE_TASK_ID_CTX.set(task_id)
    return task_id


def _coerce_supervisor_message(message: object) -> Optional[BaseMessage]:
    """Normalize persisted supervisor messages into BaseMessage instances."""
    if isinstance(message, BaseMessage):
        return message
    if isinstance(message, str):
        return HumanMessage(content=message)
    if isinstance(message, dict):
        if message.get("type") == "override":
            return None
        role = str(
            message.get("role")
            or message.get("type")
            or message.get("message_type")
            or "human"
        ).strip().lower()
        content = str(message.get("content", "") or "").strip()
        if role in {"system"}:
            return SystemMessage(content=content)
        if role in {"tool"}:
            return ToolMessage(
                content=content,
                name=str(message.get("name") or "tool"),
                tool_call_id=str(message.get("tool_call_id") or message.get("id") or "tool_call"),
            )
        if role in {"ai", "assistant"}:
            return AIMessage(content=content)
        return HumanMessage(content=content)
    return None


def _normalize_supervisor_messages(raw_messages: object) -> list[BaseMessage]:
    """Ensure supervisor receives a clean BaseMessage list."""
    if isinstance(raw_messages, dict) and raw_messages.get("type") == "override":
        raw_messages = raw_messages.get("value", [])
    if not isinstance(raw_messages, list):
        return []
    normalized: list[BaseMessage] = []
    for item in raw_messages:
        message = _coerce_supervisor_message(item)
        if message is not None:
            normalized.append(message)
    return normalized


def build_supervisor_system_prompt(configurable: Configuration) -> str:
    """Rebuild the supervisor system prompt so base context survives subgraph loops."""
    current_year = datetime.now().year
    recent_five_years_range = f"{current_year - 4}-{current_year}"
    recent_five_years_list = ", ".join(
        str(year) for year in range(current_year - 4, current_year + 1)
    )
    return lead_researcher_prompt.format(
        date=get_today_str(),
        max_concurrent_research_units=configurable.max_concurrent_research_units,
        max_researcher_iterations=configurable.max_researcher_iterations,
        current_year=current_year,
        recent_five_years_range=recent_five_years_range,
        recent_five_years_list=recent_five_years_list,
    )


def build_supervisor_base_messages(
    configurable: Configuration,
    research_brief: str,
) -> list[BaseMessage]:
    """Build non-negotiable supervisor base messages for every loop."""
    base_messages: list[BaseMessage] = [
        SystemMessage(content=build_supervisor_system_prompt(configurable)),
        SystemMessage(
            content=(
                "研究简报已经由上游节点固定提供。除非 research_brief 为空，"
                "否则禁止再次向用户索要研究主题、范围、角度或澄清信息。"
                "如果某轮任务失败，必须基于现有 research_brief 重做规划或修复参数。"
                "研究员回传的是压缩后的成果视图与边界说明；你应优先吸收成果、来源和缺口，"
                "不要把过程性报错、重试次数或超时细节当作研究结论本身。"
            )
        ),
    ]
    brief = str(research_brief or "").strip()
    if brief:
        base_messages.append(HumanMessage(content=brief))
    return base_messages


def ensure_supervisor_base_messages(
    configurable: Configuration,
    research_brief: str,
    supervisor_messages: list[BaseMessage],
) -> list[BaseMessage]:
    """Prepend the canonical brief context before replaying tool traces."""
    base_messages = build_supervisor_base_messages(configurable, research_brief)
    preserved_messages: list[BaseMessage] = []
    brief_text = str(research_brief or "").strip()
    for message in supervisor_messages:
        if isinstance(message, SystemMessage):
            continue
        if brief_text and isinstance(message, HumanMessage):
            content = str(message.content or "").strip()
            if content == brief_text:
                continue
        preserved_messages.append(message)
    return base_messages + preserved_messages


def extract_brief_anchor_terms(research_brief: str, max_terms: int = 32) -> list[str]:
    """Extract stable anchor phrases from the brief for lightweight topic checks."""
    candidates = extract_brief_anchor_terms_from_brief(research_brief, max_terms=max_terms)
    return [term for term in candidates if term not in GENERIC_TOPIC_TERMS][:max_terms]


def extract_topic_tokens(text: str, max_tokens: int = 48) -> list[str]:
    """Extract compact topic tokens for lightweight brief/subtask overlap checks."""
    raw_text = str(text or "").strip().lower()
    if not raw_text:
        return []

    tokens: list[str] = []
    patterns = (
        r"[a-z][a-z0-9\-\+_/]{2,}",
        r"[\u4e00-\u9fff]{2,12}",
    )
    for pattern in patterns:
        for token in re.findall(pattern, raw_text):
            cleaned = token.strip().lower()
            if (
                not cleaned
                or cleaned in GENERIC_TOPIC_TERMS
                or re.fullmatch(r"(20\d{2}|[0-9]+)", cleaned)
            ):
                continue
            tokens.append(cleaned)

    deduped = list(dict.fromkeys(tokens))
    return deduped[:max_tokens]


def sanitize_supervisor_handoff_text(content: str) -> str:
    """Strip process-level failure noise before handing results back to supervisor."""
    text = str(content or "").strip()
    if not text:
        return ""
    filtered_lines: list[str] = []
    noise_markers = (
        "maximum retries exceeded",
        "error executing research task",
        "connection error",
        "研究任务超时",
        "压缩研究内容彻底失败",
        "调用超时",
        "执行失败",
    )
    for raw_line in text.splitlines():
        line = str(raw_line or "").strip()
        lowered = line.lower()
        if any(marker in lowered for marker in noise_markers):
            continue
        filtered_lines.append(raw_line)
    sanitized = "\n".join(filtered_lines).strip()
    if sanitized:
        return sanitized
    return "当前仅形成有限成果，建议将其视为待补证据缺口，而不是整体研究失败。"


def build_supervisor_failure_handoff(
    topic: str,
    role: str,
    reason: str,
) -> str:
    """Return a neutral boundary-style handoff instead of raw execution errors."""
    normalized_reason = str(reason or "").strip().lower()
    if "timeout" in normalized_reason:
        boundary = "本轮在时间预算内未形成稳定成果。"
    else:
        boundary = "本轮未形成可稳定复用的研究成果。"
    return "\n".join(
        [
            "### Researcher Handoff",
            f"- Subtask: {str(topic or '').strip()[:220] or 'Unnamed subtask'}",
            f"- Role: {str(role or 'general').lower()}",
            f"- Status: {boundary}",
            "- Use this as a boundary signal for replanning or final report caveats; do not treat it as a blocker for the whole research task.",
            "- Preferred next step: narrow the sub-question, switch to stronger sources, or explicitly keep this point in evidence-gap mode.",
        ]
    ).strip()


def build_supervisor_tool_message(
    observation: dict,
    researcher_info: Optional[dict[str, object]],
    model_name: str,
) -> str:
    """Build a supervisor-facing handoff focused on reusable findings, not failures."""
    info = researcher_info or {}
    topic = str(info.get("topic") or "Unknown").strip()
    role = str(info.get("role") or "general").strip().lower()
    researcher_id = str(info.get("researcher_id") or "N/A").strip()
    compressed_research = sanitize_supervisor_handoff_text(
        str(observation.get("compressed_research", "") or "")
    )
    compressed_research = truncate_content_by_tokens_preserving_urls(
        compressed_research,
        max_tokens=900,
        model_name=model_name,
    )
    signal = observation_signal_snapshot(observation)
    if signal.get("low_signal"):
        value_line = "当前价值：主要提供证据边界、缺口说明和下一步线索。"
    elif int(signal.get("evidence_fact_count", 0) or 0) > 0 or int(signal.get("url_count", 0) or 0) > 0:
        value_line = "当前价值：已形成可复用研究成果，可优先基于现有证据继续推进。"
    else:
        value_line = "当前价值：已有初步研究产出，可作为下一步委派或写作基础。"
    return "\n".join(
        [
            f"Researcher {researcher_id} [{role.upper()}]",
            f"Subtask: {topic[:220] or 'Unknown'}",
            value_line,
            (
                "Evidence signal: "
                f"urls={int(signal.get('url_count', 0) or 0)} "
                f"facts={int(signal.get('evidence_fact_count', 0) or 0)} "
                f"low_signal={'yes' if signal.get('low_signal') else 'no'}"
            ),
            "Handoff:",
            compressed_research or "当前仅形成有限成果，建议按证据缺口继续推进。",
        ]
    ).strip()


def topic_overlap_metrics(research_brief: str, topic: str) -> tuple[int, float]:
    """Return overlap count and ratio between brief and candidate subtopic."""
    brief_tokens = set(extract_topic_tokens(research_brief))
    topic_tokens = set(extract_topic_tokens(topic))
    if not brief_tokens or not topic_tokens:
        return 0, 0.0
    overlap = len(brief_tokens & topic_tokens)
    ratio = overlap / max(1, min(len(topic_tokens), 8))
    return overlap, ratio


def topic_matches_research_brief(research_brief: str, topic: str) -> bool:
    """Check whether a subtopic still anchors to the original research brief."""
    brief = str(research_brief or "").strip().lower()
    candidate = str(topic or "").strip().lower()
    if not brief or not candidate:
        return False
    if candidate in brief or brief[:120] in candidate:
        return True

    overlap_count, overlap_ratio = topic_overlap_metrics(brief, candidate)
    if overlap_count >= 2 or overlap_ratio >= 0.2:
        return True

    candidate_parts = [
        part.strip()
        for part in re.split(r"[，。、；：\s/（）()\-与和及并]", candidate)
        if len(part.strip()) >= 2
    ]
    direct_hits = 0
    for part in candidate_parts:
        if part in GENERIC_TOPIC_TERMS:
            continue
        if part in brief:
            direct_hits += 1
            if len(part) >= 4 or direct_hits >= 2:
                return True

    anchors = extract_brief_anchor_terms(brief)
    overlap_hits = 0
    for anchor in anchors:
        if anchor in candidate:
            overlap_hits += 1
            if len(anchor) >= 4 or overlap_hits >= 2:
                return True
    english_overlap = {
        token
        for token in re.findall(r"[a-z][a-z0-9\-\+]{2,}", candidate)
        if token in anchors
    }
    return len(english_overlap) >= 2


def extract_scope_anchor_from_brief(research_brief: str) -> str:
    """Prefer the embedded original request when checking subtask scope."""
    brief = str(research_brief or "").strip()
    match = re.search(r"用户原始请求[:：]\s*(.+)", brief)
    if match:
        return match.group(1).strip()
    return brief


def normalize_conduct_research_args(
    args: object,
    research_brief: str,
    default_researcher_id: str,
) -> tuple[Optional[dict], Optional[str]]:
    """Repair degraded ConductResearch args and reject out-of-brief tasks early."""
    if not isinstance(args, dict):
        args = {}

    raw_topic = ""
    for key in TOPIC_ALIAS_KEYS:
        value = args.get(key)
        if value is not None and str(value).strip():
            raw_topic = str(value).strip()
            break
    if not raw_topic:
        return None, "研究主题缺失，无法执行研究任务"

    researcher_id = (
        str(args.get("researcher_id") or default_researcher_id).strip()
        or default_researcher_id
    )
    requirements = str(
        args.get("requirements")
        or args.get("requirement")
        or args.get("constraints")
        or args.get("notes")
        or ""
    ).strip()

    brief_text = str(research_brief or "").strip()
    candidate_scope = " ".join(
        str(item or "").strip()
        for item in (
            raw_topic,
            args.get("sub_question"),
            args.get("brief_anchor_excerpt"),
            " ".join(str(term) for term in (args.get("must_include_terms") or [])),
        )
        if str(item or "").strip()
    )
    scope_anchor = extract_scope_anchor_from_brief(brief_text)
    if brief_text and has_unsupported_scope_expansion(candidate_scope, scope_anchor):
        return (
            None,
            f"子任务新增了用户未要求的研究范围，已拒绝执行: {truncate_topic_for_logging(raw_topic, 12)}",
        )

    overlap_count, overlap_ratio = topic_overlap_metrics(brief_text, candidate_scope)
    if (
        brief_text
        and len(raw_topic) < 240
        and not topic_matches_research_brief(brief_text, candidate_scope)
        and overlap_count == 0
        and overlap_ratio < 0.12
    ):
        return (
            None,
            f"子任务主题与研究简报明显失配，已拒绝执行: {truncate_topic_for_logging(raw_topic, 12)}",
        )

    normalized_topic = raw_topic
    if brief_text and raw_topic not in brief_text and len(raw_topic) < 300:
        brief_excerpt = brief_text[:900].rstrip()
        if len(brief_text) > 900:
            brief_excerpt += "..."
        normalized_topic = (
            "总研究任务背景：\n"
            f"{brief_excerpt}\n\n"
            "你当前负责的子任务：\n"
            f"{raw_topic}"
        )
    if requirements:
        normalized_topic = (
            normalized_topic.rstrip()
            + "\n\n附加执行要求：\n"
            + requirements
        )

    return (
        {
            "research_topic": normalized_topic,
            "researcher_id": researcher_id,
            "sub_question": str(args.get("sub_question") or "").strip(),
            "must_include_terms": list(args.get("must_include_terms") or []),
            "brief_anchor_excerpt": str(args.get("brief_anchor_excerpt") or "").strip(),
        },
        None,
    )


def expand_conduct_research_calls_for_quality(
    conduct_calls: list[dict],
    max_units: int,
) -> list[dict]:
    """将单一研究任务扩展为多视角任务，提升报告准确性、丰富性与专业性。

    Expand a single broad research task into multi-angle tasks
    to improve accuracy, richness, and professionalism.
    """
    if len(conduct_calls) != 1 or max_units < 2:
        return conduct_calls

    base_call = conduct_calls[0]
    base_args = base_call.get("args") or {}
    if not isinstance(base_args, dict):
        return conduct_calls

    base_topic = str(base_args.get("research_topic", "")).strip()
    if not base_topic:
        return conduct_calls

    shared_requirements = (
        "统一要求：\n"
        "1) 结论必须可回溯到来源；\n"
        "2) 每个关键结论尽量提供至少2条独立证据；\n"
        "3) 若证据不足，明确写出检索范围与缺口；\n"
        "4) 输出时区分“事实”与“判断”，并说明适用边界。"
    )

    perspectives = [
        "重点：补齐可量化事实（时间、数值、样本范围、关键指标口径），若数据冲突需列出冲突值与可能原因。",
        "重点：补齐原因链、关键事件、机制解释、争议点与边界条件，避免只给单向结论。",
        "重点：补齐横向对比（竞品/行业/替代方案/路径），说明差异、权衡、适用场景与潜在影响。",
    ]

    expanded = []
    for idx, extension in enumerate(perspectives[:max_units], start=1):
        new_call = dict(base_call)
        new_args = dict(base_args)
        new_args["research_topic"] = (
            f"{base_topic}\n\n"
            f"{shared_requirements}\n\n"
            f"视角任务要求（方向 {idx}）：{extension}"
        )
        new_call["args"] = new_args
        new_call["id"] = f"{base_call.get('id', 'research')}_q{idx}"
        expanded.append(new_call)

    return expanded

configurable_model = init_chat_model(
    configurable_fields=("model", "max_tokens", "api_key"),
)


async def supervisor(
    state: SupervisorState, config: RunnableConfig
) -> Command[Literal["supervisor_tools"]]:
    """领导研究监督器，规划研究策略并委托给研究员。"""

    set_trace_task_id_from_config(config)

    iteration = state.get("research_iterations", 0) + 1
    logger.info(f"=== 进入节点: supervisor (第 {iteration} 轮迭代) ===")

    configurable = Configuration.from_runnable_config(config)
    think_streak = int(state.get("supervisor_think_streak", 0) or 0)
    research_model_config = {
        "model": configurable.research_model,
        "max_tokens": configurable.research_model_max_tokens,
        "api_key": get_api_key_for_model(configurable.research_model, config),
        "tags": ["langsmith:nostream"],
        "streaming": False,
        "temperature": 0.1,
        "top_p": 1,
    }

    reflection_required = state.get("supervisor_reflection_required", False)
    if reflection_required:
        lead_researcher_tools = [think_tool]
        allowed_tool_names = {"think_tool"}
    elif think_streak >= 1:
        lead_researcher_tools = [ConductResearch, ResearchComplete]
        allowed_tool_names = {"ConductResearch", "ResearchComplete"}
    else:
        lead_researcher_tools = [ConductResearch, ResearchComplete, think_tool]
        allowed_tool_names = {"ConductResearch", "ResearchComplete", "think_tool"}

    research_model = (
        configurable_model.bind_tools(lead_researcher_tools, parallel_tool_calls=True, tool_choice="any")
        .with_retry(stop_after_attempt=configurable.max_structured_output_retries)
        .with_config(research_model_config)
    )

    supervisor_messages = ensure_supervisor_base_messages(
        configurable,
        str(state.get("research_brief", "") or ""),
        _normalize_supervisor_messages(state.get("supervisor_messages", [])),
    )
    if reflection_required:
        supervisor_messages_for_call = supervisor_messages + [
            SystemMessage(
                content=(
                    "上轮执行了非 think_tool 工具，必须先调用 think_tool 反思后再决定下一步。"
                    "本轮只允许调用 think_tool。"
                )
            )
        ]
    else:
        supervisor_messages_for_call = supervisor_messages
        if think_streak >= 1:
            supervisor_messages_for_call = supervisor_messages_for_call + [
                SystemMessage(
                    content=(
                        "你已经完成过至少一轮 think_tool 反思。"
                        "下一条回复必须直接返回 ConductResearch 或 ResearchComplete。"
                        "禁止再次调用 think_tool，禁止继续空转规划。"
                    )
                )
            ]

    # Context optimization: optimize context before model invocation
    if configurable.enable_context_pruning:
        try:
            from core.context_manager import optimize_researcher_context

            # Calculate safe input budget
            input_limit = (
                get_model_input_token_limit(configurable.research_model)
                or configurable.max_input_tokens
                or 240000
            )
            output_buffer = max(configurable.research_model_max_tokens, 8000)
            safe_input_budget = compute_context_input_budget(
                input_limit,
                output_buffer,
            )

            original_count = len(supervisor_messages_for_call)

            # Optimize context using research_brief as current_query
            supervisor_messages_for_call = optimize_researcher_context(
                messages=supervisor_messages_for_call,
                max_tokens=safe_input_budget,
                current_query=state.get("research_brief", "") or "",
                model_name=configurable.research_model,
                hot_size=configurable.context_hot_size,
                prune_threshold=configurable.context_prune_threshold,
            )
            if len(supervisor_messages_for_call) > 24:
                supervisor_messages_for_call = supervisor_messages_for_call[:1] + supervisor_messages_for_call[-23:]

            optimized_count = len(supervisor_messages_for_call)
            logger.info(
                f"[Context Optimization] Supervisor context optimized: "
                f"{original_count} → {optimized_count} messages, "
                f"budget={safe_input_budget} tokens"
            )
        except Exception as e:
            logger.warning(
                f"⚠️  [Context Optimization] Failed to optimize supervisor context, "
                f"using unoptimized context: {e}"
            )

    logger.debug("Supervisor 正在思考下一步行动...")

    try:
        response = await invoke_with_timeout_and_retries(
            lambda: research_model.ainvoke(supervisor_messages_for_call),
            timeout_seconds=configurable.llm_request_timeout_seconds,
            max_retries=configurable.llm_request_timeout_retries,
            log_label="Supervisor 模型调用",
        )
    except asyncio.TimeoutError:
        logger.error("Supervisor 模型调用超时，结束研究流程")
        tool_call_notes = get_notes_from_tool_calls(supervisor_messages)
        update_payload = {"research_brief": state.get("research_brief", "")}
        if tool_call_notes:
            update_payload["notes"] = tool_call_notes
        return Command(
            goto=END,
            update=update_payload,
        )
    except Exception as error:
        logger.error(
            "Supervisor 模型调用失败，结束研究流程: model=%s error=%s",
            configurable.research_model,
            describe_exception_for_logs(error),
        )
        tool_call_notes = get_notes_from_tool_calls(supervisor_messages)
        update_payload = {
            "research_brief": state.get("research_brief", ""),
            "notes": (
                (tool_call_notes + "\n\n") if tool_call_notes else ""
            )
            + f"Supervisor model call failed: {describe_exception_for_logs(error)}",
        }
        return Command(
            goto=END,
            update=update_payload,
        )

    if not response.tool_calls and isinstance(response.content, str):
        parsed_tool_calls = parse_tool_calls_from_content(response.content)
        parsed_tool_calls = [
            tc for tc in parsed_tool_calls if tc.get("name") in allowed_tool_names
        ]

        if not parsed_tool_calls:
            parsed_tool_calls = await extract_tool_calls_with_llm(
                content=response.content,
                allowed_tools=allowed_tool_names,
                model_name=configurable.research_model,
                api_key=get_api_key_for_model(configurable.research_model, config),
                max_retries=configurable.max_structured_output_retries,
                timeout_seconds=configurable.llm_request_timeout_seconds,
            )

        if parsed_tool_calls:
            logger.warning(
                f"Supervisor 未返回 tool_calls，已从文本抽取到 {len(parsed_tool_calls)} 个工具调用"
            )
            response = AIMessage(
                content=response.content,
                tool_calls=parsed_tool_calls,
                additional_kwargs=response.additional_kwargs,
                response_metadata=response.response_metadata,
                id=response.id,
            )

    if not response.tool_calls and getattr(response, "invalid_tool_calls", None):
        recovered_calls = recover_tool_calls_from_invalid(
            response.invalid_tool_calls
        )
        recovered_calls = [
            tc for tc in recovered_calls if tc.get("name") in allowed_tool_names
        ]
        if recovered_calls:
            logger.warning(
                "Supervisor 从 invalid_tool_calls 中恢复了 %d 个工具调用",
                len(recovered_calls),
            )
            response = AIMessage(
                content=response.content,
                tool_calls=recovered_calls,
                additional_kwargs=response.additional_kwargs,
                response_metadata=response.response_metadata,
                id=response.id,
            )

    logger.info(f"Supervisor 的回复: {response}")

    if response.tool_calls:
        tool_names = [tc["name"] for tc in response.tool_calls]
        logger.info(f"Supervisor 决定调用工具: {tool_names}")
    else:
        logger.info("Supervisor 未调用任何工具 (可能是纯文本回复)。")
        logger.debug(
            f"Response content (前200字): {response.content if response.content else 'No content'}"
        )

    if not response.tool_calls:
        retry_count = state.get("supervisor_retry_count", 0)
        max_retries = configurable.max_structured_output_retries

        logger.warning(
            f"Supervisor未返回tool_calls (第{retry_count + 1}次尝试, 最多{max_retries}次)"
        )

        if retry_count < max_retries:
            logger.info(f"将重试Supervisor (重试次数: {retry_count + 1}/{max_retries})")
            retry_messages = list(supervisor_messages)
            retry_messages.append(response)
            retry_messages.append(
                SystemMessage(
                    content=(
                        "你刚才没有返回任何合法 tool_calls。"
                        "下一条回复必须直接返回合法 tool_calls，优先使用 ConductResearch 或 ResearchComplete。"
                        "禁止重复复述规则，禁止改写研究主题，禁止先输出说明文字再行动。"
                        "研究简报已固定提供，禁止向用户再次索要研究主题。"
                    )
                )
            )
            return Command(
                goto="supervisor",
                update={
                    "supervisor_retry_count": retry_count + 1,
                    "supervisor_messages": retry_messages,
                },
            )
        else:
            logger.error(f"Supervisor已重试{max_retries}次仍未返回tool_calls,结束研究")
            tool_call_notes = get_notes_from_tool_calls(supervisor_messages)
            update_payload = {"research_brief": state.get("research_brief", "")}
            if tool_call_notes:
                update_payload["notes"] = tool_call_notes
            return Command(
                goto=END,
                update=update_payload,
            )

    has_conduct_research_calls = any(
        tool_call.get("name") == "ConductResearch"
        for tool_call in (response.tool_calls or [])
    )
    has_only_think_tool_calls = bool(response.tool_calls) and all(
        tool_call.get("name") == "think_tool"
        for tool_call in (response.tool_calls or [])
    )
    next_research_iterations = state.get("research_iterations", 0) + (
        1 if has_conduct_research_calls else 0
    )

    return Command(
        goto="supervisor_tools",
        update={
            "supervisor_messages": [response],
            "research_iterations": next_research_iterations,
            "supervisor_retry_count": 0,
            "supervisor_think_streak": (
                think_streak + 1 if has_only_think_tool_calls else 0
            ),
        },
    )


async def supervisor_tools(
    state: SupervisorState, config: RunnableConfig
) -> Command[Literal["supervisor", "__end__"]]:
    """执行监督器调用的工具，包括研究委托和战略思考。"""

    set_trace_task_id_from_config(config)

    logger.info("=== 进入节点: supervisor_tools ===")

    configurable = Configuration.from_runnable_config(config)
    supervisor_messages = ensure_supervisor_base_messages(
        configurable,
        str(state.get("research_brief", "") or ""),
        _normalize_supervisor_messages(state.get("supervisor_messages", [])),
    )
    research_iterations = state.get("research_iterations", 0)
    low_signal_rounds = int(state.get("supervisor_low_signal_rounds", 0) or 0)
    if not supervisor_messages:
        logger.error("Supervisor 工具阶段未收到有效 supervisor_messages，结束研究流程")
        return Command(
            goto=END,
            update={"research_brief": state.get("research_brief", "")},
        )
    most_recent_message = supervisor_messages[-1]

    logger.debug(f"最近的消息内容 : {str(most_recent_message.content)}")
    if most_recent_message.tool_calls:
        logger.debug(f"包含的工具调用: {most_recent_message.tool_calls}")

    exceeded_allowed_iterations = (
        research_iterations > configurable.max_researcher_iterations
    )
    no_tool_calls = not most_recent_message.tool_calls
    research_complete_tool_call = any(
        tool_call["name"] == "ResearchComplete"
        for tool_call in most_recent_message.tool_calls
    )

    if exceeded_allowed_iterations:
        logger.warning(
            f"达到最大迭代次数 ({configurable.max_researcher_iterations})，强制结束研究。"
        )
    if research_complete_tool_call:
        logger.info("Supervisor 决定结束研究 (ResearchComplete)。")

    if exceeded_allowed_iterations or no_tool_calls or research_complete_tool_call:
        tool_call_notes = get_notes_from_tool_calls(supervisor_messages)
        update_payload = {"research_brief": state.get("research_brief", "")}
        if tool_call_notes:
            update_payload["notes"] = tool_call_notes
        return Command(
            goto=END,
            update=update_payload,
        )

    all_tool_messages = []
    update_payload = {"supervisor_messages": []}

    think_tool_calls = [
        tool_call
        for tool_call in most_recent_message.tool_calls
        if tool_call["name"] == "think_tool"
    ]
    has_think_tool_calls = bool(think_tool_calls)

    for tool_call in think_tool_calls:
        normalized_args = normalize_think_tool_args(tool_call.get("args"))
        reflection_content = normalized_args.get("reflection", "")
        if not reflection_content:
            logger.warning("Supervisor think_tool 反思内容为空，已使用空字符串占位。")
        logger.info(f"Supervisor 思考记录: {reflection_content}...")
        all_tool_messages.append(
            ToolMessage(
                content=f"Reflection recorded: {reflection_content}",
                name="think_tool",
                tool_call_id=tool_call["id"],
            )
        )

    raw_conduct_research_calls = [
        tool_call
        for tool_call in most_recent_message.tool_calls
        if tool_call["name"] == "ConductResearch"
    ]
    has_conduct_research_calls = bool(raw_conduct_research_calls)

    filtered_conduct_research_calls = expand_conduct_research_calls_for_quality(
        raw_conduct_research_calls,
        configurable.max_concurrent_research_units,
    )
    normalized_conduct_research_calls: list[dict] = []
    blocked_conduct_research_calls = 0
    research_brief = str(state.get("research_brief", "") or "")
    for idx, tool_call in enumerate(filtered_conduct_research_calls, start=1):
        normalized_args, error = normalize_conduct_research_args(
            tool_call.get("args"),
            research_brief=research_brief,
            default_researcher_id=str(idx),
        )
        if error:
            blocked_conduct_research_calls += 1
            logger.warning(
                "拦截 ConductResearch 调用[%s]: %s",
                tool_call.get("id", f"missing_id_{idx}"),
                error,
            )
            emit_supervisor_dispatch_trace(
                str((tool_call.get("args") or {}).get("researcher_id") or idx),
                "general",
                "blocked",
                tool_call_id=tool_call.get("id", f"missing_id_{idx}"),
                reason=error,
            )
            all_tool_messages.append(
                ToolMessage(
                    content=error,
                    name="ConductResearch",
                    tool_call_id=tool_call.get("id", f"missing_id_{idx}"),
                )
            )
            continue
        repaired_call = dict(tool_call)
        repaired_call["args"] = normalized_args
        emit_supervisor_dispatch_trace(
            str(normalized_args.get("researcher_id") or idx),
            "general",
            "accepted",
            tool_call_id=tool_call.get("id", f"missing_id_{idx}"),
            topic_excerpt=truncate_topic_for_logging(
                normalized_args.get("research_topic", ""),
                10,
            ),
            sub_question=str(normalized_args.get("sub_question", "") or "")[:160],
        )
        normalized_conduct_research_calls.append(repaired_call)

    unknown_tool_calls = [
        tool_call
        for tool_call in most_recent_message.tool_calls
        if tool_call.get("name") not in {"think_tool", "ConductResearch"}
    ]
    for tool_call in unknown_tool_calls:
        tool_name = tool_call.get("name", "unknown_tool")
        tool_call_id = tool_call.get("id", "missing_id")
        error_msg = f"未支持的工具调用: {tool_name}"
        logger.warning(error_msg)
        all_tool_messages.append(
            ToolMessage(
                content=error_msg,
                name=tool_name,
                tool_call_id=tool_call_id,
            )
        )

    if normalized_conduct_research_calls:
        try:
            allowed_conduct_research_calls = normalized_conduct_research_calls[
                : configurable.max_concurrent_research_units
            ]
            overflow_conduct_research_calls = normalized_conduct_research_calls[
                configurable.max_concurrent_research_units :
            ]

            if overflow_conduct_research_calls:
                logger.warning(
                    f"并发限制：丢弃 {len(overflow_conduct_research_calls)} 个研究任务，仅执行 {len(allowed_conduct_research_calls)} 个。"
                )

            tool_results = []
            logger.info(
                f"并行执行 {len(allowed_conduct_research_calls)} 个研究任务，最大并发限制: {configurable.max_concurrent_research_units}"
            )

            research_results = {}

            async def execute_research(tool_call, research_id: str):
                args = tool_call.get("args") or {}
                if not isinstance(args, dict):
                    args = {}
                topic = args.get("research_topic")
                role = args.get("role", "general")
                role = str(role or "general").strip().lower() or "general"
                if not topic:
                    error_msg = "研究主题缺失，无法执行研究任务"
                    logger.error(f"[{research_id}] [{role.upper()}] {error_msg}")
                    return {"compressed_research": error_msg, "raw_notes": []}, ValueError(
                        error_msg
                    )
                topic_summary = truncate_topic_for_logging(topic, 10)

                try:
                    logger.info(
                        f"[{research_id}] [{role.upper()}] {topic_summary} - 启动研究任务"
                    )
                    emit_supervisor_dispatch_trace(
                        research_id,
                        role,
                        "dispatch",
                        tool_call_id=tool_call.get("id", f"missing_id_{research_id}"),
                        topic_excerpt=topic_summary,
                    )
                    observation = await invoke_with_timeout_and_retries(
                        lambda: researcher_subgraph.ainvoke(
                            {
                                "researcher_messages": [HumanMessage(content=topic)],
                                "research_topic": topic,
                                "researcher_id": research_id,
                            },
                            config,
                        ),
                        timeout_seconds=configurable.researcher_task_timeout_seconds,
                        max_retries=configurable.researcher_task_timeout_retries,
                        log_label=f"[{research_id}] 研究任务[{role.upper()}]",
                    )
                    summary = observation.get("compressed_research", "Error")

                    research_results[research_id] = {
                        "researcher_id": research_id,
                        "role": role,
                        "topic": topic,
                        "summary_length": len(summary),
                    }
                    logger.info(
                        f"[{research_id}] [{role.upper()}] {topic_summary} - 完成，摘要长度: {len(summary)}"
                    )
                    emit_supervisor_dispatch_trace(
                        research_id,
                        role,
                        "complete",
                        tool_call_id=tool_call.get("id", f"missing_id_{research_id}"),
                        summary_length=len(summary),
                    )
                    return observation, None
                except asyncio.TimeoutError:
                    error_msg = (
                        f"研究任务超时（{configurable.researcher_task_timeout_seconds}秒）"
                    )
                    logger.error(
                        f"[{research_id}] [{role.upper()}] {topic_summary} - {error_msg}"
                    )
                    emit_supervisor_dispatch_trace(
                        research_id,
                        role,
                        "timeout",
                        tool_call_id=tool_call.get("id", f"missing_id_{research_id}"),
                        error=error_msg,
                    )
                    return {
                        "compressed_research": build_supervisor_failure_handoff(
                            topic,
                            role,
                            "timeout",
                        ),
                        "raw_notes": [],
                    }, asyncio.TimeoutError()
                except Exception as e:
                    logger.error(
                        f"[{research_id}] [{role.upper()}] {topic_summary} - 出错: {e}"
                    )
                    error_msg = f"Error executing research task: {str(e)}"
                    emit_supervisor_dispatch_trace(
                        research_id,
                        role,
                        "error",
                        tool_call_id=tool_call.get("id", f"missing_id_{research_id}"),
                        error=error_msg,
                    )
                    return {
                        "compressed_research": build_supervisor_failure_handoff(
                            topic,
                            role,
                            "error",
                        ),
                        "raw_notes": [],
                    }, e

            semaphore = asyncio.Semaphore(configurable.max_concurrent_research_units)

            async def execute_with_semaphore(tool_call, research_id: str):
                async with semaphore:
                    return await execute_research(tool_call, research_id)

            tasks = [
                execute_with_semaphore(tc, str(idx))
                for idx, tc in enumerate(allowed_conduct_research_calls, start=1)
            ]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            for i, result in enumerate(results):
                tool_call = allowed_conduct_research_calls[i]
                research_id = str(i + 1)
                if isinstance(result, Exception):
                    logger.error(f"并行任务执行异常: {result}")
                    args = tool_call.get("args") or {}
                    topic = str(args.get("research_topic") or "").strip()
                    role = str(args.get("role") or "general").strip().lower()
                    role = role or "general"
                    error_msg = build_supervisor_failure_handoff(topic, role, "error")
                    tool_results.append(
                        {"compressed_research": error_msg, "raw_notes": []}
                    )
                    all_tool_messages.append(
                        ToolMessage(
                            content=error_msg,
                            name=tool_call["name"],
                            tool_call_id=tool_call["id"],
                        )
                    )
                    continue

                observation, error = result

                if not isinstance(observation, dict):
                    logger.error(
                        f"[{tool_call['args'].get('researcher_id', 'Unknown')}] 研究结果类型异常: {type(observation)}"
                    )
                    logger.debug(f"observation内容: {str(observation)[:200]}...")
                    args = tool_call.get("args") or {}
                    error_msg = build_supervisor_failure_handoff(
                        str(args.get("research_topic") or "").strip(),
                        str(args.get("role") or "general").strip().lower(),
                        "invalid_result",
                    )
                    tool_results.append(
                        {"compressed_research": error_msg, "raw_notes": []}
                    )
                    all_tool_messages.append(
                        ToolMessage(
                            content=error_msg,
                            name=tool_call.get("name", "ConductResearch"),
                            tool_call_id=tool_call.get("id", "missing_id"),
                        )
                    )
                    continue

                tool_results.append(observation)
                compressed_research = observation.get("compressed_research", "")
                if not isinstance(compressed_research, str):
                    logger.warning(
                        f"compressed_research类型异常: {type(compressed_research)}"
                    )
                    compressed_research = str(compressed_research)

                researcher_info = research_results.get(research_id, {})

                if researcher_info:
                    all_tool_messages.append(
                        ToolMessage(
                            content=build_supervisor_tool_message(
                                observation,
                                researcher_info,
                                configurable.research_model,
                            ),
                            name=tool_call.get("name", "ConductResearch"),
                            tool_call_id=tool_call.get("id", "missing_id"),
                        )
                    )
                else:
                    all_tool_messages.append(
                        ToolMessage(
                            content=build_supervisor_tool_message(
                                observation,
                                {
                                    "researcher_id": research_id,
                                    "role": "general",
                                    "topic": (tool_call.get("args") or {}).get(
                                        "research_topic", "Unknown"
                                    ),
                                },
                                configurable.research_model,
                            ),
                            name=tool_call.get("name", "ConductResearch"),
                            tool_call_id=tool_call.get("id", "missing_id"),
                        )
                    )

            for overflow_call in overflow_conduct_research_calls:
                all_tool_messages.append(
                    ToolMessage(
                        content=(
                            "This optional subtask was skipped because the current round already reached the concurrent research budget. "
                            "Continue with the completed handoffs first, and only redispatch if a real coverage gap remains."
                        ),
                        name="ConductResearch",
                        tool_call_id=overflow_call["id"],
                    )
                )

            raw_notes_concat = "\n".join(
                [
                    "\n".join(observation.get("raw_notes", []))
                    for observation in tool_results
                ]
            )

            if raw_notes_concat:
                update_payload["raw_notes"] = [raw_notes_concat]

            compressed_research_contents = [
                observation.get("compressed_research", "")
                for observation in tool_results
                if observation.get("compressed_research")
            ]
            if compressed_research_contents:
                update_payload["notes"] = compressed_research_contents

            evidence_facts = []
            for observation in tool_results:
                facts = observation.get("evidence_facts", [])
                if isinstance(facts, list):
                    evidence_facts.extend(facts)
            if evidence_facts:
                update_payload["evidence_facts"] = evidence_facts

            signal_snapshots = [
                observation_signal_snapshot(observation)
                for observation in tool_results
                if isinstance(observation, dict)
            ]
            batch_is_globally_low_signal = bool(signal_snapshots) and all(
                bool(snapshot.get("low_signal")) for snapshot in signal_snapshots
            )
            batch_url_count = sum(
                int(snapshot.get("url_count", 0) or 0) for snapshot in signal_snapshots
            )
            batch_fact_count = sum(
                int(snapshot.get("evidence_fact_count", 0) or 0)
                for snapshot in signal_snapshots
            )
            next_low_signal_rounds = (
                low_signal_rounds + 1
                if batch_is_globally_low_signal and batch_url_count == 0 and batch_fact_count == 0
                else 0
            )
            update_payload["supervisor_low_signal_rounds"] = next_low_signal_rounds
            if next_low_signal_rounds >= 2:
                logger.warning(
                    "Supervisor 检测到连续 %s 轮全局低信号研究，提前结束研究并转入证据缺口/受限报告路径",
                    next_low_signal_rounds,
                )
                update_payload["supervisor_messages"] = all_tool_messages
                update_payload["research_iterations"] = state.get("research_iterations", 0)
                update_payload["research_brief"] = state.get("research_brief", "")
                return Command(
                    goto=END,
                    update=update_payload,
                )

        except Exception as e:
            logger.exception("Supervisor 工具执行阶段发生严重错误")
            if is_token_limit_exceeded(e, configurable.research_model):
                tool_call_notes = get_notes_from_tool_calls(supervisor_messages)
                update_payload = {"research_brief": state.get("research_brief", "")}
                if tool_call_notes:
                    update_payload["notes"] = tool_call_notes
                return Command(
                    goto=END,
                    update=update_payload,
                )

        update_payload["supervisor_messages"] = all_tool_messages
        update_payload["research_iterations"] = state.get("research_iterations", 0)
        if has_conduct_research_calls or blocked_conduct_research_calls:
            update_payload["supervisor_reflection_required"] = True
            update_payload["supervisor_think_streak"] = 0
        elif has_think_tool_calls:
            update_payload["supervisor_reflection_required"] = False
            update_payload["supervisor_think_streak"] = int(
                state.get("supervisor_think_streak", 0) or 0
            )
            update_payload["supervisor_low_signal_rounds"] = low_signal_rounds

        return Command(goto="supervisor", update=update_payload)
    else:
        update_payload["supervisor_messages"] = all_tool_messages
        update_payload["research_iterations"] = state.get("research_iterations", 0)
        if has_think_tool_calls:
            update_payload["supervisor_reflection_required"] = False
            update_payload["supervisor_think_streak"] = int(
                state.get("supervisor_think_streak", 0) or 0
            )
        update_payload["supervisor_low_signal_rounds"] = low_signal_rounds
        return Command(goto="supervisor", update=update_payload)


supervisor_builder = StateGraph(
    SupervisorState,
    context_schema=Configuration,
)

supervisor_builder.add_node("supervisor", supervisor)
supervisor_builder.add_node("supervisor_tools", supervisor_tools)

supervisor_builder.add_edge(START, "supervisor")

supervisor_subgraph = supervisor_builder.compile()
