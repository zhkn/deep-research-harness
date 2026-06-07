"""Researcher module with quality review gate."""

import asyncio
import logging
from typing import Any, Literal

from langchain.chat_models import init_chat_model
from langchain_core.messages import (
    AIMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from core.configuration import Configuration
from core.state import (
    ResearcherOutputState,
    ResearcherState,
)
from core.shared_utils import (
    load_json_relaxed,
)
from core.model_clients import (
    get_api_key_for_model,
    get_model_input_token_limit,
    invoke_with_timeout_and_retries,
)
from core.tool_protocol import (
    normalize_think_tool_args,
)
from core.tool_registry import get_all_tools
from researcher_loop_utils import (
    is_search_tool_name,
    summarize_search_observation,
)
from modules.researcher_compression import (
    compress_research,
    compute_local_evidence_chunk_limit,
    select_representative_chunk_indexes,
)
from modules.researcher_trace import (
    classify_tool_trace_status,
    emit_researcher_trace,
    emit_tool_call_trace,
    set_trace_task_id_from_config,
)
from modules.researcher_tools import (
    _tool_display_name,
    execute_tool_safely,
    filter_tools_for_role,
)
from modules.researcher_planning import (
    build_query_variants_hint,
    build_subquestion_plan,
    derive_topic_subquestions,
)
from modules.researcher_prompting import (
    build_research_model,
    build_research_model_config,
    build_researcher_initial_messages,
    build_researcher_prompt,
    build_role_completion_guidance,
)
from modules.researcher_response import (
    allowed_tool_names,
    ensure_researcher_tool_calls,
)
from modules.researcher_routing import (
    route_completed_research_handoff,
    route_model_timeout_handoff,
    route_missing_tool_calls,
    route_repair_budget_exhausted,
)
from modules.researcher_loop import (
    compute_context_input_budget,
    emit_search_observation_assessment,
    extend_researcher_raw_notes,
    should_retry_missing_tool_calls,
    truncate_tool_observation,
)
from modules.researcher_review import (
    build_review_failure_context,
    build_review_messages,
    build_review_model_config,
    build_structured_review_model,
    handle_review_failure,
    parse_review_decision_from_fallback_response,
)

logger = logging.getLogger("DeepResearch")

configurable_model = init_chat_model(
    configurable_fields=("model", "max_tokens", "api_key"),
)


async def researcher(
    state: ResearcherState, config: RunnableConfig
) -> Command[Literal["researcher_tools"]]:
    """个体研究员，对特定主题进行聚焦研究。

    该研究员从监督器接收特定研究主题，并使用可用工具
    (搜索、think_tool、MCP工具)收集全面信息。
    可以在搜索之间使用think_tool进行战略规划。

    Args:
        state: 包含消息和主题上下文的当前研究员状态
        config: 运行时配置，包含模型设置和工具可用性

    Returns:
        Command: 返回命令，继续到researcher_tools进行工具执行
    """

    set_trace_task_id_from_config(config)

    role = state.get("role", "general")
    researcher_id = state.get("researcher_id", "N/A")
    research_topic = state.get("research_topic", "Unknown")
    topic_excerpt = research_topic[:180]
    logger.info(
        f"=== 进入子节点: researcher (Topic: {research_topic}, ID: {researcher_id}, Role: {role}) ==="
    )
    emit_researcher_trace(
        researcher_id,
        role,
        "enter",
        topic_excerpt=topic_excerpt,
        tool_call_iterations=int(state.get("tool_call_iterations", 0)),
        review_count=int(state.get("review_count", 0)),
        in_repair_mode=bool(state.get("in_repair_mode", False)),
    )

    configurable = Configuration.from_runnable_config(config)
    researcher_messages = state.get("researcher_messages", [])

    tools = filter_tools_for_role(await get_all_tools(config), role)
    if len(tools) == 0:
        raise ValueError(
            "No tools found to conduct research: Please configure either your "
            "search API or add MCP tools to your configuration."
        )

    research_topic = state.get("research_topic", "")
    researcher_prompt = build_researcher_prompt(
        configurable=configurable,
        tools=tools,
        research_topic=research_topic,
        role=role,
    )
    messages = build_researcher_initial_messages(
        researcher_prompt=researcher_prompt,
        role_completion_guidance=build_role_completion_guidance(),
        researcher_messages=researcher_messages,
    )

    research_model = build_research_model(
        configurable_model=configurable_model,
        tools=tools,
        configurable=configurable,
        config=config,
    )

    # Context optimization: trim context to fit model input budget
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

            original_count = len(messages)

            # Optimize context using research_topic as current_query
            messages = optimize_researcher_context(
                messages=messages,
                max_tokens=safe_input_budget,
                current_query=state.get("research_topic", ""),
                model_name=configurable.research_model,
                hot_size=configurable.context_hot_size,
                prune_threshold=configurable.context_prune_threshold,
            )
            # 二次保护：若仍然过大，仅保留系统提示 + 最近若干消息
            if len(messages) > 32:
                messages = messages[:2] + messages[-30:]

            optimized_count = len(messages)
            logger.info(
                f"[Context Optimization] Researcher context optimized: "
                f"{original_count} → {optimized_count} messages, "
                f"budget={safe_input_budget} tokens"
            )
        except Exception as e:
            logger.warning(
                f"⚠️  [Context Optimization] Failed to optimize researcher context, "
                f"using unoptimized context: {e}"
            )

    logger.debug("子研究员正在规划工具调用...")
    try:
        response = await invoke_with_timeout_and_retries(
            lambda: research_model.ainvoke(messages),
            timeout_seconds=configurable.llm_request_timeout_seconds,
            max_retries=configurable.llm_request_timeout_retries,
            log_label=f"研究员[{state.get('researcher_id', 'N/A')}] 模型调用",
        )
    except asyncio.TimeoutError:
        return route_model_timeout_handoff(
            researcher_id=researcher_id,
            role=role,
            topic_excerpt=topic_excerpt,
            researcher_messages=researcher_messages,
            route_logger=logger,
        )

    response = await ensure_researcher_tool_calls(
        response=response,
        tools=tools,
        model_name=configurable.research_model,
        api_key=get_api_key_for_model(configurable.research_model, config),
        max_retries=configurable.max_structured_output_retries,
        timeout_seconds=configurable.llm_request_timeout_seconds,
        researcher_id=researcher_id,
        response_logger=logger,
    )

    if response.tool_calls:
        tool_names = [tc["name"] for tc in response.tool_calls]
        logger.info(f"子研究员调用工具: {tool_names}")
        logger.info(f"子研究员 Called: {tool_names}")
        emit_researcher_trace(
            researcher_id,
            role,
            "model_response",
            topic_excerpt=topic_excerpt,
            tool_names=tool_names,
            tool_call_count=len(tool_names),
            response_chars=len(str(getattr(response, "content", "") or "")),
        )
    else:
        emit_researcher_trace(
            researcher_id,
            role,
            "model_response",
            topic_excerpt=topic_excerpt,
            tool_names=[],
            tool_call_count=0,
            response_chars=len(str(getattr(response, "content", "") or "")),
        )

    return Command(
        goto="researcher_tools",
        update={
            # 只追加当前轮的模型响应，reducer 会与历史消息相加
            "researcher_messages": [response],
            "tool_call_iterations": state.get("tool_call_iterations", 0) + 1,
        },
    )


async def researcher_tools(
    state: ResearcherState, config: RunnableConfig
) -> Command[Literal["researcher", "review_research", "compress_research"]]:
    """执行研究员调用的工具，包括搜索工具和战略思考。

    此函数处理各种类型的研究员工具调用：
    1. think_tool - 战略反思，继续研究对话
    2. 搜索工具 (tavily_search, web_search) - 信息收集
    3. MCP工具 - 外部工具集成
    4. ResearchComplete - 表示单个研究任务完成

    Args:
        state: 包含消息和迭代次数的当前研究员状态
        config: 运行时配置，包含研究限制和工具设置

    Returns:
        Command: 返回命令，要么继续研究循环，要么进入压缩阶段
    """

    set_trace_task_id_from_config(config)

    logger.info("=== 进入子节点: researcher_tools ===")

    configurable = Configuration.from_runnable_config(config)
    researcher_messages = state.get("researcher_messages", [])
    most_recent_message = researcher_messages[-1]

    logger.debug(f"researcher 最近的response : {str(most_recent_message)}")
    logger.debug(f"researcher 最近的消息内容 : {str(most_recent_message.content)}")
    if most_recent_message.tool_calls:
        logger.debug(f"researcher 包含的工具调用: {most_recent_message.tool_calls}")

    has_tool_calls = bool(most_recent_message.tool_calls)

    researcher_id = state.get("researcher_id", "N/A")
    role = state.get("role", "general")
    research_topic = state.get("research_topic", "Unknown")
    current_iteration = int(state.get("tool_call_iterations", 0))
    topic_summary = (
        research_topic[:50] if len(research_topic) > 50 else research_topic
    )
    in_repair_mode = state.get("in_repair_mode", False)
    repair_tool_calls_used = state.get("repair_tool_calls_used", 0)
    max_repair_tool_calls = configurable.max_repair_tool_calls

    if in_repair_mode and repair_tool_calls_used >= max_repair_tool_calls:
        return route_repair_budget_exhausted(
            researcher_id=researcher_id,
            role=role,
            route_logger=logger,
        )

    if not has_tool_calls:
        return route_missing_tool_calls(
            retry_count=state.get("researcher_retry_count", 0),
            max_retries=configurable.max_researcher_tool_call_retries,
            tool_call_iterations=state.get("tool_call_iterations", 0),
            in_repair_mode=in_repair_mode,
            response_content=str(getattr(most_recent_message, "content", "") or ""),
            researcher_id=researcher_id,
            role=role,
            research_topic=research_topic,
            researcher_messages=researcher_messages,
            current_iteration=current_iteration,
            route_logger=logger,
        )

    if state.get("researcher_retry_count", 0) > 0:
        logger.info(
            f"researcher[{researcher_id} - {role.upper()}] 重试成功，重置重试计数器"
        )

    tools = filter_tools_for_role(await get_all_tools(config), role)
    tools_by_name = {
        _tool_display_name(tool): tool
        for tool in tools
        if _tool_display_name(tool)
    }

    tool_calls = most_recent_message.tool_calls or []
    observations = []
    tool_outputs = []
    review_seed_messages = []
    if str(getattr(most_recent_message, "content", "") or "").strip():
        review_seed_messages.append(most_recent_message)
    search_tool_calls_this_round = 0
    low_signal_search_calls_this_round = 0
    search_observation_summaries = []
    executed_tool_call = False
    for idx, tool_call in enumerate(tool_calls, start=1):
        tool_name = tool_call.get("name", "unknown_tool")
        tool_call_id = tool_call.get("id", f"missing_id_{idx}")
        tool_instance = tools_by_name.get(tool_name)

        if tool_instance is None:
            error_msg = f"未找到工具: {tool_name}"
            logger.error(f"researcher[{researcher_id} - {idx}] {error_msg}")
            observations.append(error_msg)
            tool_outputs.append(
                ToolMessage(
                    content=error_msg,
                    name=tool_name,
                    tool_call_id=tool_call_id,
                )
            )
            emit_tool_call_trace(
                researcher_id,
                role,
                tool_name,
                tool_call_id,
                idx,
                current_iteration,
                "finish",
                status="missing_tool",
                error=error_msg,
            )
            continue

        args = tool_call.get("args") or {}
        if not isinstance(args, dict):
            logger.warning(
                f"researcher[{researcher_id} - {role.upper()} - {idx}] 工具参数格式异常: {type(args)}"
            )
            args = {"input": str(args)}
        if tool_name == "think_tool":
            args = normalize_think_tool_args(args)

        try:
            logger.info(
                f"researcher[{researcher_id} - {role.upper()} - {idx}] 工具 {tool_name} Called"
            )
            emit_tool_call_trace(
                researcher_id,
                role,
                tool_name,
                tool_call_id,
                idx,
                current_iteration,
                "start",
            )
            observation = await execute_tool_safely(tool_instance, args, config)
            obs_str = str(observation)
            obs_str = truncate_tool_observation(
                obs_str,
                configurable.research_model,
                hard_limit_tokens=5000,
            )
            logger.info(
                f"researcher[{researcher_id} - {role.upper()} - {idx}] 工具 {tool_name} 返回结果长度: {len(obs_str)}"
            )
            search_summary = None
            if is_search_tool_name(tool_name):
                search_tool_calls_this_round += 1
                search_summary = summarize_search_observation(tool_name, obs_str)
                search_observation_summaries.append(search_summary)
                if bool(search_summary.get("low_signal")):
                    low_signal_search_calls_this_round += 1
            observations.append(obs_str)
            tool_outputs.append(
                ToolMessage(
                    content=obs_str,
                    name=tool_name,
                    tool_call_id=tool_call_id,
                )
            )
            status = classify_tool_trace_status(tool_name, obs_str)
            emit_tool_call_trace(
                researcher_id,
                role,
                tool_name,
                tool_call_id,
                idx,
                current_iteration,
                "finish",
                status=status,
                result_length=len(obs_str),
                url_count=int(search_summary.get("url_count", 0) or 0)
                if search_summary
                else 0,
                source_count=int(search_summary.get("source_count", 0) or 0)
                if search_summary
                else 0,
                query_count=int(search_summary.get("query_count", 0) or 0)
                if search_summary
                else 0,
                low_signal=bool(search_summary.get("low_signal", False))
                if search_summary
                else False,
                domains=list(search_summary.get("domains", []) or [])
                if search_summary
                else [],
                titles_preview=list(search_summary.get("titles_preview", []) or [])
                if search_summary
                else [],
                result_preview=str(search_summary.get("result_preview", "") or "")
                if search_summary
                else "",
            )
            executed_tool_call = True
        except Exception as e:
            error_msg = f"工具 {tool_name} 执行失败: {str(e)}"
            logger.error(
                f"researcher[{researcher_id} - {role.upper()} - {idx}] {error_msg}"
            )
            observations.append(error_msg)
            tool_outputs.append(
                ToolMessage(
                    content=error_msg,
                    name=tool_name,
                    tool_call_id=tool_call_id,
                )
            )
            emit_tool_call_trace(
                researcher_id,
                role,
                tool_name,
                tool_call_id,
                idx,
                current_iteration,
                "finish",
                status="error",
                error=error_msg,
            )
            executed_tool_call = True

    exceeded_iterations = (
        state.get("tool_call_iterations", 0) >= configurable.max_react_tool_calls
    )
    research_complete_called = any(
        tool_call["name"] == "ResearchComplete"
        for tool_call in most_recent_message.tool_calls
    )

    if exceeded_iterations:
        logger.warning(
            f"子研究员达到最大工具调用次数 ({configurable.max_react_tool_calls})"
        )

    update_repair_state = {}
    if in_repair_mode and has_tool_calls:
        update_repair_state["repair_tool_calls_used"] = repair_tool_calls_used + 1
        update_repair_state["in_repair_mode"] = True

    previous_low_signal_streak = int(state.get("low_signal_search_streak", 0) or 0)
    if search_tool_calls_this_round > 0:
        next_low_signal_streak = (
            previous_low_signal_streak + 1
            if low_signal_search_calls_this_round == search_tool_calls_this_round
            else 0
        )
    else:
        next_low_signal_streak = previous_low_signal_streak
    update_repair_state["low_signal_search_streak"] = next_low_signal_streak
    accumulated_raw_notes = extend_researcher_raw_notes(
        state.get("raw_notes", []),
        review_seed_messages + tool_outputs,
    )

    if exceeded_iterations or research_complete_called:
        return route_completed_research_handoff(
            researcher_id=researcher_id,
            role=role,
            topic_summary=topic_summary,
            review_seed_messages=review_seed_messages,
            tool_outputs=tool_outputs,
            accumulated_raw_notes=accumulated_raw_notes,
            update_repair_state=update_repair_state,
            search_tool_calls_this_round=search_tool_calls_this_round,
            low_signal_search_calls_this_round=low_signal_search_calls_this_round,
            search_observation_summaries=search_observation_summaries,
            current_iteration=current_iteration,
            exceeded_iterations=exceeded_iterations,
            observation_emitter=emit_search_observation_assessment,
            route_logger=logger,
        )

    if next_low_signal_streak >= 2:
        gap_message = (
            f"连续 {next_low_signal_streak} 轮搜索未获得可用外部来源或有效证据，"
            "为避免 researcher 空转，提前结束检索并直接进入轻量压缩。"
        )
        logger.info(
            f"researcher[{researcher_id} - {role.upper()}] {gap_message}"
        )
        emit_search_observation_assessment(
            researcher_id,
            role,
            search_tool_calls_this_round,
            low_signal_search_calls_this_round,
            search_observation_summaries,
            "compress",
        )
        emit_researcher_trace(
            researcher_id,
            role,
            "handoff_compress",
            reason="low_signal_search_streak",
            tool_call_iterations=current_iteration,
            low_signal_search_streak=next_low_signal_streak,
        )
        return Command(
            goto="compress_research",
            update={
                "researcher_messages": review_seed_messages
                + tool_outputs
                + [SystemMessage(content=gap_message)],
                "raw_notes": extend_researcher_raw_notes(
                    accumulated_raw_notes,
                    [SystemMessage(content=gap_message)],
                ),
                "researcher_retry_count": 0,
                "skip_review_due_to_low_signal": True,
                **update_repair_state,
            },
        )

    logger.info(f"[{role.upper()}] {topic_summary}... - 继续研究，已完成工具执行")
    emit_search_observation_assessment(
        researcher_id,
        role,
        search_tool_calls_this_round,
        low_signal_search_calls_this_round,
        search_observation_summaries,
        "continue",
    )
    emit_researcher_trace(
        researcher_id,
        role,
        "loop_continue",
        tool_call_iterations=current_iteration,
        tool_call_count=len(tool_calls),
    )

    return Command(
        goto="researcher",
        update={
            "researcher_messages": tool_outputs,
            "raw_notes": accumulated_raw_notes,
            "researcher_retry_count": 0,
            **update_repair_state,
        },
    )


async def review_research(
    state: ResearcherState, config: RunnableConfig
) -> Command[Literal["researcher", "compress_research"]]:
    """审查研究内容质量，决定是否需要重新研究。

    此函数评估研究的质量和完整性，检测幻觉和内容不足。
    如果质量不达标，提供反馈并路由回研究员进行补充研究。

    Args:
        state: 包含研究消息和审查状态的当前研究员状态
        config: 运行时配置，包含审查设置

    Returns:
        Command: 返回命令，要么重新研究（researcher），要么进入压缩（compress_research）
    """

    set_trace_task_id_from_config(config)

    logger.info("=== 进入子节点: review_research ===")

    configurable = Configuration.from_runnable_config(config)

    if not configurable.enable_research_review:
        logger.info("研究审查已禁用，直接进入压缩阶段")
        return Command(goto="compress_research")

    review_count = state.get("review_count", 0)
    max_attempts = configurable.max_research_review_attempts
    in_repair_mode = state.get("in_repair_mode", False)
    repair_tool_calls_used = state.get("repair_tool_calls_used", 0)
    max_repair_tool_calls = configurable.max_repair_tool_calls
    main_budget_exhausted = (
        state.get("tool_call_iterations", 0) >= configurable.max_react_tool_calls
    )

    if review_count >= max_attempts:
        logger.warning(f"已达到最大审查次数 ({max_attempts})，进入压缩阶段")
        return Command(
            goto="compress_research",
            update={
                "last_review_decision": "fail",
                "review_feedback": "已达到最大审查次数",
                "review_count": review_count + 1,
                "in_repair_mode": False,
            },
        )

    researcher_messages = state.get("researcher_messages", [])
    research_topic = state.get("research_topic", "Unknown")
    researcher_id = state.get("researcher_id", "N/A")
    role = state.get("role", "general")

    emit_researcher_trace(
        researcher_id,
        role,
        "review_start",
        review_count=review_count + 1,
        max_attempts=max_attempts,
        topic_excerpt=str(research_topic)[:180],
    )

    logger.info(
        f"开始审查研究内容（第 {review_count + 1}/{max_attempts} 次），"
        f"主题: {research_topic[:50]}..."
    )

    review_messages, source_count, estimated_dimensions = build_review_messages(
        researcher_messages=researcher_messages,
        research_topic=research_topic,
        researcher_id=researcher_id,
        review_count=review_count,
        max_attempts=max_attempts,
    )

    review_model_config = build_review_model_config(configurable, config)
    review_model = build_structured_review_model(
        configurable_model=configurable_model,
        configurable=configurable,
        config=config,
    )
    review_failure_context = build_review_failure_context(
        review_count=review_count,
        max_attempts=max_attempts,
        in_repair_mode=in_repair_mode,
        main_budget_exhausted=main_budget_exhausted,
        repair_tool_calls_used=repair_tool_calls_used,
        max_repair_tool_calls=max_repair_tool_calls,
        configurable=configurable,
        researcher_id=researcher_id,
    )

    try:
        logger.debug("正在调用审查模型...")
        review_result = await invoke_with_timeout_and_retries(
            lambda: review_model.ainvoke(review_messages),
            timeout_seconds=configurable.llm_request_timeout_seconds,
            max_retries=configurable.llm_request_timeout_retries,
            log_label=f"审查模型[{researcher_id}]",
        )
        logger.debug(f"审查模型返回类型: {type(review_result)}")

        logger.info(
            f"审查结果: passes={review_result.passes_quality_check}, "
            f"hallucination={review_result.has_hallucination}, "
            f"confidence={review_result.confidence_score:.2f}, "
            f"sources={source_count}, dimensions={estimated_dimensions}"
        )

        soft_fail_issues: list[str] = []
        if source_count < 2:
            soft_fail_issues.append("独立来源不足（<2），建议补充更多交叉验证来源")
        if estimated_dimensions < 4:
            soft_fail_issues.append("分析维度覆盖不足（<4），建议补充现状/驱动/对比/风险等维度")

        confidence_threshold = configurable.research_review_confidence_threshold
        soft_fail_round_cap = max(configurable.review_soft_fail_max_rounds, 0)
        soft_fail_rounds_used = max(review_count - 1, 0)
        repair_budget_exhausted_now = in_repair_mode and repair_tool_calls_used >= max_repair_tool_calls

        if review_result.passes_quality_check and review_result.confidence_score >= confidence_threshold:
            allow_soft_fail = (
                bool(soft_fail_issues)
                and soft_fail_round_cap > 0
                and soft_fail_rounds_used < soft_fail_round_cap
                and review_count + 1 < max_attempts
                and not repair_budget_exhausted_now
            )
            if allow_soft_fail:
                merged_feedback = (
                    f"{review_result.feedback}\n\n质量增强建议：\n"
                    + "\n".join(f"- {issue}" for issue in soft_fail_issues)
                )
                guidance_message = (
                    "请继续补充研究以提升报告效果（准确性/丰富性/专业性）：\n"
                    + "\n".join(f"- {issue}" for issue in soft_fail_issues)
                    + "\n仅允许本轮补证，完成后再调用 ResearchComplete。"
                )
                logger.info(
                    "审查软失败：进入补证轮次（%s/%s）",
                    soft_fail_rounds_used + 1,
                    soft_fail_round_cap,
                )
                emit_researcher_trace(
                    researcher_id,
                    role,
                    "review_result",
                    status="soft_fail",
                    confidence=review_result.confidence_score,
                    review_count=review_count + 1,
                )
                return Command(
                    goto="researcher",
                    update={
                        "researcher_messages": [SystemMessage(content=guidance_message)],
                        "review_feedback": merged_feedback,
                        "last_review_decision": "fail",
                        "review_count": review_count + 1,
                        "in_repair_mode": in_repair_mode or main_budget_exhausted,
                    },
                )

            if soft_fail_issues:
                logger.info(
                    "审查通过但存在软失败建议，因阈值/预算限制直接收敛：issues=%s",
                    len(soft_fail_issues),
                )

            logger.info("审查通过，进入压缩阶段")
            emit_researcher_trace(
                researcher_id,
                role,
                "review_result",
                status="pass",
                confidence=review_result.confidence_score,
                review_count=review_count + 1,
            )
            return Command(
                goto="compress_research",
                update={
                    "last_review_decision": "pass",
                    "review_count": review_count + 1,
                    "in_repair_mode": False,
                },
            )
        else:
            logger.info(f"审查未通过: {review_result.feedback}")
            logger.info(f"具体问题: {', '.join(review_result.specific_issues)}")
            emit_researcher_trace(
                researcher_id,
                role,
                "review_result",
                status="fail",
                confidence=review_result.confidence_score,
                review_count=review_count + 1,
            )
            return handle_review_failure(review_result, **review_failure_context)

    except Exception as e:
        if isinstance(e, asyncio.TimeoutError):
            logger.error("审查模型调用超时，进入回退模式")
        else:
            logger.exception(f"审查过程中发生错误: {e}")

        try:
            fallback_model = configurable_model.with_config(review_model_config)
            fallback_response = await invoke_with_timeout_and_retries(
                lambda: fallback_model.ainvoke(review_messages),
                timeout_seconds=configurable.llm_request_timeout_seconds,
                max_retries=configurable.llm_request_timeout_retries,
                log_label=f"审查回退模型[{researcher_id}]",
            )

            logger.debug(f"回退模式: 模型响应类型: {type(fallback_response)}")

            review_result = parse_review_decision_from_fallback_response(
                fallback_response
            )
            if review_result is not None:
                logger.info("回退模式: 成功解析审查结果")

                if (
                    review_result.passes_quality_check
                    and review_result.confidence_score >= 0.7
                ):
                    emit_researcher_trace(
                        researcher_id,
                        role,
                        "review_result",
                        status="pass_fallback",
                        confidence=review_result.confidence_score,
                        review_count=review_count + 1,
                    )
                    return Command(
                        goto="compress_research",
                        update={
                            "last_review_decision": "pass",
                            "review_count": review_count + 1,
                            "in_repair_mode": False,
                        },
                    )

                emit_researcher_trace(
                    researcher_id,
                    role,
                    "review_result",
                    status="fail_fallback",
                    confidence=review_result.confidence_score,
                    review_count=review_count + 1,
                )
                return handle_review_failure(review_result, **review_failure_context)
            if isinstance(fallback_response, str) or hasattr(
                fallback_response,
                "content",
            ):
                logger.warning("回退模式: 未找到有效JSON对象")
            else:
                logger.warning(f"回退模式: 未处理的响应类型 {type(fallback_response)}")

        except Exception as fallback_e:
            logger.exception(f"回退模式执行失败: {fallback_e}")
            logger.debug(f"回退模式异常类型: {type(fallback_e)}")

        logger.info("审查失败，进入压缩阶段")
        emit_researcher_trace(
            researcher_id,
            role,
            "review_result",
            status="error",
            review_count=review_count + 1,
        )
        return Command(
            goto="compress_research",
            update={
                "last_review_decision": "fail",
                "review_feedback": "审查失败，进入压缩阶段",
                "review_count": review_count + 1,
                "in_repair_mode": False,
            },
        )




researcher_builder = StateGraph(
    ResearcherState,
    output_schema=ResearcherOutputState,
    context_schema=Configuration,
)

researcher_builder.add_node("researcher", researcher)
researcher_builder.add_node("researcher_tools", researcher_tools)
researcher_builder.add_node("review_research", review_research)
researcher_builder.add_node("compress_research", compress_research)

researcher_builder.add_edge(START, "researcher")
researcher_builder.add_edge("compress_research", END)

researcher_subgraph = researcher_builder.compile()
