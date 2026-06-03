"""Brief-generation nodes for the top-level Deep Research graph.

顶层研究图中的澄清与研究简报节点。
"""

import asyncio
import logging
from datetime import datetime
from typing import Literal

from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, get_buffer_string
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END
from langgraph.types import Command

from core.configuration import Configuration
from core.model_clients import get_api_key_for_model, invoke_with_timeout_and_retries
from core.shared_utils import describe_exception_for_logs, get_today_str
from core.state import AgentState, ClarifyWithUser
from prompts.templates import (
    clarify_with_user_instructions,
    lead_researcher_prompt,
    transform_messages_into_research_topic_prompt,
)
from research_brief_utils import (
    build_heuristic_research_brief,
    extract_latest_user_request,
    normalize_research_brief_text,
)

logger = logging.getLogger("DeepResearch")

configurable_model = init_chat_model(
    configurable_fields=("model", "max_tokens", "api_key"),
)

async def clarify_with_user(
    state: AgentState, config: RunnableConfig
) -> Command[Literal["write_research_brief", "__end__"]]:
    """分析用户消息并在研究范围不明确时询问澄清问题。

    此函数确定用户请求在进行研究之前是否需要澄清。
    如果澄清功能被禁用或不需要，则直接进入研究阶段。

    Args:
        state: 包含用户消息的当前代理状态
        config: 运行时配置，包含模型设置和偏好

    Returns:
        Command: 返回命令，要么以澄清问题结束，要么继续研究简报
    """
    logger.info("=== 进入节点: clarify_with_user ===")

    configurable = Configuration.from_runnable_config(config)
    if not configurable.allow_clarification:
        logger.info("配置已禁用澄清功能，直接进入研究简报生成。")
        return Command(goto="write_research_brief")

    messages = state["messages"]
    model_config = {
        "model": configurable.research_model,
        "max_tokens": configurable.research_model_max_tokens,
        "api_key": get_api_key_for_model(configurable.research_model, config),
        "tags": ["langsmith:nostream"],
        "streaming": False,
    }

    clarification_model = (
        configurable_model.with_structured_output(ClarifyWithUser)
        .with_retry(stop_after_attempt=configurable.max_structured_output_retries)
        .with_config(model_config)
    )

    prompt_content = clarify_with_user_instructions.format(
        messages=get_buffer_string(messages),
        date=get_today_str(),
    )

    response_need_clarification = False
    response_question = ""
    response_verification = ""
    try:
        logger.debug("正在调用 LLM 判断是否需要澄清...")
        structured_resp = await invoke_with_timeout_and_retries(
            lambda: clarification_model.ainvoke(
                [HumanMessage(content=prompt_content)]
            ),
            timeout_seconds=configurable.llm_request_timeout_seconds,
            max_retries=configurable.llm_request_timeout_retries,
            log_label="澄清判断模型调用",
        )
        response_need_clarification = structured_resp.need_clarification
        response_question = structured_resp.question
        response_verification = structured_resp.verification
        logger.info(f"LLM 判断结果: 需要澄清={response_need_clarification}")
    except Exception as e:
        if isinstance(e, asyncio.TimeoutError):
            logger.error("澄清判断模型调用超时，回退到普通模式")
        else:
            logger.warning(f"结构化输出解析失败，回退到普通模式: {e}")
        fallback_model = init_chat_model(
            model=configurable.research_model,
            max_tokens=configurable.research_model_max_tokens,
            api_key=get_api_key_for_model(configurable.research_model, config),
            tags=["langsmith:nostream"],
        ).with_retry(stop_after_attempt=configurable.max_structured_output_retries)
        try:
            fallback_msg = await invoke_with_timeout_and_retries(
                lambda: fallback_model.ainvoke(
                    [HumanMessage(content=prompt_content)]
                ),
                timeout_seconds=configurable.llm_request_timeout_seconds,
                max_retries=configurable.llm_request_timeout_retries,
                log_label="澄清回退模型调用",
            )
        except asyncio.TimeoutError:
            logger.error("澄清回退模型调用超时，使用默认确认语")
            fallback_msg = None
        response_need_clarification = False
        response_question = ""
        response_verification = (
            getattr(fallback_msg, "content", str(fallback_msg))
            or "已收到你的输入，我们将开始研究。"
        )

    if response_need_clarification:
        logger.info(f"向用户提问澄清: {response_question}")
        return Command(
            goto=END, update={"messages": [AIMessage(content=response_question)]}
        )
    else:
        logger.info("无需澄清，开始生成研究简报。")
        return Command(
            goto="write_research_brief",
            update={"messages": [AIMessage(content=response_verification)]},
        )


async def write_research_brief(
    state: AgentState, config: RunnableConfig
) -> Command[Literal["build_research_plan"]]:
    """将用户消息转换为结构化研究简报并初始化监督器。

    此函数分析用户消息并生成一个聚焦的研究简报，
    用于指导研究监督器。同时设置初始监督器上下文，
    包含适当的提示和指令。

    Args:
        state: 包含用户消息的当前代理状态
        config: 运行时配置，包含模型设置

    Returns:
        Command: 返回命令，继续到研究监督器并传递初始化上下文
    """
    logger.info("=== 进入节点: write_research_brief ===")

    configurable = Configuration.from_runnable_config(config)
    current_year = datetime.now().year
    recent_five_years_range = f"{current_year - 4}-{current_year}"
    recent_five_years_list = ", ".join(
        str(year) for year in range(current_year - 4, current_year + 1)
    )
    user_request = extract_latest_user_request(state.get("messages", []))
    brief_timeout_seconds = min(configurable.llm_request_timeout_seconds, 35)
    research_model_config = {
        "model": configurable.research_model,
        "max_tokens": min(configurable.research_model_max_tokens, 1400),
        "api_key": get_api_key_for_model(configurable.research_model, config),
        "tags": ["langsmith:nostream"],
        "streaming": False,
        "temperature": 0.1,
        "top_p": 1,
    }

    research_brief_model = init_chat_model(
        model=configurable.research_model,
        max_tokens=min(configurable.research_model_max_tokens, 1400),
        api_key=get_api_key_for_model(configurable.research_model, config),
        tags=["langsmith:nostream"],
        streaming=False,
        temperature=0.1,
        top_p=1,
    ).with_retry(stop_after_attempt=configurable.max_structured_output_retries)

    prompt_content = transform_messages_into_research_topic_prompt.format(
        messages=get_buffer_string(state.get("messages", [])), date=get_today_str()
    )

    logger.debug("正在生成研究简报 (Research Brief)...")
    research_brief_text = ""
    try:
        brief_response = await invoke_with_timeout_and_retries(
            lambda: research_brief_model.ainvoke([HumanMessage(content=prompt_content)]),
            timeout_seconds=brief_timeout_seconds,
            max_retries=configurable.llm_request_timeout_retries,
            log_label="研究简报模型调用",
        )
        research_brief_text = normalize_research_brief_text(
            getattr(brief_response, "content", str(brief_response)),
            fallback_user_request=user_request,
        )
    except Exception as e:
        if isinstance(e, asyncio.TimeoutError):
            logger.error("研究简报模型调用超时，直接回退启发式简报")
        else:
            logger.warning(
                "研究简报生成失败，直接回退启发式简报: %s",
                describe_exception_for_logs(e),
            )
        research_brief_text = build_heuristic_research_brief(user_request)

    logger.info(f"研究简报生成完毕 (前100字): {research_brief_text}...")

    supervisor_system_prompt = lead_researcher_prompt.format(
        date=get_today_str(),
        max_concurrent_research_units=configurable.max_concurrent_research_units,
        max_researcher_iterations=configurable.max_researcher_iterations,
        current_year=current_year,
        recent_five_years_range=recent_five_years_range,
        recent_five_years_list=recent_five_years_list,
    )

    return Command(
        goto="build_research_plan",
        update={
            "research_brief": research_brief_text,
            "supervisor_messages": [
                SystemMessage(content=supervisor_system_prompt),
                HumanMessage(content=research_brief_text),
            ],
        },
    )
