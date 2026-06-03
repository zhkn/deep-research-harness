"""Model invocation and model metadata helpers."""

import asyncio
import json
import logging
import os
import re
from typing import Awaitable, Callable, Optional, TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig

from core.shared_utils import _summarize_exception_message

logger = logging.getLogger("DeepResearch")

T = TypeVar("T")
MAX_REPAIR_RETRIES = 3


def is_transient_model_error(error: Exception) -> bool:
    """Detect provider-side transient failures that merit a retry."""
    message = _summarize_exception_message(error, max_length=500).lower()
    markers = (
        "decode server is overloaded",
        "server is overloaded",
        "temporarily unavailable",
        "upstream request timeout",
        "try again later",
        "failed_response",
        "模型服务返回异常信息，无法处理",
    )
    return any(marker in message for marker in markers)


def is_output_length_error(error: Exception) -> bool:
    """Detect structured-output truncation caused by completion limits."""
    message = _summarize_exception_message(error, max_length=500).lower()
    markers = (
        "length limit was reached",
        "maximum context length",
        "max tokens",
        "token limit",
    )
    return any(marker in message for marker in markers)


async def invoke_with_timeout_and_retries(
    call_factory: Callable[[], Awaitable[T]],
    timeout_seconds: int,
    max_retries: int,
    log_label: str,
) -> T:
    """带超时与重试的异步调用包装。

    Async invocation wrapper with timeout and retry support.
    """
    attempt = 0
    while True:
        try:
            if timeout_seconds and timeout_seconds > 0:
                return await asyncio.wait_for(call_factory(), timeout=timeout_seconds)
            return await call_factory()
        except asyncio.TimeoutError:
            attempt += 1
            if attempt > max_retries:
                logger.error(f"{log_label} 调用超时，已达最大重试次数")
                raise
            logger.warning(f"{log_label} 调用超时，准备重试 ({attempt}/{max_retries})")
        except Exception as error:
            if not is_transient_model_error(error):
                raise
            attempt += 1
            if attempt > max_retries:
                logger.error(
                    f"{log_label} 临时模型错误，已达最大重试次数: "
                    f"{_summarize_exception_message(error)}"
                )
                raise
            backoff_seconds = min(8, 2 ** (attempt - 1))
            logger.warning(
                f"{log_label} 遇到临时模型错误，准备重试 "
                f"({attempt}/{max_retries}): {_summarize_exception_message(error)}"
            )
            await asyncio.sleep(backoff_seconds)


async def repair_json_using_llm(
    model: BaseChatModel, malformed_json: str, error_msg: str
) -> dict:
    """使用 LLM 修复格式错误的 JSON 字符串 (带重试机制)。"""

    logger.info("启动 JSON 修复流程...")
    logger.debug(f"待修复的错误 JSON (前500字符): {malformed_json[:500]}...")
    logger.debug(f"解析错误信息: {error_msg}")

    repair_prompt = f"""You are a JSON repair expert. The following text was intended to be a valid JSON object but contains syntax errors.

    <Error Description>
    {error_msg}
    </Error Description>

    <Malformed JSON>
    {malformed_json}
    </Malformed JSON>

    Please fix the JSON syntax errors (e.g., missing quotes, unescaped characters, trailing commas).
    Do NOT change the content/meaning of the summary or excerpts.
    Return ONLY the valid JSON object. Do not include markdown code blocks or explanations.
    """

    for attempt in range(MAX_REPAIR_RETRIES):
        try:
            logger.info(f"JSON 修复尝试 {attempt + 1}/{MAX_REPAIR_RETRIES}")

            response = await asyncio.wait_for(
                model.ainvoke([HumanMessage(content=repair_prompt)]), timeout=30.0
            )
            content = response.content

            if not content or not content.strip():
                logger.warning(f"尝试 {attempt + 1}：LLM 修复返回空内容")
                if attempt < MAX_REPAIR_RETRIES - 1:
                    await asyncio.sleep(1)
                    continue
                return {
                    "summary": malformed_json[:500] + " (修复响应为空)",
                    "key_excerpts": "修复期间 LLM 返回空响应。",
                }

            logger.info(f"修复模型返回的原始内容（前200字符）: {content[:200]}...")

            content = re.sub(r"^```json\s*", "", content)
            content = re.sub(r"^```\s*", "", content)
            content = re.sub(r"\s*```$", "", content)
            content = content.strip()

            if not content or not content.startswith("{"):
                logger.warning(
                    f"尝试 {attempt + 1}：清理后的内容不是有效的 JSON: {content[:100]}..."
                )
                if attempt < MAX_REPAIR_RETRIES - 1:
                    await asyncio.sleep(1)
                    continue
                return {
                    "summary": malformed_json[:500] + " (修复格式无效)",
                    "key_excerpts": "LLM 修复返回了非 JSON 格式。",
                }

            repaired_json = json.loads(content)
            logger.info(f"JSON 修复成功！(尝试 {attempt + 1}/{MAX_REPAIR_RETRIES})")
            return repaired_json

        except asyncio.TimeoutError:
            logger.warning(f"尝试 {attempt + 1}：JSON 修复 LLM 调用超时（30秒）")
            if attempt < MAX_REPAIR_RETRIES - 1:
                await asyncio.sleep(1)
                continue
            return {
                "summary": malformed_json[:500] + " (修复超时)",
                "key_excerpts": "JSON 修复超时。",
            }
        except (json.JSONDecodeError, Exception) as e:
            logger.warning(f"尝试 {attempt + 1}：JSON 修复失败 - {str(e)}")
            if attempt < MAX_REPAIR_RETRIES - 1:
                await asyncio.sleep(1)
                continue
            logger.exception("所有修复尝试都失败了，使用保底方案")
            return {
                "summary": malformed_json[:500] + " (JSON Repair Failed)",
                "key_excerpts": "Extraction failed due to malformed JSON.",
            }

    logger.error("所有修复尝试都失败了，使用保底方案")
    return {
        "summary": malformed_json[:500] + " (JSON Repair Failed)",
        "key_excerpts": "Extraction failed due to malformed JSON.",
    }


def is_token_limit_exceeded(
    exception: Exception, model_name: Optional[str] = None
) -> bool:
    """Determine if an exception indicates a token/context limit was exceeded.

    Args:
        exception: The exception to analyze
        model_name: Optional model name to optimize provider detection

    Returns:
        True if the exception indicates a token limit was exceeded, False otherwise
    """
    error_str = str(exception).lower()

    provider = None
    if model_name:
        model_str = str(model_name).lower()
        if model_str.startswith("openai:"):
            provider = "openai"
        elif model_str.startswith("anthropic:"):
            provider = "anthropic"
        elif model_str.startswith("gemini:") or model_str.startswith("google:"):
            provider = "gemini"

    if provider == "openai":
        return _check_openai_token_limit(exception, error_str)
    if provider == "anthropic":
        return _check_anthropic_token_limit(exception, error_str)
    if provider == "gemini":
        return _check_gemini_token_limit(exception, error_str)

    return (
        _check_openai_token_limit(exception, error_str)
        or _check_anthropic_token_limit(exception, error_str)
        or _check_gemini_token_limit(exception, error_str)
    )


def _check_openai_token_limit(exception: Exception, error_str: str) -> bool:
    """Check if exception indicates OpenAI token limit exceeded."""
    exception_type = str(type(exception))
    class_name = exception.__class__.__name__
    module_name = getattr(exception.__class__, "__module__", "")

    is_openai_exception = (
        "openai" in exception_type.lower() or "openai" in module_name.lower()
    )
    is_request_error = class_name in ["BadRequestError", "InvalidRequestError"]

    if is_openai_exception and is_request_error:
        token_keywords = ["token", "context", "length", "maximum context", "reduce"]
        if any(keyword in error_str for keyword in token_keywords):
            return True

    if hasattr(exception, "code") and hasattr(exception, "type"):
        error_code = getattr(exception, "code", "")
        error_type = getattr(exception, "type", "")

        if error_code == "context_length_exceeded" or error_type == "invalid_request_error":
            return True

    return False


def _check_anthropic_token_limit(exception: Exception, error_str: str) -> bool:
    """Check if exception indicates Anthropic token limit exceeded."""
    exception_type = str(type(exception))
    class_name = exception.__class__.__name__
    module_name = getattr(exception.__class__, "__module__", "")

    is_anthropic_exception = (
        "anthropic" in exception_type.lower() or "anthropic" in module_name.lower()
    )
    is_bad_request = class_name == "BadRequestError"

    if is_anthropic_exception and is_bad_request:
        if "prompt is too long" in error_str:
            return True

    return False


def _check_gemini_token_limit(exception: Exception, error_str: str) -> bool:
    """Check if exception indicates Google/Gemini token limit exceeded."""
    exception_type = str(type(exception))
    class_name = exception.__class__.__name__
    module_name = getattr(exception.__class__, "__module__", "")

    is_google_exception = (
        "google" in exception_type.lower() or "google" in module_name.lower()
    )
    is_resource_exhausted = class_name in [
        "ResourceExhausted",
        "GoogleGenerativeAIFetchError",
    ]

    if is_google_exception and is_resource_exhausted:
        return True

    if "google.api_core.exceptions.resourceexhausted" in exception_type.lower():
        return True

    return False


MODEL_TOKEN_LIMITS = {
    "openai:gpt-4.1-mini": 1047576,
    "openai:gpt-4.1-nano": 1047576,
    "openai:gpt-4.1": 1047576,
    "openai:gpt-4o-mini": 128000,
    "openai:gpt-4o": 128000,
    "openai:o4-mini": 200000,
    "openai:o3-mini": 200000,
    "openai:o3": 200000,
    "openai:o3-pro": 200000,
    "openai:o1": 200000,
    "openai:o1-pro": 200000,
    "openai:Kimi-K2-0905-jcloud": 262144,
    "openai:Kimi-K2-0905": 262144,
    "openai:Qwen3-235B-A22B": 65536,
    "openai:DeepSeek-V3.2": 65536,
    "anthropic:claude-opus-4": 200000,
    "anthropic:claude-sonnet-4": 200000,
    "anthropic:claude-3-7-sonnet": 200000,
    "anthropic:claude-3-5-sonnet": 200000,
    "anthropic:claude-3-5-haiku": 200000,
    "google:gemini-1.5-pro": 2097152,
    "google:gemini-1.5-flash": 1048576,
    "google:gemini-pro": 32768,
    "cohere:command-r-plus": 128000,
    "cohere:command-r": 128000,
    "cohere:command-light": 4096,
    "cohere:command": 4096,
    "mistral:mistral-large": 32768,
    "mistral:mistral-medium": 32768,
    "mistral:mistral-small": 32768,
    "mistral:mistral-7b-instruct": 32768,
    "ollama:codellama": 16384,
    "ollama:llama2:70b": 4096,
    "ollama:llama2:13b": 4096,
    "ollama:llama2": 4096,
    "ollama:mistral": 32768,
    "bedrock:us.amazon.nova-premier-v1:0": 1000000,
    "bedrock:us.amazon.nova-pro-v1:0": 300000,
    "bedrock:us.amazon.nova-lite-v1:0": 300000,
    "bedrock:us.amazon.nova-micro-v1:0": 128000,
    "bedrock:us.anthropic.claude-3-7-sonnet-20250219-v1:0": 200000,
    "bedrock:us.anthropic.claude-sonnet-4-20250514-v1:0": 200000,
    "bedrock:us.anthropic.claude-opus-4-20250514-v1:0": 200000,
    "anthropic.claude-opus-4-1-20250805-v1:0": 200000,
}

MODEL_INPUT_TOKEN_LIMITS = {
    "openai:gpt-5": 272000,
}


def get_model_token_limit(model_string: str) -> Optional[int]:
    """Look up the token limit for a specific model."""
    for model_key, token_limit in MODEL_TOKEN_LIMITS.items():
        if model_key in model_string:
            return token_limit
    return None


def get_model_input_token_limit(model_string: str) -> Optional[int]:
    """Look up the input token limit for a specific model, if known."""
    for model_key, token_limit in MODEL_INPUT_TOKEN_LIMITS.items():
        if model_key in model_string:
            return token_limit
    return None


def get_api_key_for_model(model_name: str, config: RunnableConfig) -> Optional[str]:
    """Get API key for a specific model from environment or config."""
    should_get_from_config = os.getenv("GET_API_KEYS_FROM_CONFIG", "false")
    normalized_model = model_name.lower()
    if should_get_from_config.lower() == "true":
        api_keys = config.get("configurable", {}).get("apiKeys", {})
        if not api_keys:
            return None
        if normalized_model.startswith("openai:"):
            return api_keys.get("OPENAI_API_KEY")
        if normalized_model.startswith("anthropic:"):
            return api_keys.get("ANTHROPIC_API_KEY")
        if normalized_model.startswith("google"):
            return api_keys.get("GOOGLE_API_KEY")
        return None

    if normalized_model.startswith("openai:"):
        return os.getenv("OPENAI_API_KEY")
    if normalized_model.startswith("anthropic:"):
        return os.getenv("ANTHROPIC_API_KEY")
    if normalized_model.startswith("google"):
        return os.getenv("GOOGLE_API_KEY")
    return None


__all__ = [
    "get_api_key_for_model",
    "get_model_input_token_limit",
    "get_model_token_limit",
    "invoke_with_timeout_and_retries",
    "is_output_length_error",
    "is_token_limit_exceeded",
    "is_transient_model_error",
    "repair_json_using_llm",
]
