"""Search and tool-loading helpers extracted from the legacy core.utils surface."""

import asyncio
import json
import logging
import os
import re
import unicodedata
from itertools import count
from threading import Lock
from typing import Annotated, Any, Dict, List, Literal, Optional, Union

import aiohttp
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from pydantic import Field
from tavily import AsyncTavilyClient

from core.configuration import Configuration, SearchAPI
from core.model_clients import get_api_key_for_model, repair_json_using_llm
from core.shared_utils import get_config_value, get_today_str
from core.state import Summary
from core.token_utils import count_tokens, truncate_content_by_tokens_preserving_urls
from prompts.templates import summarize_webpage_prompt
from tools.search import jdcloud_search_async, is_jdcloud_search_api

logger = logging.getLogger("DeepResearch")

_TAVILY_KEY_ROTATION_COUNTER = count()
_TAVILY_KEY_ROTATION_LOCK = Lock()

_LEGACY_EXPORTS = {
    "get_all_tools",
}


def _parse_tavily_api_keys(value: Any) -> list[str]:
    """Normalize Tavily key collections from env/config into a deduplicated list."""
    if value is None:
        return []

    raw_values: list[str] = []
    if isinstance(value, str):
        raw_values = value.replace("\n", ",").replace(";", ",").split(",")
    elif isinstance(value, (list, tuple, set)):
        raw_values = [str(item) for item in value]
    else:
        raw_values = [str(value)]

    keys: list[str] = []
    seen: set[str] = set()
    for raw_value in raw_values:
        normalized_value = (
            str(raw_value).replace("\n", " ").replace(";", " ").replace(",", " ")
        )
        for candidate in normalized_value.split():
            key = candidate.strip()
            if key and key not in seen:
                seen.add(key)
                keys.append(key)
    return keys


def get_tavily_api_keys(config: Optional[RunnableConfig] = None) -> list[str]:
    """Get all configured Tavily API keys from runtime config or environment."""
    should_get_from_config = os.getenv("GET_API_KEYS_FROM_CONFIG", "false")
    if should_get_from_config.lower() == "true":
        api_keys = (config or {}).get("configurable", {}).get("apiKeys", {})
        if not api_keys:
            return []
        return _parse_tavily_api_keys(
            api_keys.get("TAVILY_API_KEYS") or api_keys.get("TAVILY_API_KEY")
        )

    return _parse_tavily_api_keys(
        os.getenv("TAVILY_API_KEYS") or os.getenv("TAVILY_API_KEY")
    )


def _select_tavily_api_keys_for_request(api_keys: list[str]) -> list[str]:
    """Rotate Tavily keys in round-robin order for the next request."""
    if not api_keys:
        return []
    if len(api_keys) == 1:
        return list(api_keys)

    with _TAVILY_KEY_ROTATION_LOCK:
        start_index = next(_TAVILY_KEY_ROTATION_COUNTER) % len(api_keys)

    return api_keys[start_index:] + api_keys[:start_index]


def _mask_tavily_api_key(api_key: str) -> str:
    """Mask a Tavily API key for safe logs."""
    key = str(api_key or "").strip()
    if len(key) <= 10:
        return key[:3] + "..."
    return f"{key[:12]}...{key[-6:]}"


def get_tavily_api_key(config: RunnableConfig) -> Optional[str]:
    """Get the next Tavily API key from the rotation pool."""
    keys = get_tavily_api_keys(config)
    ordered_keys = _select_tavily_api_keys_for_request(keys)
    return ordered_keys[0] if ordered_keys else None


SEARCH_CONCURRENCY_LIMIT = 5
SUMMARIZATION_CONCURRENCY_LIMIT = 3
TAVILY_SEARCH_DESCRIPTION = (
    "Web search via JDCloud (bing/baidu/bocha/glm/sougou) or Tavily when configured. "
    "Useful for when you need to answer questions about current events. "
    "Keep the query list concise (max 5)."
)

SEARCH_QUERY_NOISE_TERMS = {
    "and",
    "or",
    "probability",
    "forecast",
    "study",
    "threshold",
    "thresholds",
    "simultaneously",
    "timeline",
    "roadmap",
    "commercialization",
    "mass",
    "production",
    "probabilities",
    "earliest",
    "market",
    "segment",
    "segments",
    "consumer",
    "electronics",
    "energy",
    "storage",
    "aviation",
    "military",
    "defense",
    "cost",
    "interface",
    "impedance",
    "cycle",
    "life",
    "areal",
    "capacity",
    "room",
    "temperature",
    "pilot",
    "scale",
    "official",
    "announcement",
    "all",
    "four",
    "critical",
    "metrics",
    "achieved",
    "achieve",
    "solid",
    "state",
    "battery",
    "batteries",
    "全固态电池",
    "量产",
    "时间表",
    "技术节点",
    "成本",
    "门槛",
    "市场",
    "概率",
}


def _simplify_zero_hit_search_query(query: str) -> str:
    normalized = unicodedata.normalize("NFKC", str(query or ""))
    normalized = re.sub(
        r"[≤≥≈≃≅≦≧Ω·•°℃%$€£¥_/,:;|()\[\]{}<>\"'`]+",
        " ",
        normalized,
    )
    normalized = normalized.replace("cm-2", "cm2").replace("kWh-1", "kWh")
    tokens = re.findall(
        r"[A-Za-z][A-Za-z0-9+\-]{1,}|[\u4e00-\u9fff]{2,8}|\d{4}",
        normalized,
    )

    kept: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        cleaned = token.strip()
        lowered = cleaned.lower()
        if not cleaned:
            continue
        if lowered in SEARCH_QUERY_NOISE_TERMS:
            continue
        if re.fullmatch(r"\d{1,3}", cleaned):
            continue
        if len(cleaned) == 1 and not cleaned.isdigit():
            continue
        if lowered in seen:
            continue
        seen.add(lowered)
        kept.append(cleaned)
        if len(kept) >= 10:
            break

    if not kept:
        return re.sub(r"\s+", " ", normalized).strip()[:120]

    return " ".join(kept).strip()[:120]


def _build_zero_hit_retry_queries(queries: list[str]) -> list[str]:
    retry_queries: list[str] = []
    seen: set[str] = set()
    for query in queries:
        original = re.sub(r"\s+", " ", str(query or "")).strip()
        simplified = _simplify_zero_hit_search_query(original)
        normalized = re.sub(r"\s+", " ", str(simplified or "")).strip()
        if not normalized or normalized == original:
            continue
        lowered = normalized.lower()
        if lowered in seen:
            continue
        seen.add(lowered)
        retry_queries.append(normalized)
        if len(retry_queries) >= 5:
            break
    return retry_queries


def tokenize_query_for_relevance(query: str) -> list[str]:
    """Extract lightweight relevance keywords from a search query."""
    if not query:
        return []

    lowered = query.lower().strip()
    if not lowered:
        return []

    stopwords = {
        "site",
        "filetype",
        "pdf",
        "doc",
        "docx",
        "ppt",
        "pptx",
        "html",
        "htm",
        "www",
        "http",
        "https",
        "com",
        "org",
        "net",
        "gov",
        "edu",
        "official",
        "press",
        "release",
        "investor",
        "presentation",
        "deck",
        "roadmap",
        "timeline",
        "earnings",
        "transcript",
        "call",
        "results",
        "news",
    }

    raw_tokens = re.split(r"[\s,;|/()\[\]{}<>\"'`]+", lowered)
    keywords: list[str] = []
    seen: set[str] = set()
    for token in raw_tokens:
        token = token.strip()
        if not token:
            continue
        if ":" in token:
            continue
        if token.isdigit():
            continue
        if token in stopwords:
            continue

        has_cjk = bool(re.search(r"[\u4e00-\u9fff]", token))
        if has_cjk:
            if len(token) < 2:
                continue
        else:
            token = re.sub(r"[^a-z0-9\-\+\.]", "", token)
            if len(token) < 3:
                continue

        if token and token not in seen:
            seen.add(token)
            keywords.append(token)
    return keywords


@tool(description=TAVILY_SEARCH_DESCRIPTION)
async def tavily_search(
    queries: List[str],
    topic: Literal["general", "news", "finance"] = "general",
    time_range: Optional[
        Literal["day", "week", "month", "year", "d", "w", "m", "y"]
    ] = None,
    include_raw_content: Annotated[
        Union[bool, Literal["markdown", "text"]],
        Field(
            description=(
                "Include the cleaned and parsed HTML content of each search result. "
                "markdown or true returns search result content in markdown format. "
                "text returns the plain text from the results and may increase latency."
            )
        ),
    ] = True,
    config: Optional[RunnableConfig] = None,
) -> str:
    """Fetch search results from Tavily and summarize when raw content is included.

    Args:
        queries: List of search queries to execute
        max_results: Maximum number of results to return per query
        topic: Topic filter for search results (general, news, or finance)
        time_range: Time filter (day/week/month/year or d/w/m/y)
        include_raw_content: Include cleaned HTML content for each result.
            markdown/true returns markdown; text returns plain text and may add latency.
        config: Runtime configuration for API keys and model settings

    Returns:
        Formatted string containing summarized search results

    Note:
        当某些查询失败时，工具会跳过错误响应并继续处理成功的查询。
        失败的查询会记录警告日志，便于调试。最终输出仅包含成功查询的结果。
    """
    max_results = 5
    include_raw_content_value = include_raw_content
    if isinstance(include_raw_content_value, str):
        lowered = include_raw_content_value.strip().lower()
        if lowered == "false":
            include_raw_content_value = False
        elif lowered == "true":
            include_raw_content_value = True

    include_raw_content_enabled = not (
        include_raw_content_value is False or include_raw_content_value is None
    )

    # Step 1: Execute search queries asynchronously
    configurable = Configuration.from_runnable_config(config)
    search_api_value = get_config_value(configurable.search_api)
    try:
        selected_search_api = SearchAPI(search_api_value)
    except ValueError:
        selected_search_api = SearchAPI.TAVILY

    if is_jdcloud_search_api(selected_search_api):
        search_results = await jdcloud_search_async(
            search_queries=queries,
            max_results=max_results,
            search_api=selected_search_api,
            time_range=time_range,
            config=config,
        )
    else:
        search_results = await tavily_search_async(
            queries,
            max_results=max_results,
            topic=topic,
            include_raw_content=include_raw_content_value,
            time_range=time_range,
            config=config,
        )
        for item in search_results:
            if not isinstance(item, dict):
                continue
            usage = item.get("usage")
            if usage is not None:
                logger.info(
                    "Tavily usage: query=%s usage=%s",
                    str(item.get("query", ""))[:120],
                    usage,
                )

    nonempty_queries = [str(query or "").strip() for query in queries if str(query or "").strip()]
    all_zero_hit = bool(search_results) and all(
        isinstance(item, dict)
        and "results" in item
        and not list(item.get("results") or [])
        for item in search_results
    )
    if all_zero_hit and nonempty_queries:
        retry_queries = _build_zero_hit_retry_queries(nonempty_queries)
        if retry_queries:
            logger.info(
                "搜索零命中，尝试一次轻量 query 松弛回退: original=%s retry=%s",
                [query[:120] for query in nonempty_queries[:5]],
                retry_queries,
            )
            if is_jdcloud_search_api(selected_search_api):
                retry_results = await jdcloud_search_async(
                    search_queries=retry_queries,
                    max_results=max_results,
                    search_api=selected_search_api,
                    time_range=time_range,
                    config=config,
                )
            else:
                retry_results = await tavily_search_async(
                    retry_queries,
                    max_results=max_results,
                    topic=topic,
                    include_raw_content=include_raw_content_value,
                    time_range=time_range,
                    config=config,
                )
            if any(
                isinstance(item, dict) and list(item.get("results") or [])
                for item in retry_results
            ):
                logger.info(
                    "搜索零命中回退成功: retry_queries=%d",
                    len(retry_queries),
                )
                search_results = retry_results
            else:
                logger.info("搜索零命中回退后仍无结果")
                if (
                    is_jdcloud_search_api(selected_search_api)
                    and get_tavily_api_key(config)
                ):
                    logger.info(
                        "当前 JDCloud provider 零命中，尝试一次 Tavily provider 回退"
                    )
                    provider_fallback_results = await tavily_search_async(
                        retry_queries or nonempty_queries,
                        max_results=max_results,
                        topic=topic,
                        include_raw_content=include_raw_content_value,
                        time_range=time_range,
                        config=config,
                    )
                    if any(
                        isinstance(item, dict) and list(item.get("results") or [])
                        for item in provider_fallback_results
                    ):
                        logger.info("Tavily provider 回退成功")
                        search_results = provider_fallback_results
                    else:
                        logger.info("Tavily provider 回退后仍无结果")

    successful_queries = [r for r in search_results if "results" in r]
    failed_queries = [r for r in search_results if "error" in r]

    logger.info(
        f"搜索查询统计 - 成功: {len(successful_queries)}, 失败: {len(failed_queries)}"
    )

    if failed_queries:
        logger.warning(
            f"失败的查询详情: {[f['query'] + ': ' + f['error'] for f in failed_queries]}"
        )

    # Get configuration for URL validation (before Step 2)

    # Step 2: Deduplicate results by URL and validate accessibility
    unique_results = {}
    validated_urls = {}

    def _score_search_result_relevance(
        keywords: list[str], title: str, content: str, url: str
    ) -> int:
        if not keywords:
            return 1
        title_l = (title or "").lower()
        content_l = (content or "").lower()
        url_l = (url or "").lower()
        score = 0
        for keyword in keywords:
            if not keyword:
                continue
            if keyword in title_l:
                score += 3
                continue
            if keyword in url_l:
                score += 2
                continue
            if keyword in content_l:
                score += 1
        return score

    def _extract_query_anchor_tokens(query: str, keywords: list[str]) -> list[str]:
        """Pick stronger entity-like tokens for stricter mismatch filtering."""
        generic_tokens = {
            "solid",
            "state",
            "battery",
            "batteries",
            "filing",
            "report",
            "market",
            "industry",
            "official",
            "announcement",
            "timeline",
            "roadmap",
            "量产",
            "产能",
            "公告",
            "技术",
            "风险",
            "研究",
            "路线",
            "材料",
            "供应链",
            "energy",
        }
        query_l = (query or "").lower()
        anchors: list[str] = []
        seen: set[str] = set()
        for keyword in keywords:
            cleaned = keyword.strip().lower()
            if (
                not cleaned
                or cleaned in generic_tokens
                or cleaned.isdigit()
                or len(cleaned) < 4
            ):
                continue
            if cleaned not in seen:
                seen.add(cleaned)
                anchors.append(cleaned)
        if ("site:sec.gov" in query_l or "site:gov" in query_l) and anchors:
            return anchors[:2]
        return anchors[:1]

    def _result_misses_query_anchor(
        query: str,
        anchor_tokens: list[str],
        title: str,
        url: str,
        score: int,
    ) -> bool:
        """Reject obvious entity mismatches for official-source queries."""
        if not anchor_tokens:
            return False
        query_l = (query or "").lower()
        if not any(marker in query_l for marker in ("site:sec.gov", "site:gov", "official", "公告")):
            return False
        title_l = (title or "").lower()
        url_l = (url or "").lower()
        if any(token in title_l or token in url_l for token in anchor_tokens):
            return False
        return score < 3

    for response in search_results:
        # 跳过错误响应 - 它们没有 'results' 键
        if "error" in response:
            logger.warning(f"搜索查询失败: {response.get('error')}")
            continue

        # 只处理包含有效结果的响应
        if "results" not in response:
            logger.warning(f"跳过格式错误的响应: {response}")
            continue

        query_keywords = tokenize_query_for_relevance(str(response.get("query", "")))
        anchor_tokens = _extract_query_anchor_tokens(
            str(response.get("query", "")),
            query_keywords,
        )
        scored_results: list[tuple[int, dict]] = []
        for result in response["results"]:
            try:
                score = _score_search_result_relevance(
                    query_keywords,
                    str(result.get("title", "")),
                    str(result.get("content", "")),
                    str(result.get("url", "")),
                )
            except Exception:
                score = 0
            scored_results.append((score, result))

        # Filter out obviously irrelevant hits when the provider returns noise.
        # 保底：如果全部被过滤，保留少量最高分结果避免“无结果”。
        minimum_score = 2 if query_keywords else 1
        filtered_results = []
        fallback_used = False
        for score, item in scored_results:
            if score < minimum_score:
                continue
            if _result_misses_query_anchor(
                str(response.get("query", "")),
                anchor_tokens,
                str(item.get("title", "")),
                str(item.get("url", "")),
                score,
            ):
                logger.debug(
                    "搜索结果实体锚点过滤：query=%s anchors=%s title=%s url=%s score=%d",
                    response.get("query", ""),
                    anchor_tokens,
                    str(item.get("title", ""))[:120],
                    str(item.get("url", ""))[:160],
                    score,
                )
                continue
            filtered_results.append(item)
        if not filtered_results and scored_results:
            scored_results.sort(key=lambda pair: pair[0], reverse=True)
            if not query_keywords:
                # If we cannot extract any keywords from the query, keep a small
                # sample to avoid returning empty results.
                filtered_results = [item for _, item in scored_results[:2]]
            else:
                # Keep a tiny low-confidence fallback sample when the provider
                # returned partially matching hits but strict filtering removed all.
                fallback_candidates = [
                    item for score, item in scored_results if score > 0
                ]
                if fallback_candidates:
                    filtered_results = fallback_candidates[:2]
                    fallback_used = True
                    logger.info(
                        "搜索结果相关性过滤后回退保留低置信结果: query=%s raw_hits=%d fallback_hits=%d top_score=%d",
                        str(response.get("query", ""))[:160],
                        len(scored_results),
                        len(filtered_results),
                        int(scored_results[0][0] or 0),
                    )
                else:
                    zero_score_candidates = [
                        item
                        for _, item in scored_results[:1]
                        if str(item.get("title") or item.get("url") or "").strip()
                    ]
                    if len(scored_results) <= 2 and zero_score_candidates:
                        filtered_results = zero_score_candidates
                        fallback_used = True
                        logger.info(
                            "搜索结果相关性过滤后回退保留零分候选: query=%s raw_hits=%d fallback_hits=%d",
                            str(response.get("query", ""))[:160],
                            len(scored_results),
                            len(filtered_results),
                        )
                    else:
                        # Provider returned only irrelevant hits (score==0 for all).
                        # Prefer returning nothing instead of polluting evidence with noise.
                        logger.debug(
                            "搜索结果相关性过滤：query=%s keywords=%s filtered_all=%d",
                            response.get("query", ""),
                            query_keywords[:12],
                            len(scored_results),
                        )
                        filtered_results = []
        logger.info(
            "搜索结果候选统计: query=%s raw_hits=%d filtered_hits=%d fallback_used=%s",
            str(response.get("query", ""))[:160],
            len(scored_results),
            len(filtered_results),
            fallback_used,
        )
        for result in filtered_results:
            url = result["url"]

            # Skip already validated URLs (deduplication)
            if url in validated_urls:
                validation_result = validated_urls[url]
            else:
                # Validate URL accessibility if enabled
                if configurable.enable_url_validation:
                    validation_result = await validate_url(
                        url, timeout=configurable.url_validation_timeout
                    )
                    validated_urls[url] = validation_result
                else:
                    # Skip validation, mark as valid by default
                    validation_result = {
                        "valid": True,
                        "accessible": True,
                        "final_url": url,
                    }
                    validated_urls[url] = validation_result

            # Only keep valid and accessible URLs
            if validation_result["valid"] and validation_result["accessible"]:
                # Use final_url if redirects occurred
                final_url = validation_result.get("final_url", url)

                # Handle redirect URL deduplication
                if final_url not in unique_results:
                    unique_results[final_url] = {
                        **result,
                        "query": response.get("query", "unknown"),
                        "original_url": url,
                        "final_url": final_url,
                        "validation": validation_result,
                    }
                    logger.debug(f"URL验证通过并保留: {final_url}")
            else:
                error_msg = validation_result.get(
                    "error",
                    f"不可访问 (状态码: {validation_result.get('status_code')})",
                )
                logger.warning(f"URL已过滤: {url}, 原因: {error_msg}")

    if not unique_results:
        return "No valid search results found. Please try different search queries or use a different search API."

    inventory_items = []
    for url, result in unique_results.items():
        inventory_items.append(
            {
                "title": result.get("title", ""),
                "url": url,
                "query": result.get("query", ""),
                "original_url": result.get("original_url", ""),
            }
        )

    has_raw_content = include_raw_content_enabled and any(
        result.get("raw_content") for result in unique_results.values()
    )
    if not has_raw_content:
        if include_raw_content_enabled:
            logger.info("搜索结果无 raw_content，跳过摘要步骤")
        summarized_results = {
            url: {
                "title": result["title"],
                "content": result.get("content", ""),
            }
            for url, result in unique_results.items()
        }
    else:
        # Step 3: Set up the summarization model with configuration
        configurable = Configuration.from_runnable_config(config)

        max_tokens_for_summarization = configurable.max_input_tokens

        # Initialize summarization model with minimal retry logic for JSON parsing errors
        # We set retry to 1 because we handle JSON parsing errors in summarize_webpage function
        model_api_key = get_api_key_for_model(configurable.summarization_model, config)
        summarization_model = init_chat_model(
            model=configurable.summarization_model,
            max_tokens=configurable.summarization_model_max_tokens,
            api_key=model_api_key,
            tags=["langsmith:nostream"],
            # 确保某些模型不会因为强制 tool_call 而报错
        ).with_retry(
            stop_after_attempt=configurable.max_structured_output_retries  # Minimal retry since we handle errors in summarize_webpage
        )

        # Step 4: Create summarization tasks (skip empty content)
        # Execute summarization tasks with bounded concurrency to improve throughput
        summary_semaphore = asyncio.Semaphore(SUMMARIZATION_CONCURRENCY_LIMIT)
        url_result_pairs = list(unique_results.items())

        async def summarize_single(result):
            try:
                if not result.get("raw_content"):
                    return None
                async with summary_semaphore:
                    return await summarize_webpage(
                        summarization_model,
                        result["raw_content"],
                        max_content_length=configurable.max_content_length,
                        max_input_tokens=max_tokens_for_summarization,
                        completion_budget=configurable.summarization_model_max_tokens,
                        timeout_seconds=configurable.summarization_timeout_seconds,
                    )
            except Exception as e:
                return f"Error summarizing webpage: {str(e)}"

        summaries = await asyncio.gather(
            *(summarize_single(result) for _, result in url_result_pairs)
        )

        # Step 5: Combine results with their summaries
        summarized_results = {
            url: {
                "title": result["title"],
                "content": result["content"] if summary is None else summary,
            }
            for (url, result), summary in zip(url_result_pairs, summaries)
        }

    # Step 7: Format the final output
    if not summarized_results:
        return "No valid search results found. Please try different search queries or use a different search API."

    formatted_output = "Search results: \n\n"
    for i, (url, result) in enumerate(summarized_results.items()):
        formatted_output += f"\n\n--- SOURCE {i + 1}: {result['title']} ---\n"
        formatted_output += f"URL: {url}\n\n"
        formatted_output += f"SUMMARY:\n{result['content']}\n\n"
        formatted_output += "\n\n" + "-" * 80 + "\n"

    if inventory_items:
        formatted_output += "\n\nURL INVENTORY:\n"
        for item in inventory_items:
            title = item.get("title") or item.get("url") or "Unknown"
            url = item.get("url", "")
            query = item.get("query", "")
            if query:
                formatted_output += f"- {title} | {url} | query: {query}\n"
            else:
                formatted_output += f"- {title} | {url}\n"
        formatted_output += "\n<SOURCE_REGISTRY>\n"
        formatted_output += json.dumps(inventory_items, ensure_ascii=False)
        formatted_output += "\n</SOURCE_REGISTRY>\n"

    return formatted_output


async def validate_url(
    url: str,
    timeout: int = 10,
    follow_redirects: bool = True,
) -> Dict[str, Any]:
    """验证URL的可访问性和有效性。

    Args:
        url: 待验证的URL
        timeout: 请求超时时间（秒）
        follow_redirects: 是否跟随重定向

    Returns:
        验证结果字典，包含：
        {
            "valid": bool,              # URL格式是否有效
            "accessible": bool,         # URL是否可访问（HTTP状态码2xx/3xx）
            "status_code": Optional[int], # HTTP状态码
            "final_url": Optional[str],  # 重定向后的最终URL
            "content_type": Optional[str], # Content-Type header
            "content_length": Optional[int], # Content-Length header
            "error": Optional[str]      # 错误信息（如果验证失败）
        }
    """
    result = {
        "valid": False,
        "accessible": False,
        "status_code": None,
        "final_url": None,
        "content_type": None,
        "content_length": None,
        "error": None,
    }

    # 基本URL格式验证
    try:
        from yarl import URL

        parsed_url = URL(url)
        if not parsed_url.scheme or parsed_url.scheme not in ["http", "https"]:
            result["error"] = f"不支持的协议: {parsed_url.scheme}"
            logger.debug(f"URL格式验证失败: {url}, 原因: {result['error']}")
            return result
    except ImportError:
        # 如果yarl不可用，使用正则表达式进行基本验证
        import re

        url_pattern = re.compile(
            r"^(https?:\/\/)"  # http:// or https://
            r"(([a-zA-Z0-9-]+\.)+"  # domain
            r"[a-zA-Z]{2,6})"  # top-level domain
            r"(\/[^?#]*)?"  # path
            r"(\?[^#]*)?"  # query
            r"(#.*)?$"  # fragment
        )
        if not url_pattern.match(url):
            result["error"] = "URL格式无效"
            logger.debug(f"URL格式验证失败: {url}, 原因: {result['error']}")
            return result
    except Exception as e:
        result["error"] = f"URL解析失败: {str(e)}"
        logger.debug(f"URL格式验证失败: {url}, 原因: {result['error']}")
        return result

    # URL格式有效
    result["valid"] = True

    # 禁用SSL验证以处理自签名证书
    connector = aiohttp.TCPConnector(ssl=False)

    try:
        async with aiohttp.ClientSession(
            connector=connector, timeout=aiohttp.ClientTimeout(total=timeout)
        ) as session:
            # 使用HEAD请求，不下载完整内容
            async with session.head(url, allow_redirects=follow_redirects) as response:
                result["status_code"] = response.status
                result["final_url"] = str(response.url) if response.url else url
                result["content_type"] = response.headers.get("Content-Type")
                result["content_length"] = response.headers.get("Content-Length")

                # 检查HTTP状态码
                if 200 <= response.status < 300:
                    result["accessible"] = True
                    logger.debug(
                        f"URL验证成功: {url} -> {result['final_url']}, 状态码: {response.status}"
                    )
                elif 300 <= response.status < 400:
                    # 重定向已经被处理，但如果没有follow_redirects
                    if not follow_redirects:
                        result["error"] = f"重定向未跟随: {response.status}"
                        logger.warning(
                            f"URL验证需要重定向: {url}, 状态码: {response.status}"
                        )
                    else:
                        # 如果启用了重定向但状态码仍然是3xx，可能达到了最大重定向次数
                        result["error"] = f"重定向次数过多: {response.status}"
                        logger.warning(f"URL验证失败: {url}, 原因: 达到最大重定向次数")
                else:
                    result["accessible"] = False
                    result["error"] = f"HTTP错误: {response.status}"
                    logger.warning(f"URL验证失败: {url}, 状态码: {response.status}")

    except asyncio.TimeoutError:
        result["error"] = f"请求超时（{timeout}秒）"
        result["accessible"] = False
        logger.warning(f"URL验证超时: {url}, 超时: {timeout}秒")
    except aiohttp.ClientError as e:
        result["error"] = f"连接错误: {str(e)}"
        result["accessible"] = False
        logger.warning(f"URL验证失败: {url}, 错误: {str(e)}")
    except Exception as e:
        result["error"] = f"未知错误: {str(e)}"
        result["accessible"] = False
        logger.exception(f"URL验证异常: {url}")
    finally:
        await connector.close()

    return result


async def tavily_search_async(
    search_queries: List[str],
    max_results: int = 3,
    topic: Literal["general", "news", "finance"] = "general",
    include_raw_content: Union[bool, Literal["markdown", "text"]] = True,
    time_range: Optional[
        Literal["day", "week", "month", "year", "d", "w", "m", "y"]
    ] = None,
    config: Optional[RunnableConfig] = None,
) -> List[Dict[str, Any]]:
    """Execute multiple Tavily search queries asynchronously.

    Args:
        search_queries: List of search query strings to execute
        max_results: Maximum number of results per query
        topic: Topic category for filtering results
        include_raw_content: Whether to include full webpage content
        time_range: Time filter (day/week/month/year or d/w/m/y)
        config: Runtime configuration for API key access

    Returns:
        List of search result dictionaries from Tavily API
    """
    api_keys = get_tavily_api_keys(config)
    ordered_api_keys = _select_tavily_api_keys_for_request(api_keys)
    if not ordered_api_keys:
        return [
            {"error": f"Error executing search query '{query}': Missing Tavily API key", "query": query}
            for query in search_queries
        ]
    if len(ordered_api_keys) > 1:
        logger.info(
            "Tavily key rotation selected primary key %s from pool_size=%d",
            _mask_tavily_api_key(ordered_api_keys[0]),
            len(ordered_api_keys),
        )

    # 禁用 SSL 验证以处理自签名证书（公司网络环境）
    # 注意：这不是生产环境的最佳实践，仅用于解决公司代理/自签名证书问题
    import httpx

    # 创建自定义的 httpx 客户端类
    class NoVerifyAsyncClient(httpx.AsyncClient):
        def __init__(self, *args, **kwargs):
            kwargs["verify"] = False
            super().__init__(*args, **kwargs)

    # 临时替换 httpx.AsyncClient
    original_client = httpx.AsyncClient
    httpx.AsyncClient = NoVerifyAsyncClient

    try:
        tavily_clients = {
            api_key: AsyncTavilyClient(api_key=api_key) for api_key in ordered_api_keys
        }
    finally:
        # 恢复原始的 httpx.AsyncClient
        httpx.AsyncClient = original_client

    # Execute search queries with bounded concurrency to balance speed and rate limits
    semaphore = asyncio.Semaphore(SEARCH_CONCURRENCY_LIMIT)

    async def run_single_query(query: str):
        async with semaphore:
            search_kwargs = {
                "query": query,
                "max_results": max_results,
                "include_raw_content": include_raw_content,
                "include_usage": True,
                "topic": topic,
            }
            if time_range:
                search_kwargs["time_range"] = time_range

            last_error = ""
            for attempt_index, api_key in enumerate(ordered_api_keys):
                try:
                    return await tavily_clients[api_key].search(**search_kwargs)
                except Exception as e:
                    last_error = str(e)
                    if attempt_index < len(ordered_api_keys) - 1:
                        logger.warning(
                            "Tavily query failed on key %s, trying next key: query=%s error=%s",
                            _mask_tavily_api_key(api_key),
                            query[:120],
                            last_error[:240],
                        )
                        continue
                    error_msg = f"Error executing search query '{query}': {last_error}"
                    return {"error": error_msg, "query": query}

    return await asyncio.gather(*(run_single_query(query) for query in search_queries))


def _normalize_summary_data(data: dict) -> dict:
    """
    辅助函数：清洗和规范化数据，解决 LLM 返回列表但 Pydantic 需要字符串的问题。
    """
    # 处理 key_excerpts：如果是列表，转换为 markdown 列表字符串
    if "key_excerpts" in data:
        excerpts = data["key_excerpts"]
        if isinstance(excerpts, list):
            # 将列表转换为带序号的字符串
            data["key_excerpts"] = "\n".join([f"- {str(item)}" for item in excerpts])
        elif not isinstance(excerpts, str):
            # 处理其他非字符串情况（如 None）
            data["key_excerpts"] = str(excerpts)

    # 处理 summary：确保是字符串
    if "summary" in data:
        if not isinstance(data["summary"], str):
            data["summary"] = str(data["summary"])

    return data


async def summarize_webpage(
    model: BaseChatModel,
    webpage_content: str,
    max_content_length: int = 50000,
    max_input_tokens: int = 35000,
    completion_budget: int = 4096,
    timeout_seconds: int = 180,
    allow_retry_on_overflow: bool = True,
) -> str:
    """Summarize webpage content using AI model with timeout protection and JSON repair."""

    original_length = len(webpage_content)

    if max_content_length and original_length > max_content_length:
        logger.info(
            f"原始网页内容长度 {original_length} 超过上限 {max_content_length}，执行截断"
        )
        webpage_content = webpage_content[:max_content_length]

    logger.info(
        f"开始总结网页，内容长度: {len(webpage_content)} (原始长度: {original_length})"
    )

    model_name = getattr(model, "model_name", "gpt-4o")
    if isinstance(model_name, str) and ":" in model_name:
        model_name = model_name.split(":")[-1]

    prompt_template = summarize_webpage_prompt.format(
        webpage_content="{content}", date=get_today_str()
    )
    template_tokens = count_tokens(prompt_template.replace("{content}", ""), model_name)

    # Reserve budget for completion to avoid hitting model context limits
    completion_budget = max(completion_budget, 1024)
    prompt_budget = max_input_tokens - completion_budget

    content_max_tokens = prompt_budget - template_tokens - 500

    if content_max_tokens < 1000:
        logger.warning(
            f"Token budget too low after template/completion deduction: {content_max_tokens} tokens. "
            f"Increasing to 1000 tokens minimum."
        )
        content_max_tokens = 1000

    content_tokens = count_tokens(webpage_content, model_name)
    logger.info(
        f"Token analysis: Template={template_tokens}, Content={content_tokens}, "
        f"Max allowed for content={content_max_tokens}, Total limit={max_input_tokens}"
    )

    if content_tokens > content_max_tokens:
        webpage_content = truncate_content_by_tokens_preserving_urls(
            webpage_content, content_max_tokens, model_name
        )

    def build_prompt(content: str) -> tuple[str, int]:
        prompt_content_local = summarize_webpage_prompt.format(
            webpage_content=content, date=get_today_str()
        )
        return prompt_content_local, count_tokens(prompt_content_local, model_name)

    prompt_content, final_tokens = build_prompt(webpage_content)
    logger.info(
        f"Final prompt token count: {final_tokens} / {prompt_budget} (input budget), completion budget={completion_budget}"
    )

    allowed_prompt_tokens = max(prompt_budget - 200, 1000)
    if final_tokens > allowed_prompt_tokens:
        # Truncate again based on the remaining budget minus template
        adjusted_content_max = max(allowed_prompt_tokens - template_tokens - 200, 500)
        logger.warning(
            f"Prompt tokens {final_tokens} exceed allowed {allowed_prompt_tokens}, truncating content to ~{adjusted_content_max} tokens"
        )
        webpage_content = truncate_content_by_tokens_preserving_urls(
            webpage_content, adjusted_content_max, model_name
        )
        prompt_content, final_tokens = build_prompt(webpage_content)
        logger.info(
            f"Recomputed prompt token count after truncation: {final_tokens} / {allowed_prompt_tokens}"
        )

    raw_content = ""

    try:
        # 1. 直接调用模型获取文本响应
        logger.info("正在调用 LLM 进行总结...")
        summary_response = await asyncio.wait_for(
            model.ainvoke([HumanMessage(content=prompt_content)]),
            timeout=timeout_seconds,
        )

        raw_content = summary_response.content
        logger.info("LLM 总结响应生成完毕")
        # logger.debug(f"LLM 原始响应内容 (Raw Output):\n{raw_content}")

        summary_obj = None

        # 2. 尝试解析 JSON
        import re
        import json

        # 清理 Markdown
        clean_content = re.sub(r"^```json\s*", "", raw_content)
        clean_content = re.sub(r"^```\s*", "", clean_content)
        clean_content = re.sub(r"\s*```$", "", clean_content)
        clean_content = clean_content.strip()

        try:
            data = json.loads(clean_content)

            # === 关键修复：在校验前规范化数据类型 ===
            # data = _normalize_summary_data(data)
            # ====================================

            summary_obj = Summary(**data)
            logger.debug("JSON 解析及类型转换成功")

        except (json.JSONDecodeError, TypeError, Exception) as json_err:
            # 捕获所有解析错误（包括 Pydantic 的 ValidationError）
            # 3. 解析失败，调用 LLM 进行修复
            logger.warning(f"初次处理失败: {json_err}。正在尝试调用 LLM 修复...")

            repaired_data = await repair_json_using_llm(
                model, raw_content, str(json_err)
            )

            # === 关键修复：修复后的数据也要规范化 ===
            # repaired_data = _normalize_summary_data(repaired_data)
            # ====================================

            summary_text = repaired_data.get("summary", "Summary generation failed.")
            excerpts_text = repaired_data.get("key_excerpts", ["No excerpts."])

            summary_obj = Summary(summary=summary_text, key_excerpts=excerpts_text)

        # 4. 格式化输出
        # 处理 key_excerpts 是列表的情况
        excerpts_content = summary_obj.key_excerpts
        if isinstance(excerpts_content, list):
            # 将列表转换为带编号的字符串，或者用换行符连接
            excerpts_str = "\n".join([f"- {item}" for item in excerpts_content])
        else:
            excerpts_str = str(excerpts_content)
        formatted_summary = (
            f"<summary>\n{summary_obj.summary}\n</summary>\n\n"
            f"<key_excerpts>\n{summary_obj.key_excerpts}\n</key_excerpts>"
        )

        logger.info("网页总结流程成功完成")
        return formatted_summary

    except asyncio.TimeoutError:
        logger.warning(f"总结任务超时 ({timeout_seconds}s)")
        return webpage_content[:1000] + "... (Timed out)"

    except Exception as e:
        error_text = str(e)
        context_overflow = "maximum context length" in error_text or "token count exceeds" in error_text

        if allow_retry_on_overflow and context_overflow:
            safe_prompt_budget = max(max_input_tokens - completion_budget, 1000)
            conservative_content_tokens = max(
                int((safe_prompt_budget - template_tokens) * 0.6), 500
            )

            logger.warning(
                f"Detected context/token overflow, retrying summarization with ~{conservative_content_tokens} content tokens"
            )

            truncated_content = truncate_content_by_tokens_preserving_urls(
                webpage_content, conservative_content_tokens, model_name
            )

            return await summarize_webpage(
                model,
                truncated_content,
                max_content_length=max_content_length,
                max_input_tokens=max_input_tokens,
                completion_budget=completion_budget,
                timeout_seconds=timeout_seconds,
                allow_retry_on_overflow=False,
            )

        logger.error(f"Summarization failed completely: {str(e)}")
        logger.exception("完整错误堆栈如下:")

        # 保底处理
        fallback_text = raw_content if raw_content else webpage_content[:1000]
        # 简单清理一下 JSON 符号，让它看起来像文本
        fallback_text = (
            fallback_text.replace("{", "")
            .replace("}", "")
            .replace('"summary":', "")
            .replace('"key_excerpts":', "\nKey Excerpts:")
        )
        return f"Summary (Fallback): {fallback_text[:2000]}..."


async def get_search_tool(search_api: SearchAPI):
    """Configure and return search tools based on the specified API provider.

    Args:
        search_api: The search API provider to use (Anthropic, OpenAI, Tavily, or None)

    Returns:
        List of configured search tool objects for the specified provider
    """
    if search_api == SearchAPI.ANTHROPIC:
        # Anthropic's native web search with usage limits
        return [{"type": "web_search_20250305", "name": "web_search", "max_uses": 5}]

    elif search_api == SearchAPI.OPENAI:
        # OpenAI's web search preview functionality
        return [{"type": "web_search_preview"}]

    elif search_api == SearchAPI.TAVILY or is_jdcloud_search_api(search_api):
        # Configure Tavily search tool with metadata
        search_tool = tavily_search
        search_tool.metadata = {
            **(search_tool.metadata or {}),
            "type": "search",
            "name": "web_search",
            "provider": search_api.value,
        }
        return [search_tool]

    elif search_api == SearchAPI.NONE:
        # No search functionality configured
        return []

    # Default fallback for unknown search API types
    return []


def __getattr__(name: str) -> Any:
    """Resolve compatibility exports that no longer live in this module."""
    if name not in _LEGACY_EXPORTS:
        raise AttributeError(f"module 'core.search_clients' has no attribute {name!r}")

    from core.tool_registry import get_all_tools

    return get_all_tools


__all__ = [
    "_build_zero_hit_retry_queries",
    "_select_tavily_api_keys_for_request",
    "get_all_tools",
    "get_search_tool",
    "get_tavily_api_key",
    "get_tavily_api_keys",
    "summarize_webpage",
    "tavily_search",
    "tavily_search_async",
    "tokenize_query_for_relevance",
    "validate_url",
]
