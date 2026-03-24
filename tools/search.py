"""Search helpers used by core.utils."""

from __future__ import annotations

import asyncio
import os
import uuid
from typing import Any

import aiohttp

from core.configuration import SearchAPI


_JDCLOUD_SEARCH_APIS = {
    SearchAPI.BING,
    SearchAPI.BAIDU,
    SearchAPI.BOCHA,
    SearchAPI.GLM,
    SearchAPI.SOUGOU,
}

_JDCLOUD_MODEL_MAP = {
    SearchAPI.BAIDU: "search_baidu",
    SearchAPI.BING: "search_bing",
    SearchAPI.BOCHA: "search_bocha",
    SearchAPI.GLM: "search_bocha",
    SearchAPI.SOUGOU: "search_sougou",
}

_JDCLOUD_BIZ_MODEL_MAP = {
    SearchAPI.BOCHA: "search_bocha",
    SearchAPI.GLM: "search_std",
}


def is_jdcloud_search_api(search_api: Any) -> bool:
    """Return whether a search API value is backed by the JDCloud proxy."""
    if isinstance(search_api, SearchAPI):
        return search_api in _JDCLOUD_SEARCH_APIS
    try:
        normalized = SearchAPI(str(search_api))
    except Exception:
        return False
    return normalized in _JDCLOUD_SEARCH_APIS


def _normalize_jdcloud_api(search_api: Any) -> SearchAPI:
    if isinstance(search_api, SearchAPI):
        return search_api
    try:
        return SearchAPI(str(search_api))
    except Exception:
        return SearchAPI.BAIDU


def _jdcloud_endpoint(search_api: SearchAPI) -> str:
    if search_api in {SearchAPI.BOCHA, SearchAPI.GLM}:
        return os.getenv("JDCLOUD_LOCAL_SEARCH_ENDPOINT", "http://gpt-local.jd.com/v1/web-search")
    return os.getenv("JDCLOUD_SEARCH_ENDPOINT", "http://gpt-proxy.jd.com/v1/web-search")


def _jdcloud_auth_header(search_api: SearchAPI) -> str:
    api_key = os.getenv("JDCLOUD_SEARCH_API_KEY", "").strip()
    if not api_key:
        return ""
    if search_api in {SearchAPI.BOCHA, SearchAPI.GLM}:
        return f"Bearer {api_key}"
    return api_key


def _jdcloud_headers(search_api: SearchAPI) -> dict[str, str]:
    headers = {
        "Content-Type": "application/json",
        "x-ms-client-request-id": str(uuid.uuid4()),
    }
    auth_value = _jdcloud_auth_header(search_api)
    if auth_value:
        headers["Authorization"] = auth_value
    return headers


def _jdcloud_payload(
    *,
    query: str,
    max_results: int,
    search_api: SearchAPI,
    time_range: str = "year",
) -> dict[str, Any]:
    if search_api == SearchAPI.BAIDU:
        return {
            "model": _JDCLOUD_MODEL_MAP[search_api],
            "messages": [{"role": "user", "content": query}],
            "stream": False,
            "page": 1,
            "pageSize": max_results,
            "ext": {
                "block_websites": [],
                "search_recency_filter": time_range or "year",
                "edition": "lite",
            },
        }

    if search_api in {SearchAPI.BOCHA, SearchAPI.GLM}:
        ext: dict[str, Any] = {"count": max_results}
        if search_api == SearchAPI.BOCHA:
            freshness_map = {
                "day": "oneDay",
                "week": "oneWeek",
                "month": "oneMonth",
                "year": "oneYear",
                "d": "oneDay",
                "w": "oneWeek",
                "m": "oneMonth",
                "y": "oneYear",
            }
            ext["freshness"] = freshness_map.get(str(time_range or "month"), "oneMonth")
        return {
            "model": _JDCLOUD_MODEL_MAP[search_api],
            "bizModel": _JDCLOUD_BIZ_MODEL_MAP[search_api],
            "version": "v2",
            "ext": ext,
            "messages": [{"role": "user", "content": query}],
        }

    return {
        "model": _JDCLOUD_MODEL_MAP.get(search_api, f"search_{search_api.value}"),
        "messages": [{"role": "user", "content": query}],
        "stream": False,
        "page": 1,
        "pageSize": max_results,
        "ext": {"block_websites": [], "edition": "lite"},
    }


def _extract_results_list(data: dict[str, Any]) -> list[dict[str, Any]]:
    for key in ("results", "items", "data", "pageItems", "search_result"):
        value = data.get(key)
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
    return []


def _normalize_result_item(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "title": str(item.get("title") or "").strip(),
        "url": str(
            item.get("url")
            or item.get("link")
            or item.get("displayUrl")
            or ""
        ).strip(),
        "content": str(
            item.get("snippet")
            or item.get("summary")
            or item.get("content")
            or ""
        ).strip(),
    }


async def _single_jdcloud_query(
    query: str,
    max_results: int,
    provider: str,
    time_range: str = "year",
) -> dict[str, Any]:
    """Execute one JDCloud-backed query using the provider-specific protocol."""
    search_api = _normalize_jdcloud_api(provider)
    endpoint = _jdcloud_endpoint(search_api)
    timeout = aiohttp.ClientTimeout(
        total=float(os.getenv("JDCLOUD_SEARCH_TIMEOUT_SECONDS", "20"))
    )
    payload = _jdcloud_payload(
        query=query,
        max_results=max_results,
        search_api=search_api,
        time_range=time_range,
    )
    headers = _jdcloud_headers(search_api)

    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(endpoint, json=payload, headers=headers) as response:
                if response.status >= 400:
                    body = await response.text()
                    return {
                        "query": query,
                        "error": f"JDCloud search HTTP {response.status}: {body[:300]}",
                    }
                data = await response.json(content_type=None)
    except Exception as error:
        return {"query": query, "error": str(error)}

    results = _extract_results_list(data if isinstance(data, dict) else {})
    normalized_results = [
        _normalize_result_item(item)
        for item in results[:max_results]
        if _normalize_result_item(item).get("title") or _normalize_result_item(item).get("url")
    ]
    return {"query": query, "results": normalized_results}


async def jdcloud_search_async(
    search_queries: list[str],
    max_results: int,
    search_api: Any,
    time_range: str = "year",
    config: Any = None,
) -> list[dict[str, Any]]:
    """Execute JDCloud search queries asynchronously."""
    provider = (
        search_api.value
        if isinstance(search_api, SearchAPI)
        else str(search_api or SearchAPI.BAIDU.value)
    )
    tasks = [
        _single_jdcloud_query(
            query,
            max_results=max_results,
            provider=provider,
            time_range=time_range,
        )
        for query in search_queries
        if str(query or "").strip()
    ]
    if not tasks:
        return []
    return await asyncio.gather(*tasks)
