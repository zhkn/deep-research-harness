"""Tests for lightweight shared helpers in core.utils."""

import pytest

from core.search_clients import (
    _build_zero_hit_retry_queries,
    _select_tavily_api_keys_for_request,
    get_tavily_api_keys,
    tavily_search_async,
    tavily_search,
    tokenize_query_for_relevance,
)
from core.shared_utils import coerce_optional_dict, normalize_mode_name, safe_ratio


def test_safe_ratio_returns_zero_for_invalid_denominator() -> None:
    assert safe_ratio(3, 0) == 0.0
    assert safe_ratio(3, "bad") == 0.0


def test_normalize_mode_name_maps_common_aliases() -> None:
    assert normalize_mode_name("standard") == "standard_report"
    assert normalize_mode_name("bounded") == "bounded_report"
    assert normalize_mode_name("evidence_gap") == "bounded_report"


def test_coerce_optional_dict_returns_empty_dict_for_non_dict() -> None:
    assert coerce_optional_dict(None) == {}
    assert coerce_optional_dict([]) == {}
    assert coerce_optional_dict({"a": 1}) == {"a": 1}


def test_get_tavily_api_keys_reads_multi_key_env(monkeypatch) -> None:
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setenv(
        "TAVILY_API_KEYS",
        "key-a,key-b\nkey-c key-a",
    )

    assert get_tavily_api_keys({}) == ["key-a", "key-b", "key-c"]


def test_select_tavily_api_keys_for_request_rotates_order() -> None:
    keys = ["key-a", "key-b", "key-c"]

    first = _select_tavily_api_keys_for_request(keys)
    second = _select_tavily_api_keys_for_request(keys)

    assert first in (
        ["key-a", "key-b", "key-c"],
        ["key-b", "key-c", "key-a"],
        ["key-c", "key-a", "key-b"],
    )
    assert second in (
        ["key-a", "key-b", "key-c"],
        ["key-b", "key-c", "key-a"],
        ["key-c", "key-a", "key-b"],
    )
    assert first != second


async def _valid_url(*args, **kwargs):
    return {"valid": True, "accessible": True, "final_url": args[0] if args else ""}


@pytest.mark.asyncio
async def test_tavily_search_keeps_low_confidence_fallback_hits(monkeypatch) -> None:
    async def fake_search_async(*args, **kwargs):
        return [
            {
                "query": "toyota solid-state battery mass production",
                "results": [
                    {
                        "title": "Toyota pilot line update",
                        "url": "https://global.toyota/example",
                        "content": "Toyota battery update",
                    },
                    {
                        "title": "Unrelated result",
                        "url": "https://example.com/other",
                        "content": "misc",
                    },
                ],
            }
        ]

    monkeypatch.setattr("core.search_clients.tavily_search_async", fake_search_async)
    monkeypatch.setattr("core.search_clients.validate_url", _valid_url)

    result = await tavily_search.ainvoke(
        {
            "queries": ["toyota solid-state battery mass production"],
            "include_raw_content": False,
        }
    )

    assert "Toyota pilot line update" in result
    assert "https://global.toyota/example" in result


def test_build_zero_hit_retry_queries_simplifies_overconstrained_queries() -> None:
    retry_queries = _build_zero_hit_retry_queries(
        [
            "all-solid-state battery interface impedance ≤1 Ω·cm² AND cycle life ≥1000 "
            "AND areal capacity ≥5 mAh·cm⁻² AND cost ≤70 $·kWh⁻¹ simultaneously achieved mass production timeline",
        ]
    )

    assert retry_queries
    assert "Ω" not in retry_queries[0]
    assert "simultaneously" not in retry_queries[0].lower()
    assert "all-solid-state" in retry_queries[0].lower()


def test_tokenize_query_for_relevance_splits_words_normally() -> None:
    tokens = tokenize_query_for_relevance(
        "Toyota solid-state battery official announcement"
    )

    assert "toyota" in tokens
    assert "solid-state" in tokens
    assert "battery" in tokens
    assert "official" not in tokens


@pytest.mark.asyncio
async def test_tavily_search_retries_once_with_relaxed_queries_on_zero_hits(monkeypatch) -> None:
    calls = []

    async def fake_search_async(queries, *args, **kwargs):
        calls.append(list(queries))
        if len(calls) == 1:
            return [{"query": query, "results": []} for query in queries]
        return [
            {
                "query": queries[0],
                "results": [
                    {
                        "title": "Toyota solid-state battery roadmap",
                        "url": "https://global.toyota/en/newsroom/example",
                        "content": "Official commercialization roadmap update.",
                    }
                ],
            }
        ]

    monkeypatch.setattr("core.search_clients.tavily_search_async", fake_search_async)
    monkeypatch.setattr("core.search_clients.validate_url", _valid_url)

    result = await tavily_search.ainvoke(
        {
            "queries": [
                "all-solid-state battery interface impedance ≤1 Ω·cm² AND cycle life ≥1000 "
                "AND areal capacity ≥5 mAh·cm⁻² AND cost ≤70 $·kWh⁻¹ simultaneously achieved mass production timeline"
            ],
            "include_raw_content": False,
        }
    )

    assert len(calls) == 2
    assert calls[1][0] != calls[0][0]
    assert "Toyota solid-state battery roadmap" in result


@pytest.mark.asyncio
async def test_tavily_search_falls_back_from_jdcloud_zero_hits_to_tavily_provider(
    monkeypatch,
) -> None:
    jdcloud_calls = []
    tavily_calls = []

    async def fake_jdcloud_search_async(search_queries, *args, **kwargs):
        jdcloud_calls.append(list(search_queries))
        return [{"query": query, "results": []} for query in search_queries]

    async def fake_tavily_search_async(search_queries, *args, **kwargs):
        tavily_calls.append(list(search_queries))
        return [
            {
                "query": search_queries[0],
                "results": [
                    {
                        "title": "Toyota official battery update",
                        "url": "https://global.toyota/en/newsroom/example",
                        "content": "Official update.",
                    }
                ],
            }
        ]

    monkeypatch.setenv("SEARCH_API", "baidu")
    monkeypatch.setenv("TAVILY_API_KEY", "dummy")
    monkeypatch.setattr("core.search_clients.jdcloud_search_async", fake_jdcloud_search_async)
    monkeypatch.setattr("core.search_clients.tavily_search_async", fake_tavily_search_async)
    monkeypatch.setattr("core.search_clients.validate_url", _valid_url)

    result = await tavily_search.ainvoke(
        {
            "queries": ["Toyota solid-state battery official announcement"],
            "include_raw_content": False,
        }
    )

    assert len(jdcloud_calls) == 2
    assert len(tavily_calls) == 1
    assert "Toyota official battery update" in result


@pytest.mark.asyncio
async def test_tavily_search_async_rotates_and_fails_over_across_keys(monkeypatch) -> None:
    captured_kwargs = []

    class FakeClient:
        def __init__(self, api_key: str):
            self.api_key = api_key

        async def search(self, **kwargs):
            captured_kwargs.append(kwargs)
            if self.api_key == "key-a":
                raise RuntimeError("rate limit")
            return {"query": kwargs["query"], "results": [{"title": self.api_key}]}

    monkeypatch.setenv("TAVILY_API_KEYS", "key-a,key-b,key-c")
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setattr("core.search_clients.AsyncTavilyClient", FakeClient)

    results = await tavily_search_async(
        ["Toyota solid-state battery"],
        include_raw_content=False,
    )

    assert results[0]["results"][0]["title"] in {"key-b", "key-c"}
    assert captured_kwargs
    assert captured_kwargs[0]["include_usage"] is True
