"""Tests for JDCloud search protocol helpers."""

from __future__ import annotations

from core.configuration import SearchAPI
from tools.search import (
    _extract_results_list,
    _jdcloud_headers,
    _jdcloud_payload,
    _normalize_result_item,
)


def test_jdcloud_payload_for_baidu_matches_chat_style_protocol() -> None:
    payload = _jdcloud_payload(
        query="北京美食",
        max_results=5,
        search_api=SearchAPI.BAIDU,
        time_range="week",
    )

    assert payload["model"] == "search_baidu"
    assert payload["messages"][0]["content"] == "北京美食"
    assert payload["pageSize"] == 5
    assert payload["ext"]["search_recency_filter"] == "week"


def test_jdcloud_payload_for_bocha_matches_local_protocol() -> None:
    payload = _jdcloud_payload(
        query="熊猫爱吃什么",
        max_results=3,
        search_api=SearchAPI.BOCHA,
        time_range="month",
    )

    assert payload["model"] == "search_bocha"
    assert payload["bizModel"] == "search_bocha"
    assert payload["version"] == "v2"
    assert payload["ext"]["count"] == 3
    assert payload["ext"]["freshness"] == "oneMonth"


def test_jdcloud_headers_use_bearer_for_local_providers(monkeypatch) -> None:
    monkeypatch.setenv("JDCLOUD_SEARCH_API_KEY", "secret")

    headers = _jdcloud_headers(SearchAPI.BOCHA)

    assert headers["Authorization"] == "Bearer secret"
    assert headers["x-ms-client-request-id"]


def test_extract_results_list_accepts_page_items_and_search_result() -> None:
    assert _extract_results_list({"pageItems": [{"title": "a"}]}) == [{"title": "a"}]
    assert _extract_results_list({"search_result": [{"title": "b"}]}) == [{"title": "b"}]


def test_normalize_result_item_accepts_real_demo_fields() -> None:
    item = {
        "title": "Toyota breakthrough",
        "url": "https://example.com",
        "snippet": "Official update",
        "displayUrl": "https://display.example.com",
    }

    normalized = _normalize_result_item(item)

    assert normalized == {
        "title": "Toyota breakthrough",
        "url": "https://example.com",
        "content": "Official update",
    }
