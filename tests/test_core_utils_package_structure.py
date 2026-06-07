"""Tests for shared utility module boundaries."""

from __future__ import annotations


def test_core_utility_facades_expose_existing_helpers() -> None:
    from core import (
        mcp_clients,
        model_clients,
        search_clients,
        shared_utils,
        token_utils,
        tool_registry,
    )
    from core import utils

    assert shared_utils.safe_ratio is utils.safe_ratio
    assert shared_utils.extract_json_object_from_text is utils.extract_json_object_from_text
    assert search_clients.tavily_search is utils.tavily_search
    assert tool_registry.get_all_tools is utils.get_all_tools
    assert search_clients.get_all_tools is tool_registry.get_all_tools
    assert model_clients.invoke_with_timeout_and_retries is utils.invoke_with_timeout_and_retries
    assert model_clients.get_api_key_for_model is utils.get_api_key_for_model
    assert token_utils.count_tokens is utils.count_tokens
    assert token_utils.truncate_content_by_tokens is utils.truncate_content_by_tokens
    assert mcp_clients.load_mcp_tools is utils.load_mcp_tools


def test_token_helpers_are_defined_in_token_utils_module() -> None:
    from core import token_utils

    assert token_utils.count_tokens.__module__ == "core.token_utils"
    assert token_utils.truncate_content_by_tokens.__module__ == "core.token_utils"
    assert token_utils.split_content_by_tokens_with_overlap.__module__ == "core.token_utils"
    assert token_utils.compute_map_reduce_threshold.__module__ == "core.token_utils"


def test_shared_helpers_are_defined_in_shared_utils_module() -> None:
    from core import shared_utils

    assert shared_utils.safe_ratio.__module__ == "core.shared_utils"
    assert shared_utils.extract_json_object_from_text.__module__ == "core.shared_utils"
    assert shared_utils.load_json_relaxed.__module__ == "core.shared_utils"
    assert shared_utils.get_today_str.__module__ == "core.shared_utils"


def test_model_helpers_are_defined_in_model_clients_module() -> None:
    from core import model_clients

    assert (
        model_clients.invoke_with_timeout_and_retries.__module__
        == "core.model_clients"
    )
    assert model_clients.get_api_key_for_model.__module__ == "core.model_clients"
    assert model_clients.get_model_token_limit.__module__ == "core.model_clients"
    assert model_clients.is_token_limit_exceeded.__module__ == "core.model_clients"


def test_tavily_key_helpers_are_defined_in_search_clients_module() -> None:
    from core import search_clients

    assert search_clients.get_tavily_api_keys.__module__ == "core.search_clients"
    assert search_clients.get_tavily_api_key.__module__ == "core.search_clients"
    assert (
        search_clients._select_tavily_api_keys_for_request.__module__
        == "core.search_clients"
    )


def test_search_helpers_are_defined_in_search_clients_module() -> None:
    from core import search_clients

    assert search_clients.tavily_search.coroutine.__module__ == "core.search_clients"
    assert search_clients.tavily_search_async.__module__ == "core.search_clients"
    assert search_clients.validate_url.__module__ == "core.search_clients"
    assert search_clients.summarize_webpage.__module__ == "core.search_clients"
    assert search_clients.get_search_tool.__module__ == "core.search_clients"
    assert search_clients.tokenize_query_for_relevance.__module__ == "core.search_clients"
    assert search_clients._build_zero_hit_retry_queries.__module__ == "core.search_clients"


def test_mcp_helpers_are_defined_in_mcp_clients_module() -> None:
    from core import mcp_clients

    assert mcp_clients.get_mcp_access_token.__module__ == "core.mcp_clients"
    assert mcp_clients.get_tokens.__module__ == "core.mcp_clients"
    assert mcp_clients.fetch_tokens.__module__ == "core.mcp_clients"
    assert mcp_clients.load_mcp_tools.__module__ == "core.mcp_clients"
    assert mcp_clients.wrap_mcp_authenticate_tool.__module__ == "core.mcp_clients"


def test_tool_registry_helpers_are_defined_in_tool_registry_module() -> None:
    from core import tool_registry

    assert tool_registry.get_all_tools.__module__ == "core.tool_registry"


def test_tool_protocol_helpers_are_defined_in_tool_protocol_module() -> None:
    from core import tool_protocol

    assert tool_protocol.parse_tool_calls_from_content.__module__ == "core.tool_protocol"
    assert tool_protocol.normalize_search_tool_args.__module__ == "core.tool_protocol"
    assert tool_protocol.recover_tool_calls_from_invalid.__module__ == "core.tool_protocol"
    assert tool_protocol.extract_tool_calls_with_llm.__module__ == "core.tool_protocol"
    assert tool_protocol.normalize_think_tool_args.__module__ == "core.tool_protocol"
    assert tool_protocol.think_tool.coroutine is None
    assert tool_protocol.think_tool.func.__module__ == "core.tool_protocol"
    assert tool_protocol.get_notes_from_tool_calls.__module__ == "core.tool_protocol"
    assert tool_protocol.remove_up_to_last_ai_message.__module__ == "core.tool_protocol"
