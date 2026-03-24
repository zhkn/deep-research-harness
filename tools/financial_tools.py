"""Minimal financial tool implementations required by the research service."""

import json
import time
from typing import Any, Optional

from langchain_core.tools import tool


_FINANCIAL_CACHE_ENABLED = False
_FINANCIAL_CACHE_TTL_SECONDS = 0.0
_FINANCIAL_CACHE_MAX_ENTRIES = 0
_FINANCIAL_CACHE: dict[tuple[str, str, str], tuple[float, str]] = {}


def configure_financial_cache(
    enable: bool,
    ttl_seconds: int,
    max_entries: int,
) -> None:
    """Configure the lightweight in-memory cache for the financial tool."""
    global _FINANCIAL_CACHE_ENABLED
    global _FINANCIAL_CACHE_TTL_SECONDS
    global _FINANCIAL_CACHE_MAX_ENTRIES

    _FINANCIAL_CACHE_ENABLED = bool(enable)
    _FINANCIAL_CACHE_TTL_SECONDS = max(0.0, float(ttl_seconds))
    _FINANCIAL_CACHE_MAX_ENTRIES = max(0, int(max_entries))
    if not _FINANCIAL_CACHE_ENABLED:
        _FINANCIAL_CACHE.clear()


async def autobots_financial_data_tool(
    credit_code: str,
    year: str = "",
    period: str = "annual",
) -> str:
    """Fallback financial data provider placeholder."""
    return json.dumps(
        {
            "success": False,
            "error": "financial backend is not configured in the current environment",
            "credit_code": credit_code,
            "year": year,
            "period": period,
        },
        ensure_ascii=False,
    )


def _cache_key(credit_code: str, year: str, period: str) -> tuple[str, str, str]:
    return (str(credit_code or "").strip(), str(year or "").strip(), str(period or "").strip())


def _read_cache(key: tuple[str, str, str]) -> Optional[str]:
    if not _FINANCIAL_CACHE_ENABLED:
        return None
    payload = _FINANCIAL_CACHE.get(key)
    if not payload:
        return None
    created_at, value = payload
    if _FINANCIAL_CACHE_TTL_SECONDS > 0 and time.time() - created_at > _FINANCIAL_CACHE_TTL_SECONDS:
        _FINANCIAL_CACHE.pop(key, None)
        return None
    return value


def _write_cache(key: tuple[str, str, str], value: str) -> None:
    if not _FINANCIAL_CACHE_ENABLED:
        return
    if _FINANCIAL_CACHE_MAX_ENTRIES > 0 and len(_FINANCIAL_CACHE) >= _FINANCIAL_CACHE_MAX_ENTRIES:
        oldest_key = min(_FINANCIAL_CACHE.items(), key=lambda item: item[1][0])[0]
        _FINANCIAL_CACHE.pop(oldest_key, None)
    _FINANCIAL_CACHE[key] = (time.time(), value)


@tool
async def financial_calculator_tool_tool(
    credit_code: str,
    year: str = "",
    period: str = "annual",
) -> str:
    """Fetch normalized financial data by credit code."""
    key = _cache_key(credit_code, year, period)
    cached = _read_cache(key)
    if cached is not None:
        return cached

    result = await autobots_financial_data_tool(
        credit_code=credit_code,
        year=year,
        period=period,
    )
    _write_cache(key, result)
    return result


financial_calculator_tool_tool.name = "financial_calculator_tool"
