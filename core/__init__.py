"""Core package exports."""

from __future__ import annotations

from typing import Any

from . import (
    mcp_clients,
    model_clients,
    search_clients,
    shared_utils,
    token_utils,
    tool_registry,
    tool_protocol,
)


def compile_graph(*args: Any, **kwargs: Any):
    """Lazy import so importing core does not eagerly compile graph dependencies."""
    from .graph import compile_graph as _compile_graph

    return _compile_graph(*args, **kwargs)


__all__ = [
    "compile_graph",
    "mcp_clients",
    "model_clients",
    "search_clients",
    "shared_utils",
    "token_utils",
    "tool_registry",
    "tool_protocol",
]
