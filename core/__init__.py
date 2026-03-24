"""Core package exports."""

from __future__ import annotations

from typing import Any


def compile_graph(*args: Any, **kwargs: Any):
    """Lazy import to avoid deep_researcher/core.graph circular imports in tests."""
    from .graph import compile_graph as _compile_graph

    return _compile_graph(*args, **kwargs)


__all__ = ["compile_graph"]
