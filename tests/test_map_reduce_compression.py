"""Pytest cases for map-reduce compression utilities."""

import os
import sys

import tiktoken

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.utils import (
    compute_map_reduce_threshold,
    split_content_by_tokens_with_overlap,
    truncate_content_preserving_head_tail,
)
from modules.researcher_module import (
    compute_local_evidence_chunk_limit,
    select_representative_chunk_indexes,
    should_retry_missing_tool_calls,
)


def _encoding_for_model():
    try:
        return tiktoken.encoding_for_model("gpt-4o")
    except Exception:
        return tiktoken.get_encoding("cl100k_base")


def _build_content(token_count: int) -> str:
    encoding = _encoding_for_model()
    base_tokens = encoding.encode("token ")
    if not base_tokens:
        base_tokens = encoding.encode("data ")
    multiplier = token_count // len(base_tokens) + 1
    tokens = (base_tokens * multiplier)[:token_count]
    return encoding.decode(tokens)


def test_split_content_by_tokens_with_overlap() -> None:
    encoding = _encoding_for_model()
    content = _build_content(200)
    max_tokens = 50
    overlap_ratio = 0.1
    overlap_tokens = int(max_tokens * overlap_ratio)

    chunks = split_content_by_tokens_with_overlap(
        content, max_tokens, overlap_ratio, model_name="gpt-4o"
    )

    assert len(chunks) > 1
    for chunk in chunks:
        assert len(encoding.encode(chunk)) <= max_tokens

    if overlap_tokens > 0:
        for idx in range(len(chunks) - 1):
            current_tokens = encoding.encode(chunks[idx])
            next_tokens = encoding.encode(chunks[idx + 1])
            assert current_tokens[-overlap_tokens:] == next_tokens[:overlap_tokens]


def test_split_content_by_tokens_without_overlap() -> None:
    encoding = _encoding_for_model()
    content = _build_content(180)
    max_tokens = 60

    chunks = split_content_by_tokens_with_overlap(
        content, max_tokens, overlap_ratio=0.0, model_name="gpt-4o"
    )

    combined_tokens: list[int] = []
    for chunk in chunks:
        combined_tokens.extend(encoding.encode(chunk))
    assert combined_tokens == encoding.encode(content)


def test_compute_map_reduce_threshold() -> None:
    assert compute_map_reduce_threshold(0, 200000) == 0
    assert compute_map_reduce_threshold(80000, None) == 80000
    assert compute_map_reduce_threshold(80000, 256000) == 80000
    assert compute_map_reduce_threshold(80000, 100000) == 40000


def test_truncate_content_preserving_head_tail() -> None:
    content = (
        "HEAD section with source A https://example.com/a\n\n"
        + _build_content(300)
        + "\n\nTAIL section with source B https://example.com/b"
    )
    truncated = truncate_content_preserving_head_tail(
        content,
        max_tokens=80,
        model_name="gpt-4o",
    )

    assert "https://example.com/a" in truncated
    assert "https://example.com/b" in truncated
    assert "[Truncated Middle]" in truncated


def test_should_retry_missing_tool_calls_only_for_initial_empty_round() -> None:
    assert should_retry_missing_tool_calls(
        retry_count=0,
        max_retries=1,
        tool_call_iterations=0,
        in_repair_mode=False,
        response_content="",
    )
    assert not should_retry_missing_tool_calls(
        retry_count=0,
        max_retries=1,
        tool_call_iterations=1,
        in_repair_mode=False,
        response_content="",
    )
    assert not should_retry_missing_tool_calls(
        retry_count=0,
        max_retries=1,
        tool_call_iterations=0,
        in_repair_mode=True,
        response_content="",
    )
    assert not should_retry_missing_tool_calls(
        retry_count=0,
        max_retries=1,
        tool_call_iterations=0,
        in_repair_mode=False,
        response_content="模型已经输出了一大段正文，但没有返回任何工具调用。",
    )


def test_compute_local_evidence_chunk_limit_prefers_fast_skip_for_large_inputs() -> None:
    assert compute_local_evidence_chunk_limit(600) == 0
    assert compute_local_evidence_chunk_limit(2500) == 4
    assert compute_local_evidence_chunk_limit(5000) == 3
    assert compute_local_evidence_chunk_limit(9000) == 2
    assert compute_local_evidence_chunk_limit(13000) == 0


def test_select_representative_chunk_indexes_spreads_samples() -> None:
    indexes = select_representative_chunk_indexes(total_chunks=8, max_chunks=3)

    assert indexes[0] == 0
    assert indexes[-1] == 7
    assert len(indexes) == 3
