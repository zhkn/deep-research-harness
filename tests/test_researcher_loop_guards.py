"""Tests for researcher low-signal loop guard helpers."""

from researcher_loop_utils import (
    build_compact_timeout_handoff,
    build_low_signal_research_summary,
    is_low_signal_search_observation,
    looks_like_planning_only_response,
    merge_raw_note_fragments,
    observation_signal_snapshot,
    summarize_search_observation,
)


def test_is_low_signal_search_observation_flags_empty_search_result() -> None:
    assert is_low_signal_search_observation("tavily_search", "")
    assert is_low_signal_search_observation("tavily_search", "未检索到相关结果")


def test_is_low_signal_search_observation_accepts_url_bearing_search_result() -> None:
    observation = "[1] 官方文档 https://example.com/doc\n[2] 白皮书 https://example.com/paper"

    assert is_low_signal_search_observation("tavily_search", observation) is False


def test_is_low_signal_search_observation_ignores_non_search_tools() -> None:
    assert is_low_signal_search_observation("think_tool", "需要调整策略") is False


def test_observation_signal_snapshot_distinguishes_gap_summary_from_fact_summary() -> None:
    low_signal = observation_signal_snapshot(
        {
            "compressed_research": "未获取到官方 PDF，当前存在证据缺口。",
            "raw_notes": ["无有效结果"],
            "evidence_facts": [],
        }
    )
    strong_signal = observation_signal_snapshot(
        {
            "compressed_research": (
                "Toyota Technical Workshop 2024-06-13 官方纪要披露目标 2027-28 量产，"
                "快充 10-80 % <=10 min。"
            ),
            "raw_notes": [],
            "evidence_facts": [],
        }
    )

    assert low_signal["low_signal"] is True
    assert strong_signal["low_signal"] is False


def test_observation_signal_snapshot_prefers_explicit_signal_snapshot() -> None:
    snapshot = observation_signal_snapshot(
        {
            "compressed_research": "占位文本",
            "raw_notes": [],
            "evidence_facts": [],
            "signal_snapshot": {
                "url_count": 3,
                "evidence_fact_count": 2,
                "low_signal": False,
            },
        }
    )

    assert snapshot == {
        "url_count": 3,
        "evidence_fact_count": 2,
        "low_signal": False,
    }


def test_build_low_signal_research_summary_produces_user_facing_boundary_text() -> None:
    summary = build_low_signal_research_summary(
        "主动健康管理产品架构中的 CRM 与触达矩阵",
        "未检索到官方产品白皮书\n未获取到公开接口文档",
        role="market",
    )

    assert "当前结论边界" in summary
    assert "证据缺口" in summary
    assert "主动健康管理产品架构" in summary


def test_build_compact_timeout_handoff_keeps_source_leads_without_raw_dump() -> None:
    oversized_line = "原始检索长段落" * 40
    handoff = build_compact_timeout_handoff(
        "agent harness 怎么开始搭建",
        "\n".join(
            [
                "未检索到官方快速开始文档",
                "无法确认该框架是否提供默认 sandbox 配置",
                oversized_line,
                "参考来源 https://example.com/guide",
                "备用来源 https://example.com/spec",
            ]
        ),
        role="general",
    )

    assert "Supervisor Handoff" in handoff
    assert "压缩阶段超时" in handoff
    assert "https://example.com/guide" in handoff
    assert "https://example.com/spec" in handoff
    assert oversized_line not in handoff


def test_looks_like_planning_only_response_detects_research_preamble() -> None:
    assert looks_like_planning_only_response(
        "### 研究启动声明\n第一步：锁定官方披露渠道"
    )


def test_summarize_search_observation_extracts_domains_titles_and_preview() -> None:
    observation = """
Search results:

--- SOURCE 1: Toyota Technical Workshop 2024 ---
URL: https://global.toyota/en/newsroom/corporate/123

SUMMARY:
Toyota discussed solid-state battery commercialization.

URL INVENTORY:
- Toyota Technical Workshop 2024 | https://global.toyota/en/newsroom/corporate/123 | query: toyota solid-state battery
""".strip()

    summary = summarize_search_observation("tavily_search", observation)

    assert summary["url_count"] == 1
    assert summary["source_count"] >= 1
    assert "global.toyota" in summary["domains"]
    assert any("Toyota Technical Workshop" in title for title in summary["titles_preview"])
    assert summary["query_count"] == 1
    assert summary["low_signal"] is False


def test_merge_raw_note_fragments_preserves_prior_search_evidence() -> None:
    class DummyMessage:
        def __init__(self, content: str) -> None:
            self.content = content

    merged = merge_raw_note_fragments(
        [
            "Search results:\nURL: https://example.com/a\nSUMMARY:\nAlpha",
        ],
        [
            DummyMessage("Search results:\nURL: https://example.com/b\nSUMMARY:\nBeta"),
            DummyMessage("Search results:\nURL: https://example.com/a\nSUMMARY:\nAlpha"),
        ],
    )

    merged_text = "\n\n".join(merged)
    assert "https://example.com/a" in merged_text
    assert "https://example.com/b" in merged_text
    assert merged_text.count("https://example.com/a") == 1
