"""Tests for evidence-extraction guardrails."""

import pytest

from core.model_clients import invoke_with_timeout_and_retries
from core.shared_utils import load_json_relaxed
from evidence.extraction_guards import (
    compute_compact_fact_limit,
    compute_fact_extraction_chunk_budget,
    compute_safe_evidence_chunk_tokens,
    compute_safe_fact_limit,
    extract_partial_array_objects,
    sanitize_text_for_evidence_extraction,
)
from core.tool_protocol import normalize_search_tool_args
from modules.evidence_module import (
    build_fast_evidence_summary,
    build_heuristic_coverage_matrix,
    chunk_facts_for_reduce,
    classify_boundary_fact_signals,
    compute_citation_candidate_count,
    compute_fact_source_count,
    compute_section_coverage_ratio,
    estimate_fact_quality_score,
    normalize_source_url,
    select_facts_for_synthesis,
)


def test_compute_safe_evidence_chunk_tokens_does_not_expand_default_budget() -> None:
    assert compute_safe_evidence_chunk_tokens(6000, "openai:gpt-5") == 6000


def test_compute_safe_evidence_chunk_tokens_caps_large_budget() -> None:
    assert compute_safe_evidence_chunk_tokens(50000, "openai:gpt-5") == 40800


def test_compute_safe_fact_limit_respects_completion_budget() -> None:
    assert compute_safe_fact_limit(60, 2048) == 25
    assert compute_safe_fact_limit(60, 1024) == 12


def test_compute_compact_fact_limit_is_more_conservative() -> None:
    assert compute_compact_fact_limit(60, 2048) == 12
    assert compute_compact_fact_limit(60, 1024) == 6


def test_compute_fact_extraction_chunk_budget_caps_by_completion_budget() -> None:
    assert compute_fact_extraction_chunk_budget(6000, "openai:gpt-5", 2048) == 3072
    assert compute_fact_extraction_chunk_budget(6000, "openai:gpt-5", 1024) == 1536


def test_sanitize_text_for_evidence_extraction_removes_registry_noise() -> None:
    raw_text = """
Search results:
--- SOURCE 1: Example ---
URL: https://example.com
SUMMARY:
Useful fact here.

URL INVENTORY:
- Example | https://example.com | query: demo

<SOURCE_REGISTRY>
[{"title":"Example","url":"https://example.com"}]
</SOURCE_REGISTRY>
""".strip()

    cleaned = sanitize_text_for_evidence_extraction(raw_text)

    assert "Useful fact here." in cleaned
    assert "URL INVENTORY" not in cleaned
    assert "<SOURCE_REGISTRY>" not in cleaned


def test_load_json_relaxed_recovers_control_characters() -> None:
    raw_registry = '[{"title":"Bad\x0bTitle","url":"https://example.com"}]'

    parsed = load_json_relaxed(raw_registry)

    assert isinstance(parsed, list)
    assert parsed[0]["url"] == "https://example.com"
    assert parsed[0]["title"] == "Bad Title"


def test_extract_partial_array_objects_recovers_completed_fact_objects() -> None:
    raw_content = """
{
  "facts": [
    {"claim": "第一条事实", "source": "https://a.example"},
    {"claim": "第二条事实", "source": "https://b.example"},
    {"claim": "第三条事实"
  ]
}
""".strip()

    parsed = extract_partial_array_objects(raw_content, field_name="facts", max_items=5)

    assert len(parsed) == 2
    assert parsed[0]["claim"] == "第一条事实"
    assert parsed[1]["source"] == "https://b.example"


def test_normalize_search_tool_args_accepts_query_alias() -> None:
    normalized = normalize_search_tool_args(
        {
            "query": "solid state battery roadmap",
            "time_range": "year",
        }
    )

    assert normalized["queries"] == ["solid state battery roadmap"]
    assert normalized["time_range"] == "year"
    assert "query" not in normalized


def test_normalize_search_tool_args_fills_empty_queries_list() -> None:
    normalized = normalize_search_tool_args({})

    assert normalized["queries"] == []


@pytest.mark.asyncio
async def test_invoke_with_timeout_and_retries_retries_transient_model_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = {"count": 0}

    async def no_sleep(_: float) -> None:
        return None

    async def flaky_call() -> str:
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("Decode server is overloaded")
        return "ok"

    monkeypatch.setattr("core.model_clients.asyncio.sleep", no_sleep)

    result = await invoke_with_timeout_and_retries(
        flaky_call,
        timeout_seconds=1,
        max_retries=1,
        log_label="test-transient-retry",
    )

    assert result == "ok"
    assert calls["count"] == 2


def test_classify_boundary_fact_signals_detects_risk_and_uncertainty() -> None:
    fact = {
        "claim": "量产时间表存在争议，项目可能延迟，尚无企业达到规模商用门槛",
        "source": "",
        "time": "",
    }

    signals = classify_boundary_fact_signals(fact)

    assert "conflict" in signals
    assert "uncertainty" in signals
    assert "negative" in signals


def test_select_facts_for_synthesis_retains_counter_evidence() -> None:
    primary_fact = {
        "fact_id": "f1",
        "claim": "QuantumScape 在 2025 年披露单层固态电芯能量密度达到 400 Wh/kg，并给出验证测试结果。",
        "entity": "QuantumScape",
        "time": "2025",
        "value": "400",
        "unit": "Wh/kg",
        "source": "https://www.reuters.com/example-primary",
    }
    counter_fact = {
        "fact_id": "f2",
        "claim": "商业化时间表存在争议，量产可能延迟，尚无企业达到规模商用门槛。",
        "entity": "",
        "time": "",
        "value": "",
        "unit": "",
        "source": "",
    }
    noise_fact = {
        "fact_id": "f3",
        "claim": "公司官网介绍了产品布局。",
        "entity": "",
        "time": "",
        "value": "",
        "unit": "",
        "source": "",
    }

    scored_payload = []
    for item in (primary_fact, counter_fact, noise_fact):
        normalized = dict(item)
        score = estimate_fact_quality_score(normalized)
        normalized["quality_score"] = score
        normalized["composite_score"] = score["composite"]
        scored_payload.append(normalized)

    facts_payload, high_quality, low_quality, retained_boundary = (
        select_facts_for_synthesis(scored_payload)
    )
    selected_claims = [item["claim"] for item in facts_payload]
    retained_claims = [item["claim"] for item in retained_boundary]

    assert len(high_quality) == 1
    assert len(low_quality) == 2
    assert primary_fact["claim"] in selected_claims
    assert counter_fact["claim"] in selected_claims
    assert counter_fact["claim"] in retained_claims
    assert noise_fact["claim"] not in retained_claims


def test_estimate_fact_quality_score_penalizes_low_authority_ugc_domains() -> None:
    ugc_fact = {
        "fact_id": "f-ugc",
        "claim": "某企业宣称将在 2027 年实现 GWh 级量产。",
        "entity": "示例企业",
        "time": "2026",
        "value": "",
        "unit": "",
        "source": "https://xueqiu.com/123456/abcdef",
    }
    paper_fact = {
        "fact_id": "f-paper",
        "claim": "论文披露界面阻抗与循环稳定性的实验结果。",
        "entity": "示例团队",
        "time": "2026",
        "value": "",
        "unit": "",
        "source": "https://www.nature.com/articles/example",
    }

    ugc_score = estimate_fact_quality_score(ugc_fact)
    paper_score = estimate_fact_quality_score(paper_fact)

    assert ugc_score["authority"] < paper_score["authority"]
    assert ugc_score["authority"] <= 0.35


def test_normalize_source_url_recovers_doi_and_patent_links() -> None:
    assert (
        normalize_source_url("DOI:10.1038/s41560-024-01532-z 图 2c")
        == "https://doi.org/10.1038/s41560-024-01532-z"
    )
    assert (
        normalize_source_url("CN119302857A 实施例 4")
        == "https://patents.google.com/patent/CN119302857A"
    )


def test_select_facts_for_synthesis_caps_large_high_quality_sets() -> None:
    scored_payload = []
    for idx in range(60):
        fact = {
            "fact_id": f"f{idx}",
            "claim": f"样本企业 {idx} 在 2025 年披露关键指标达到 {300 + idx} Wh/kg，给出测试数据。",
            "entity": f"entity-{idx % 10}",
            "time": "2025",
            "value": str(300 + idx),
            "unit": "Wh/kg",
            "source": f"https://example.com/source-{idx % 20}",
        }
        normalized = dict(fact)
        score = estimate_fact_quality_score(normalized)
        normalized["quality_score"] = score
        normalized["composite_score"] = score["composite"]
        scored_payload.append(normalized)

    facts_payload, high_quality, low_quality, retained_boundary = (
        select_facts_for_synthesis(scored_payload)
    )

    assert len(high_quality) <= 36
    assert len(facts_payload) <= 48
    assert len(low_quality) == 0
    assert retained_boundary == []


def test_chunk_facts_for_reduce_splits_by_token_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "evidence.synthesis.count_tokens",
        lambda text, _model: len(str(text)) * 20,
    )

    facts = [
        {"fact_id": "f1", "claim": "a" * 40},
        {"fact_id": "f2", "claim": "b" * 40},
        {"fact_id": "f3", "claim": "c" * 40},
    ]

    batches = chunk_facts_for_reduce(
        facts,
        max_items_per_batch=10,
        max_batch_tokens=80,
        model_name="test-model",
    )

    assert len(batches) == 3
    assert [batch[0]["fact_id"] for batch in batches] == ["f1", "f2", "f3"]


def test_build_heuristic_coverage_matrix_routes_clusters_by_keywords() -> None:
    coverage = build_heuristic_coverage_matrix(
        [
            {"cluster_id": "c1", "topic": "量产进展与关键事实", "conflict_notes": ""},
            {"cluster_id": "c2", "topic": "同业对比与竞争格局", "conflict_notes": ""},
            {"cluster_id": "c3", "topic": "商业化延迟风险", "conflict_notes": ""},
        ]
    )

    assert "c1" in coverage["现状与关键事实"]
    assert "c2" in coverage["横向对比与差异"]
    assert "c3" in coverage["风险与不确定性"]


def test_build_fast_evidence_summary_limits_output_volume() -> None:
    summary = build_fast_evidence_summary(
        [
            "第一批摘要 " * 80,
            "第二批摘要 " * 80,
            "第三批摘要 " * 80,
            "第四批摘要 " * 80,
            "第五批摘要 " * 80,
        ],
        model_name="openai:gpt-5",
    )

    assert summary.count("\n- ") <= 4
    assert "另有 1 个批次摘要已折叠" in summary


def test_compute_section_coverage_ratio_counts_non_empty_sections() -> None:
    ratio = compute_section_coverage_ratio(
        {
            "现状与关键事实": ["c1"],
            "驱动因素与机制": [],
            "风险与不确定性": ["c2"],
            "业务影响与建议": [],
        }
    )

    assert ratio == 0.5


def test_compute_fact_source_count_counts_unique_normalized_sources() -> None:
    count = compute_fact_source_count(
        [
            {"source": "DOI:10.1038/s41560-024-01532-z"},
            {"source": "https://doi.org/10.1038/s41560-024-01532-z"},
            {"source": "https://example.com/report"},
        ]
    )

    assert count == 2


def test_compute_citation_candidate_count_merges_registry_and_fact_sources() -> None:
    count = compute_citation_candidate_count(
        [
            {"source": "https://example.com/report-a"},
            {"source": "CN119302857A"},
        ],
        [
            {"url": "https://example.com/report-a"},
            {"url": "https://example.com/report-b"},
        ],
    )

    assert count == 3
