"""Tests for the internal plan/verify stages of final report generation."""

import pytest

from report_generation_utils import (
    build_report_plan,
    build_report_verification_result,
    identify_underfilled_report_sections,
)
from pipeline.final_report_sections import resolve_section_attempt_plan
from pipeline.final_report_prompting import build_section_generation_prompt
from pipeline.final_report_orchestration import generate_parallel_report_from_contract
from pipeline.final_report_finalization import finalize_report_for_verification
from pipeline.final_report_state import (
    build_failure_report_update,
    build_success_report_update,
)
from pipeline.final_report_fallback import (
    build_deterministic_report_from_contract,
    build_fallback_report_update,
    build_deterministic_fallback_result,
    prepare_fallback_report_output,
)
from pipeline.final_report_verification import run_report_verification_repairs
from pipeline.final_report_repair import (
    apply_section_supplements_to_report_body,
    build_global_length_repair_prompt,
    build_incremental_expansion_prompt,
    build_section_budget_repair_prompt,
    parse_section_supplements,
    prepare_length_repair_output,
    prepare_single_repair_output,
    run_global_length_repair,
    run_incremental_expansion,
    run_monolithic_report_repair,
    run_section_budget_repair,
    should_accept_length_repair,
)
from pipeline.final_report_postprocess import (
    apply_reference_supplements_to_report,
    resolve_report_length_policy,
)
from pipeline.final_report_coverage_repair import apply_grounding_and_maybe_repair
from pipeline.final_report_length_repair import apply_length_repairs
from pipeline.final_report_handoff import finalize_and_verify_report
from pipeline.final_report_token_retry import handle_token_limit_retry
from pipeline.final_report_contract import generate_report_contract_with_plan


def test_build_report_plan_preserves_contract_and_evidence_keys() -> None:
    contract = {
        "title": "固态电池研究报告",
        "sections": [
            {
                "title": "1. 执行摘要",
                "purpose": "收束关键结论",
                "write_mode": "summary",
                "target_chars": 1800,
                "evidence_keys": ["执行摘要", "风险与不确定性"],
            },
            {
                "title": "2. 风险与不确定性",
                "purpose": "说明争议与缺口",
                "write_mode": "parallel",
                "target_chars": 2600,
                "evidence_keys": ["风险与不确定性"],
            },
        ],
    }

    plan = build_report_plan(
        contract,
        "bounded_report",
        {
            "执行摘要": ["- 公开证据仍偏薄[1]"],
            "风险与不确定性": ["- 成本与量产时间存在冲突披露[2]"],
        },
        coverage_ratio=0.22,
        fact_source_count=2,
        reference_count=2,
        hard_evidence_gap=True,
    )

    assert plan["mode"] == "bounded_report"
    assert plan["outline"] == ["1. 执行摘要", "2. 风险与不确定性"]
    assert plan["sections"][0]["available_evidence_keys"] == [
        "执行摘要",
        "风险与不确定性",
    ]
    assert plan["metrics"]["hard_evidence_gap"] is True


def test_build_report_verification_result_accepts_grounded_standard_report() -> None:
    long_body = "\n\n".join(
        [
            "这一部分基于公开来源对技术路径、量产节奏、风险暴露和验证边界做系统论证，并把关键判断挂到可核验引用上[1][2]。"
            for _ in range(40)
        ]
    )
    report = """
# 固态电池研究报告

## 1. 执行摘要

{long_body}

## 2. 风险与不确定性

{long_body}

## 参考资料
[1] Example A - https://example.com/a
[2] Example B - https://example.com/b
""".strip().format(long_body=long_body)
    contract = {
        "title": "固态电池研究报告",
        "sections": [
            {"title": "1. 执行摘要"},
            {"title": "2. 风险与不确定性"},
        ],
    }

    result = build_report_verification_result(
        report,
        contract,
        "standard_report",
    )

    assert result["passes"] is True


def test_resolve_report_length_policy_uses_compact_contract_limits() -> None:
    policy = resolve_report_length_policy(
        {"compact_answer": True, "target_min_chars": 900, "allow_length_expansion": False},
        configured_min_chars=5000,
        configured_expand_rounds=3,
    )

    assert policy["target_min_chars"] == 900
    assert policy["expand_rounds"] == 0


def test_resolve_report_length_policy_uses_config_for_standard_contract() -> None:
    policy = resolve_report_length_policy(
        {"title": "标准报告"},
        configured_min_chars=5000,
        configured_expand_rounds=3,
    )

    assert policy["target_min_chars"] == 5000
    assert policy["expand_rounds"] == 3


def test_apply_reference_supplements_to_report_skips_deterministic_report() -> None:
    calls: list[str] = []
    report = "# 报告\n\n正文[1]。\n\n## 参考资料\n[1] A - https://example.com"

    result = apply_reference_supplements_to_report(
        report,
        used_deterministic_report=True,
        reference_lines=["[1] A - https://example.com"],
        section_cluster_packets={"执行摘要": []},
        supplement_builder=lambda *args, **kwargs: calls.append("builder") or [],
        supplement_inserter=lambda body, supplements: calls.append("inserter") or body,
        source_ensurer=lambda body, refs: calls.append("ensurer") or body,
    )

    assert result == report
    assert calls == []


def test_apply_reference_supplements_to_report_inserts_and_restores_sources() -> None:
    builder_inputs: list[tuple[str, list[str], dict, int]] = []
    report = "# 报告\n\n## 1. 执行摘要\n\n正文。\n\n## 参考资料\n[1] A - https://example.com"
    reference_lines = ["[1] A - https://example.com"]
    section_cluster_packets = {"执行摘要": [{"fact": "补充事实"}]}

    def supplement_builder(
        body: str,
        *,
        reference_lines: list[str],
        section_cluster_packets: dict,
        max_sections: int,
    ) -> list[dict]:
        builder_inputs.append(
            (body, reference_lines, section_cluster_packets, max_sections)
        )
        return [{"section": "1. 执行摘要", "body": "补充内容[1]。"}]

    result = apply_reference_supplements_to_report(
        report,
        used_deterministic_report=False,
        reference_lines=reference_lines,
        section_cluster_packets=section_cluster_packets,
        supplement_builder=supplement_builder,
        supplement_inserter=lambda body, supplements: body + "\n\n" + supplements[0]["body"],
        source_ensurer=lambda body, refs: body + "\n\n## 参考资料\n" + "\n".join(refs),
    )

    assert builder_inputs == [
        (
            "# 报告\n\n## 1. 执行摘要\n\n正文。",
            reference_lines,
            section_cluster_packets,
            5,
        )
    ]
    assert "补充内容[1]。" in result
    assert result.endswith("[1] A - https://example.com")


@pytest.mark.asyncio
async def test_apply_grounding_and_maybe_repair_accepts_monolithic_result() -> None:
    repair_calls: list[str] = []

    async def repair_runner(**kwargs) -> dict:
        repair_calls.append(kwargs["final_report_prompt"])
        return {
            "accepted": True,
            "report_with_appendix": "修复后报告[1]",
            "raw_content": "修复后原文[1]",
            "coverage_ratio": 0.92,
            "uncovered_clusters": [],
            "coverage_total": 5,
            "covered_count": 5,
            "body_reference_count": 4,
        }

    result = await apply_grounding_and_maybe_repair(
        final_report_raw_content="并行原文",
        report_with_appendix="并行报告",
        findings="发现",
        used_deterministic_report=False,
        used_parallel_report=True,
        hard_evidence_gap=False,
        coverage_threshold=0.8,
        evidence_clusters=[],
        citation_map={},
        reference_lines=["[1] A - https://example.com"],
        coverage_matrix={},
        fact_lookup={},
        active_contract_for_repair={"title": "报告"},
        source_fact_counts={"a": 1},
        build_base_prompt=lambda active_findings: f"prompt:{active_findings}",
        configurable_model=object(),
        writer_model_config={"tags": ["writer"]},
        grounding_measurer=lambda *args, **kwargs: (0.2, ["c1"], 5, 1, 1, 3),
        grounding_applier=lambda report, **kwargs: (
            "并行报告+锚定",
            0.3,
            ["c1"],
            5,
            2,
            1,
        ),
        monolithic_repair_decider=lambda **kwargs: True,
        monolithic_repair_runner=repair_runner,
    )

    assert repair_calls == ["prompt:发现"]
    assert result["report_with_appendix"] == "修复后报告[1]"
    assert result["final_report_raw_content"] == "修复后原文[1]"
    assert result["used_parallel_report"] is False
    assert result["coverage_ratio"] == 0.92
    assert result["uncovered_clusters"] == []
    assert result["coverage_total"] == 5
    assert result["covered_count"] == 5
    assert result["body_reference_count"] == 4
    assert result["minimum_body_references"] == 3


@pytest.mark.asyncio
async def test_apply_grounding_and_maybe_repair_keeps_parallel_report_when_repair_rejected() -> None:
    async def repair_runner(**kwargs) -> dict:
        return {
            "accepted": False,
            "report_with_appendix": "较弱修复稿",
            "raw_content": "较弱原文",
            "coverage_ratio": 0.1,
            "uncovered_clusters": ["c1"],
            "coverage_total": 5,
            "covered_count": 1,
            "body_reference_count": 1,
        }

    result = await apply_grounding_and_maybe_repair(
        final_report_raw_content="并行原文",
        report_with_appendix="并行报告",
        findings="发现",
        used_deterministic_report=False,
        used_parallel_report=True,
        hard_evidence_gap=False,
        coverage_threshold=0.8,
        evidence_clusters=[],
        citation_map={},
        reference_lines=["[1] A - https://example.com"],
        coverage_matrix={},
        fact_lookup={},
        active_contract_for_repair={"title": "报告"},
        source_fact_counts={"a": 1},
        build_base_prompt=lambda active_findings: f"prompt:{active_findings}",
        configurable_model=object(),
        writer_model_config={},
        grounding_measurer=lambda *args, **kwargs: (0.2, ["c1"], 5, 1, 1, 3),
        grounding_applier=lambda report, **kwargs: (
            "并行报告+锚定",
            0.3,
            ["c1"],
            5,
            2,
            1,
        ),
        monolithic_repair_decider=lambda **kwargs: True,
        monolithic_repair_runner=repair_runner,
    )

    assert result["report_with_appendix"] == "并行报告+锚定"
    assert result["final_report_raw_content"] == "并行原文"
    assert result["used_parallel_report"] is True
    assert result["coverage_ratio"] == 0.3
    assert result["uncovered_clusters"] == ["c1"]
    assert result["covered_count"] == 2


@pytest.mark.asyncio
async def test_apply_length_repairs_applies_section_budget_repair() -> None:
    repair_calls: list[dict] = []

    async def section_repair_runner(**kwargs) -> dict:
        repair_calls.append(kwargs)
        return {
            "changed": True,
            "report_content": "补写后的报告[1]",
        }

    result = await apply_length_repairs(
        final_report_content="# 报告\n\n## 1. 执行摘要\n\n短正文[1]。",
        target_min_chars=2000,
        expand_rounds=0,
        used_deterministic_report=False,
        report_contract={"sections": [{"title": "1. 执行摘要"}]},
        section_evidence_packs_text="证据包",
        structured_findings_guardrails="guardrails",
        reference_list="refs",
        model_name="test-model",
        configurable_model=object(),
        writer_model_config={"tags": ["writer"]},
        reference_lines=["[1] A - https://example.com"],
        underfilled_section_finder=lambda report, contract, **kwargs: [
            {"title": "1. 执行摘要", "shortfall_chars": 800}
        ],
        section_repair_runner=section_repair_runner,
    )

    assert result == "补写后的报告[1]"
    assert repair_calls
    assert repair_calls[0]["current_body"] == "# 报告\n\n## 1. 执行摘要\n\n短正文[1]。"
    assert repair_calls[0]["underfilled_sections"] == [
        {"title": "1. 执行摘要", "shortfall_chars": 800}
    ]
    assert repair_calls[0]["section_evidence_packs_text"] == "证据包"


@pytest.mark.asyncio
async def test_apply_length_repairs_runs_incremental_expansion_after_budget_repair() -> None:
    expansion_calls: list[dict] = []

    async def expansion_runner(**kwargs) -> dict:
        expansion_calls.append(kwargs)
        return {
            "changed": True,
            "report_content": "扩写后的报告[1]",
            "stopped_reason": "",
        }

    result = await apply_length_repairs(
        final_report_content="# 报告\n\n短正文[1]。",
        target_min_chars=2000,
        expand_rounds=2,
        used_deterministic_report=False,
        report_contract=None,
        section_evidence_packs_text="证据包",
        structured_findings_guardrails="guardrails",
        reference_list="refs",
        model_name="test-model",
        configurable_model=object(),
        writer_model_config={"tags": ["writer"]},
        reference_lines=["[1] A - https://example.com"],
        expansion_runner=expansion_runner,
    )

    assert result == "扩写后的报告[1]"
    assert expansion_calls
    assert expansion_calls[0]["final_report_content"] == "# 报告\n\n短正文[1]。"
    assert expansion_calls[0]["target_min_chars"] == 2000
    assert expansion_calls[0]["expand_rounds"] == 2


@pytest.mark.asyncio
async def test_finalize_and_verify_report_returns_repaired_content_and_metrics() -> None:
    repair_calls: list[dict] = []

    async def verification_repair_runner(**kwargs) -> dict:
        repair_calls.append(kwargs)
        return {
            "report_content": "修复后报告[1]",
            "report_verification": {"passes": True, "rewrite_applied": True},
        }

    result = await finalize_and_verify_report(
        final_report_content="待定稿报告[bad]",
        reference_lines=["[1] A - https://example.com"],
        allowed_report_context="允许上下文",
        report_contract={"title": "报告"},
        current_report_verifier=lambda report, contract, **kwargs: {"passes": True},
        report_verifier_enabled=True,
        final_report_allow_global_length_rewrite=True,
        final_report_single_repair=True,
        used_deterministic_report=False,
        target_min_chars=1000,
        section_evidence_packs_text="证据包",
        structured_findings_guardrails="guardrails",
        reference_list="refs",
        model_name="test-model",
        configurable_model=object(),
        writer_model_config={"tags": ["writer"]},
        finalizer=lambda **kwargs: {
            "report_content": "定稿报告[1]",
            "final_reference_count": 1,
            "sources_section_line_count": 1,
            "removed_after_expansion": 2,
            "invalid_marker_count": 1,
            "invalid_numeric_ref_count": 3,
        },
        formatter=lambda report: f"formatted:{report}",
        verification_repair_runner=verification_repair_runner,
        url_extractor=lambda report: ["https://example.com/a"],
    )

    assert repair_calls
    assert repair_calls[0]["final_report_content"] == "formatted:定稿报告[1]"
    assert result["final_report_content"] == "修复后报告[1]"
    assert result["report_verification"] == {
        "passes": True,
        "rewrite_applied": True,
    }
    assert result["report_urls_after"] == ["https://example.com/a"]
    assert result["finalization_metrics"] == {
        "final_reference_count": 1,
        "sources_section_line_count": 1,
        "removed_after_expansion": 2,
        "invalid_marker_count": 1,
        "invalid_numeric_ref_count": 3,
    }


@pytest.mark.asyncio
async def test_finalize_and_verify_report_uses_default_empty_url_list() -> None:
    result = await finalize_and_verify_report(
        final_report_content="待定稿报告[1]",
        reference_lines=["[1] A - https://example.com"],
        allowed_report_context="允许上下文",
        report_contract={"title": "报告"},
        current_report_verifier=lambda report, contract, **kwargs: {"passes": True},
        report_verifier_enabled=False,
        final_report_allow_global_length_rewrite=False,
        final_report_single_repair=False,
        used_deterministic_report=True,
        target_min_chars=0,
        section_evidence_packs_text="",
        structured_findings_guardrails="",
        reference_list="",
        model_name="test-model",
        configurable_model=object(),
        writer_model_config={},
        finalizer=lambda **kwargs: {
            "report_content": "定稿报告[1]",
            "final_reference_count": 1,
            "sources_section_line_count": 1,
            "removed_after_expansion": 0,
            "invalid_marker_count": 0,
            "invalid_numeric_ref_count": 0,
        },
        formatter=lambda report: report,
        verification_repair_runner=lambda **kwargs: {
            "report_content": kwargs["final_report_content"],
            "report_verification": {"passes": True},
        },
    )

    assert result["final_report_content"] == "定稿报告[1]"
    assert result["report_urls_after"] == []


def test_handle_token_limit_retry_returns_failure_when_limit_unknown() -> None:
    result = handle_token_limit_retry(
        error=RuntimeError("token overflow without numeric limit"),
        model_name="test-model",
        current_retry=0,
        input_token_limit=None,
        context_token_limit=None,
        findings_token_limit=6000,
        prompt_budget=None,
        max_output_tokens=2000,
        prompt_fields={},
        findings="原始发现",
        build_base_prompt=lambda findings: f"prompt:{findings}",
        cleared_state={"notes": []},
        report_plan={"sections": []},
        limit_extractor=lambda text: (None, None, None),
    )

    assert result["should_continue"] is False
    assert result["current_retry"] == 1
    assert result["failure_update"]["final_report"].startswith(
        "Error generating final report: Token limit exceeded"
    )
    assert result["failure_update"]["report_plan"] == {"sections": []}
    assert result["failure_update"]["notes"] == []


def test_handle_token_limit_retry_compacts_and_truncates_findings_for_next_attempt() -> None:
    compact_calls: list[int | None] = []
    truncate_calls: list[tuple[str, int, str]] = []

    result = handle_token_limit_retry(
        error=RuntimeError("limit of 8000 tokens"),
        model_name="test-model",
        current_retry=1,
        input_token_limit=8000,
        context_token_limit=None,
        findings_token_limit=5000,
        prompt_budget=7000,
        max_output_tokens=2000,
        prompt_fields={"facts": {"text": "fact payload"}},
        findings="原始发现",
        build_base_prompt=lambda findings: "base prompt",
        cleared_state={},
        report_plan=None,
        prompt_field_compactor=lambda fields, budget, model, builder: compact_calls.append(
            budget
        )
        or 3000,
        prompt_budget_computer=lambda input_limit, context_limit, output_tokens: 6400,
        findings_truncator=lambda text, limit, model: truncate_calls.append(
            (text, limit, model)
        )
        or f"truncated:{limit}",
    )

    assert result["should_continue"] is True
    assert result["current_retry"] == 2
    assert result["input_token_limit"] == 8000
    assert result["context_token_limit"] is None
    assert result["prompt_budget"] == 6400
    assert result["findings_token_limit"] == 3400
    assert result["findings"] == "truncated:3400"
    assert compact_calls == [7000]
    assert truncate_calls == [("原始发现", 3400, "test-model")]


@pytest.mark.asyncio
async def test_generate_report_contract_with_plan_uses_precomputed_contract() -> None:
    writer_calls: list[str] = []
    precomputed = {
        "title": "预生成报告",
        "sections": [{"title": "1. 摘要"}],
    }

    result = await generate_report_contract_with_plan(
        research_brief="固态电池",
        section_evidence_packs={"摘要": ["证据"]},
        precomputed_report_contract=precomputed,
        parallel_sections_enabled=True,
        min_chars=3000,
        final_report_section_timeout_seconds=120,
        structured_findings_excerpt="findings",
        structured_findings_guardrails="guardrails",
        evidence_summary_excerpt="summary",
        section_overview_excerpt="overview",
        reference_list_text="refs",
        report_blueprint="blueprint",
        delivery_mode="standard_report",
        coverage_ratio=0.5,
        fact_source_count=2,
        reference_count=1,
        hard_evidence_gap=False,
        fallback_contract_builder=lambda brief, keys, min_chars: {
            "title": "fallback",
            "sections": [],
        },
        report_plan_builder=lambda contract, **kwargs: {
            "title": contract["title"],
            "mode": kwargs["delivery_mode"],
        },
        contract_prompt_template="prompt {research_brief}",
        date_provider=lambda: "2026-06-11",
        report_writer=lambda **kwargs: writer_calls.append(kwargs["prompt"]) or "{}",
        contract_parser=lambda raw, keys, min_chars: {},
        misalignment_checker=lambda brief, contract: False,
    )

    assert result["contract"] == precomputed
    assert result["report_plan"] == {
        "title": "预生成报告",
        "mode": "standard_report",
    }
    assert writer_calls == []


@pytest.mark.asyncio
async def test_generate_report_contract_with_plan_uses_model_contract_when_parsed() -> None:
    writer_calls: list[dict] = []

    async def report_writer(**kwargs) -> str:
        writer_calls.append(kwargs)
        return '{"title":"模型报告"}'

    result = await generate_report_contract_with_plan(
        research_brief="固态电池",
        section_evidence_packs={"摘要": ["证据"]},
        precomputed_report_contract={},
        parallel_sections_enabled=True,
        min_chars=3000,
        final_report_section_timeout_seconds=240,
        structured_findings_excerpt="findings",
        structured_findings_guardrails="guardrails",
        evidence_summary_excerpt="summary",
        section_overview_excerpt="overview",
        reference_list_text="refs",
        report_blueprint="blueprint",
        delivery_mode="standard_report",
        coverage_ratio=0.5,
        fact_source_count=2,
        reference_count=1,
        hard_evidence_gap=False,
        fallback_contract_builder=lambda brief, keys, min_chars: {
            "title": "fallback",
            "sections": [{"title": "fallback"}],
        },
        report_plan_builder=lambda contract, **kwargs: {"title": contract["title"]},
        contract_prompt_template="brief={research_brief} refs={reference_list} date={date}",
        date_provider=lambda: "2026-06-11",
        report_writer=report_writer,
        contract_parser=lambda raw, keys, min_chars: {
            "title": "模型报告",
            "sections": [{"title": "1. 摘要"}],
        },
        misalignment_checker=lambda brief, contract: False,
    )

    assert result["contract"]["title"] == "模型报告"
    assert result["report_plan"] == {"title": "模型报告"}
    assert writer_calls[0]["log_label"] == "最终报告契约生成"
    assert writer_calls[0]["timeout_seconds"] == 180
    assert "brief=固态电池" in writer_calls[0]["prompt"]


@pytest.mark.asyncio
async def test_generate_report_contract_with_plan_falls_back_when_writer_fails() -> None:
    async def failing_writer(**kwargs) -> str:
        raise RuntimeError("writer failed")

    result = await generate_report_contract_with_plan(
        research_brief="固态电池",
        section_evidence_packs={"摘要": ["证据"]},
        precomputed_report_contract={},
        parallel_sections_enabled=True,
        min_chars=3000,
        final_report_section_timeout_seconds=120,
        structured_findings_excerpt="findings",
        structured_findings_guardrails="guardrails",
        evidence_summary_excerpt="summary",
        section_overview_excerpt="overview",
        reference_list_text="refs",
        report_blueprint="blueprint",
        delivery_mode="standard_report",
        coverage_ratio=0.5,
        fact_source_count=2,
        reference_count=1,
        hard_evidence_gap=True,
        fallback_contract_builder=lambda brief, keys, min_chars: {
            "title": f"fallback:{brief}",
            "sections": [{"title": key} for key in keys],
        },
        report_plan_builder=lambda contract, **kwargs: {
            "title": contract["title"],
            "hard_gap": kwargs["hard_evidence_gap"],
        },
        contract_prompt_template="prompt {research_brief}",
        date_provider=lambda: "2026-06-11",
        report_writer=failing_writer,
        contract_parser=lambda raw, keys, min_chars: {},
        misalignment_checker=lambda brief, contract: False,
    )

    assert result["contract"] == {
        "title": "fallback:固态电池",
        "sections": [{"title": "摘要"}],
    }
    assert result["report_plan"] == {
        "title": "fallback:固态电池",
        "hard_gap": True,
    }


def test_build_report_verification_result_flags_short_standard_report_against_target() -> None:
    report = """
# 固态电池研究报告

## 1. 执行摘要

这是一段有引用的短正文[1]。

## 2. 风险与不确定性

这是一段有引用的短正文[1]。

## 参考资料
[1] Example A - https://example.com/a
""".strip()
    contract = {
        "title": "固态电池研究报告",
        "sections": [
            {"title": "1. 执行摘要"},
            {"title": "2. 风险与不确定性"},
        ],
    }

    result = build_report_verification_result(
        report,
        contract,
        "standard_report",
        minimum_body_chars=2000,
    )

    assert result["passes"] is False
    assert "report_body_below_min_chars" in result["reasons"]
    assert result["metrics"]["main_body_chars"] < 2000


def test_identify_underfilled_report_sections_returns_only_materially_short_sections() -> None:
    short_summary = "这是一段较短的执行摘要[1]。" * 15
    long_body = "这一节围绕机制、时间窗口、风险约束与比较逻辑展开系统论证[1][2]。" * 80
    report = f"""
# 固态电池研究报告

## 1. 执行摘要 <a id="section-2"></a>

{short_summary}

## 2. 风险与不确定性 <a id="section-3"></a>

{long_body}

## 参考资料
[1] Example A - https://example.com/a
[2] Example B - https://example.com/b
""".strip()
    contract = {
        "title": "固态电池研究报告",
        "sections": [
            {"title": "1. 执行摘要", "target_chars": 1800},
            {"title": "2. 风险与不确定性", "target_chars": 2200},
        ],
    }

    underfilled = identify_underfilled_report_sections(
        report,
        contract,
        minimum_fill_ratio=0.7,
        minimum_shortfall_chars=300,
    )

    assert len(underfilled) == 1
    assert underfilled[0]["title"] == "1. 执行摘要"
    assert underfilled[0]["anchor"] == "section-2"
    assert underfilled[0]["shortfall_chars"] >= 300


def test_resolve_section_attempt_plan_prefers_compact_contract_limits() -> None:
    plan = resolve_section_attempt_plan(
        section={
            "title": "2. 风险与不确定性",
            "write_mode": "parallel",
        },
        active_contract={
            "compact_answer": True,
            "section_min_chars": 360,
            "section_max_attempts": 2,
        },
        compact_answer=True,
        default_section_min_chars=900,
        default_max_attempts=3,
    )

    assert plan == {
        "section_title": "2. 风险与不确定性",
        "write_mode": "parallel",
        "section_min_chars": 360,
        "attempt_levels": ["normal", "compact"],
    }


def test_resolve_section_attempt_plan_respects_section_min_chars_floor() -> None:
    plan = resolve_section_attempt_plan(
        section={
            "title": "",
            "min_chars": 80,
        },
        active_contract={},
        compact_answer=False,
        default_section_min_chars=0,
        default_max_attempts=0,
    )

    assert plan["section_title"] == "unknown_section"
    assert plan["write_mode"] == "parallel"
    assert plan["section_min_chars"] == 120
    assert plan["attempt_levels"] == ["normal"]


def test_build_section_generation_prompt_builds_parallel_context() -> None:
    prompt = build_section_generation_prompt(
        section={
            "title": "2. 竞争格局",
            "purpose": "比较主要玩家",
            "target_chars": 1200,
            "write_mode": "parallel",
            "must_cover": ["Toyota", "QuantumScape"],
        },
        report_title="固态电池研究报告",
        contract_sections=[
            {"title": "1. 执行摘要", "write_mode": "summary"},
            {"title": "2. 竞争格局", "write_mode": "parallel"},
            {"title": "3. 结论", "write_mode": "conclusion"},
        ],
        completed_body="已完成正文不应进入 parallel prompt",
        compact=False,
        degrade_level="compact",
        local_evidence_pack="- Toyota 已披露量产节点[1]",
        reference_context="[1] Toyota - https://example.com/toyota",
        structured_findings_excerpt="结构化发现",
        structured_findings_guardrails="禁止无证据扩写",
        model_name="gpt-4o-mini",
        date="2026-06-04",
    )

    assert "2. 竞争格局" in prompt
    assert "1. 执行摘要" in prompt
    assert "3. 结论" in prompt
    assert "Toyota 已披露量产节点[1]" in prompt
    assert "已完成正文不应进入 parallel prompt" not in prompt
    assert "压缩" in prompt or "compact" in prompt.lower()


def test_build_section_generation_prompt_builds_serial_context() -> None:
    prompt = build_section_generation_prompt(
        section={
            "title": "1. 执行摘要",
            "purpose": "收束关键结论",
            "target_chars": 900,
            "write_mode": "summary",
        },
        report_title="固态电池研究报告",
        contract_sections=[
            {"title": "1. 执行摘要", "write_mode": "summary"},
            {"title": "2. 竞争格局", "write_mode": "parallel"},
        ],
        completed_body="## 2. 竞争格局\n\n主体章节已完成[1]。",
        compact=True,
        degrade_level="normal",
        local_evidence_pack="",
        reference_context="[1] Example - https://example.com",
        structured_findings_excerpt="结构化发现",
        structured_findings_guardrails="禁止无证据扩写",
        model_name="gpt-4o-mini",
        date="2026-06-04",
    )

    assert "1. 执行摘要" in prompt
    assert "主体章节已完成[1]" in prompt
    assert "暂无专属章节证据包" in prompt


def test_parse_section_supplements_filters_ids_urls_and_cleans_body() -> None:
    supplements = parse_section_supplements(
        """
<SUPPLEMENTS>
<SUPPLEMENT id="section-2">
### 补充分析
第一段正文[1]。
</SUPPLEMENT>
<SUPPLEMENT id="section-3">
包含 URL https://example.com/not-allowed
</SUPPLEMENT>
<SUPPLEMENT id="section-9">
不在允许列表。
</SUPPLEMENT>
</SUPPLEMENTS>
""",
        allowed_ids={"section-2", "section-3"},
    )

    assert supplements == {"section-2": "第一段正文[1]。"}


def test_apply_section_supplements_to_report_body_inserts_and_restores_sources() -> None:
    result = apply_section_supplements_to_report_body(
        current_body=(
            '# 固态电池研究报告 <a id="section-1"></a>\n\n'
            '## 1. 执行摘要 <a id="section-2"></a>\n\n'
            '当前摘要[1]。'
        ),
        supplement_text="""
<SUPPLEMENTS>
<SUPPLEMENT id="section-2">
补写正文继续解释证据边界[1]。
</SUPPLEMENT>
</SUPPLEMENTS>
""",
        allowed_ids={"section-2"},
        reference_lines=["[1] Example - https://example.com"],
    )

    assert result["supplements"] == {"section-2": "补写正文继续解释证据边界[1]。"}
    assert "补写正文继续解释证据边界[1]" in result["report_content"]
    assert "## 参考资料" in result["report_content"]
    assert "[1] Example - https://example.com" in result["report_content"]


def test_apply_section_supplements_to_report_body_keeps_body_without_valid_supplements() -> None:
    current_body = "## 1. 执行摘要 <a id=\"section-2\"></a>\n\n当前摘要[1]。"

    result = apply_section_supplements_to_report_body(
        current_body=current_body,
        supplement_text='<SUPPLEMENT id="section-9">无效章节。</SUPPLEMENT>',
        allowed_ids={"section-2"},
        reference_lines=["[1] Example - https://example.com"],
    )

    assert result == {"report_content": current_body, "supplements": {}}


def test_build_global_length_repair_prompt_preserves_rewrite_constraints() -> None:
    prompt = build_global_length_repair_prompt(
        final_report_content="# 固态电池研究报告\n\n正文偏短[1]。",
        target_min_chars=3200,
        section_evidence_packs_text="- 证据包[1]",
        structured_findings_guardrails="禁止新增精确数字",
        reference_list="[1] Example - https://example.com",
        model_name="gpt-4o-mini",
    )

    assert "不少于 3200 字符" in prompt
    assert "保留现有一级标题与二级章节结构" in prompt
    assert "禁止新增任何 URL" in prompt
    assert "证据包[1]" in prompt
    assert "禁止新增精确数字" in prompt
    assert "[1] Example" in prompt


def test_should_accept_length_repair_requires_longer_body() -> None:
    assert should_accept_length_repair(
        repaired_body="更长的正文内容[1]。" * 10,
        current_body="短正文[1]。",
    ) is True
    assert should_accept_length_repair(
        repaired_body="短正文[1]。",
        current_body="更长的正文内容[1]。" * 10,
    ) is False


def test_prepare_length_repair_output_formats_sources_and_accepts_longer_body() -> None:
    result = prepare_length_repair_output(
        repaired_report_text="# 固态电池研究报告\n\n" + ("更完整正文[1]。" * 12),
        reference_lines=["[1] Example - https://example.com"],
        current_body="短正文[1]。",
    )

    assert result["accepted"] is True
    assert "## 参考资料" in result["report_content"]
    assert "[1] Example - https://example.com" in result["report_content"]
    assert len(result["body"]) > len("短正文[1]。")


def test_prepare_length_repair_output_rejects_shorter_body() -> None:
    result = prepare_length_repair_output(
        repaired_report_text="# 固态电池研究报告\n\n短正文[1]。",
        reference_lines=["[1] Example - https://example.com"],
        current_body="更完整正文[1]。" * 12,
    )

    assert result["accepted"] is False
    assert "## 参考资料" in result["report_content"]


def test_prepare_single_repair_output_formats_and_reports_change() -> None:
    result = prepare_single_repair_output(
        final_report_content="# 固态电池研究报告\n\n正文[1]。",
        reference_lines=["[1] Example - https://example.com"],
    )

    assert result["changed"] is True
    assert "## 参考资料" in result["report_content"]
    assert "[1] Example - https://example.com" in result["report_content"]


def test_prepare_single_repair_output_reports_unchanged_when_already_normalized() -> None:
    final_report_content = (
        "# 固态电池研究报告\n\n"
        "## 1. 执行摘要\n\n"
        "正文。\n"
    )

    result = prepare_single_repair_output(
        final_report_content=final_report_content,
        reference_lines=[],
    )

    assert result["changed"] is False
    assert result["report_content"] == final_report_content


def test_finalize_report_for_verification_cleans_refs_and_returns_metrics() -> None:
    result = finalize_report_for_verification(
        final_report_content=(
            "# 固态电池研究报告\n\n"
            "## 1. 执行摘要\n\n"
            "正文保留有效引用[1]，并清除越界引用[99]。"
        ),
        reference_lines=["[1] Example - https://example.com"],
        allowed_report_context="正文保留有效引用 Example",
    )

    assert "[99]" not in result["report_content"]
    assert "## 参考资料" in result["report_content"]
    assert "[1] Example - https://example.com" in result["report_content"]
    assert result["invalid_numeric_ref_count"] == 1
    assert result["final_reference_count"] == 1
    assert result["sources_section_line_count"] == 1


def test_prepare_fallback_report_output_formats_valid_fallback() -> None:
    report = prepare_fallback_report_output(
        fallback_report="# 固态电池研究报告\n\n## 1. 执行摘要\n\n回退正文[1]。",
        reference_lines=["[1] Example - https://example.com"],
    )

    assert report is not None
    assert "## 参考资料" in report
    assert "[1] Example - https://example.com" in report


def test_prepare_fallback_report_output_rejects_failure_placeholder() -> None:
    report = prepare_fallback_report_output(
        fallback_report="Error generating final report: boom",
        reference_lines=["[1] Example - https://example.com"],
    )

    assert report is None


def test_build_fallback_report_update_formats_saves_and_returns_node_update() -> None:
    saved: list[tuple[str, dict, str]] = []
    contract = {"title": "固态电池研究报告", "sections": []}
    state = {"research_brief": "固态电池"}
    cleared_state = {"notes": [], "raw_notes": []}

    def report_verifier(report: str, verified_contract: dict) -> dict:
        return {
            "passes": True,
            "report_chars": len(report),
            "title": verified_contract["title"],
        }

    def plan_builder(planned_contract: dict) -> dict:
        return {"title": planned_contract["title"], "sections": []}

    def report_saver(
        report: str,
        report_state: dict,
        output_directory: str,
        _logger: object,
    ) -> None:
        saved.append((report, report_state, output_directory))

    result = build_fallback_report_update(
        fallback_report="# 固态电池研究报告\n\n## 1. 执行摘要\n\n回退正文[1]。",
        fallback_contract=contract,
        reference_lines=["[1] Example - https://example.com"],
        state=state,
        output_directory="research_outputs",
        report_verifier=report_verifier,
        report_plan=None,
        report_plan_builder=plan_builder,
        cleared_state=cleared_state,
        report_saver=report_saver,
    )

    assert result is not None
    assert "## 参考资料" in result["final_report"]
    assert result["report_contract"] is contract
    assert result["report_plan"] == {"title": "固态电池研究报告", "sections": []}
    assert result["report_verification"]["passes"] is True
    assert result["messages"][0].content == result["final_report"]
    assert result["notes"] == []
    assert result["raw_notes"] == []
    assert saved == [(result["final_report"], state, "research_outputs")]


def test_build_fallback_report_update_rejects_invalid_fallback() -> None:
    result = build_fallback_report_update(
        fallback_report="Error generating final report: boom",
        fallback_contract={"title": "Error", "sections": []},
        reference_lines=[],
        state={},
        output_directory="research_outputs",
        report_verifier=lambda report, contract: {},
        report_plan=None,
        report_plan_builder=lambda contract: {},
        cleared_state={},
        report_saver=lambda report, state, output_directory, logger: None,
    )

    assert result is None


def test_build_deterministic_fallback_result_reuses_contract_and_returns_update() -> None:
    saved: list[tuple[str, dict, str]] = []
    built_contracts: list[tuple[str, list[str], int]] = []
    report_builder_calls: list[tuple[dict, str]] = []
    existing_contract = {"title": "固态电池研究报告", "sections": []}
    state = {"research_brief": "固态电池"}

    def fallback_contract_builder(
        research_brief: str,
        section_titles: list[str],
        min_chars: int,
    ) -> dict:
        built_contracts.append((research_brief, section_titles, min_chars))
        return {"title": "不应使用", "sections": []}

    def deterministic_report_builder(contract: dict, *, note: str) -> str:
        report_builder_calls.append((contract, note))
        return "# 固态电池研究报告\n\n## 1. 执行摘要\n\n回退正文[1]。"

    result = build_deterministic_fallback_result(
        state=state,
        section_titles=["执行摘要"],
        min_chars=3000,
        existing_contract=existing_contract,
        fallback_contract_builder=fallback_contract_builder,
        deterministic_report_builder=deterministic_report_builder,
        fallback_note="写作失败，使用确定性回退。",
        reference_lines=["[1] Example - https://example.com"],
        output_directory="research_outputs",
        report_verifier=lambda report, contract: {
            "passes": True,
            "contract_title": contract["title"],
        },
        report_plan=None,
        report_plan_builder=lambda contract: {"title": contract["title"]},
        cleared_state={"notes": []},
        report_saver=lambda report, report_state, output_directory, logger: saved.append(
            (report, report_state, output_directory)
        ),
        failure_final_report_content="Error generating final report: boom",
        failure_message_content="Report generation failed",
        verification_mode="standard_report",
        verification_reasons=["final_report_error"],
    )

    assert built_contracts == []
    assert report_builder_calls == [(existing_contract, "写作失败，使用确定性回退。")]
    assert result["final_report"].startswith("# 固态电池研究报告")
    assert result["report_contract"] is existing_contract
    assert result["report_plan"] == {"title": "固态电池研究报告"}
    assert result["report_verification"]["passes"] is True
    assert result["messages"][0].content == result["final_report"]
    assert result["notes"] == []
    assert saved == [(result["final_report"], state, "research_outputs")]


def test_build_deterministic_fallback_result_builds_contract_and_returns_failure_when_report_invalid() -> None:
    built_contracts: list[tuple[str, list[str], int]] = []

    def fallback_contract_builder(
        research_brief: str,
        section_titles: list[str],
        min_chars: int,
    ) -> dict:
        built_contracts.append((research_brief, section_titles, min_chars))
        return {"title": research_brief, "sections": []}

    result = build_deterministic_fallback_result(
        state={"research_brief": "固态电池"},
        section_titles=["执行摘要", "风险"],
        min_chars=3000,
        existing_contract=None,
        fallback_contract_builder=fallback_contract_builder,
        deterministic_report_builder=lambda contract, *, note: (
            "Error generating final report: fallback failed"
        ),
        fallback_note="重试耗尽。",
        reference_lines=[],
        output_directory="research_outputs",
        report_verifier=lambda report, contract: {},
        report_plan=None,
        report_plan_builder=lambda contract: {"title": contract["title"]},
        cleared_state={"notes": []},
        report_saver=lambda report, state, output_directory, logger: None,
        failure_final_report_content="Error generating final report: Maximum retries exceeded",
        failure_message_content="Report generation failed after maximum retries",
        verification_mode="standard_report",
        verification_reasons=["final_report_max_retries_exceeded"],
    )

    assert built_contracts == [("固态电池", ["执行摘要", "风险"], 3000)]
    assert result["final_report"] == "Error generating final report: Maximum retries exceeded"
    assert result["report_contract"] == {"title": "固态电池", "sections": []}
    assert result["report_plan"] == {"title": "固态电池"}
    assert result["report_verification"]["passes"] is False
    assert result["report_verification"]["reasons"] == [
        "final_report_max_retries_exceeded"
    ]
    assert result["messages"][0].content == (
        "Report generation failed after maximum retries"
    )
    assert result["notes"] == []


def test_build_deterministic_report_uses_keyword_only_compact_builder() -> None:
    calls: list[tuple[str, bool]] = []

    def local_evidence_pack_builder(section: dict, *, compact: bool = False) -> str:
        calls.append((section["title"], compact))
        return "- 已登记事实[1]"

    report = build_deterministic_report_from_contract(
        {
            "title": "固态电池研究报告",
            "sections": [
                {
                    "title": "1. 执行摘要",
                    "purpose": "收束证据",
                    "write_mode": "summary",
                }
            ],
        },
        local_evidence_pack_builder=local_evidence_pack_builder,
        hard_evidence_gap=False,
        reference_lines=["[1] Example - https://example.com"],
        section_cluster_packets={},
        all_section_cluster_packets=[],
    )

    assert calls == [("1. 执行摘要", False)]
    assert "固态电池研究报告" in report
    assert "[1] Example - https://example.com" in report


def test_build_success_report_update_saves_and_returns_node_update() -> None:
    saved: list[tuple[str, dict, str]] = []
    summary_inputs: list[list[dict]] = []
    section_attempt_records = [{"section": "执行摘要", "status": "pass"}]
    state = {"research_brief": "固态电池"}
    cleared_state = {"notes": [], "raw_notes": []}

    def report_saver(
        report: str,
        report_state: dict,
        output_directory: str,
        _logger: object,
    ) -> None:
        saved.append((report, report_state, output_directory))

    def summary_builder(records: list[dict]) -> dict:
        summary_inputs.append(records)
        return {"section_count": len(records), "fallback_count": 0}

    result = build_success_report_update(
        final_report_content="# 固态电池研究报告\n\n正文。",
        report_verification={"passes": True},
        report_contract={"title": "固态电池研究报告"},
        report_plan={"sections": []},
        section_attempt_records=section_attempt_records,
        section_attempt_summary_builder=summary_builder,
        state=state,
        output_directory="research_outputs",
        cleared_state=cleared_state,
        report_saver=report_saver,
    )

    assert result["final_report"] == "# 固态电池研究报告\n\n正文。"
    assert result["report_verification"] == {"passes": True}
    assert result["section_attempt_summary"] == {
        "section_count": 1,
        "fallback_count": 0,
    }
    assert result["report_contract"] == {"title": "固态电池研究报告"}
    assert result["report_plan"] == {"sections": []}
    assert result["notes"] == []
    assert result["raw_notes"] == []
    assert result["messages"][0].content == "# 固态电池研究报告\n\n正文。"
    assert saved == [
        ("# 固态电池研究报告\n\n正文。", state, "research_outputs")
    ]
    assert summary_inputs == [section_attempt_records]


def test_build_failure_report_update_returns_verifiable_failure_state() -> None:
    contract = {"title": "固态电池研究报告", "sections": []}
    cleared_state = {"notes": [], "raw_notes": []}

    result = build_failure_report_update(
        final_report_content="最终报告生成超时，请稍后重试。",
        message_content="最终报告生成超时",
        cleared_state=cleared_state,
        report_contract=contract,
        report_plan=None,
        report_plan_builder=lambda planned_contract: {
            "title": planned_contract["title"],
            "sections": [],
        },
        verification_mode="standard_report",
        verification_reasons=["final_report_timeout"],
    )

    assert result["final_report"] == "最终报告生成超时，请稍后重试。"
    assert result["report_contract"] is contract
    assert result["report_plan"] == {"title": "固态电池研究报告", "sections": []}
    assert result["report_verification"]["passes"] is False
    assert result["report_verification"]["mode"] == "standard_report"
    assert result["report_verification"]["rewrite_applied"] is False
    assert result["report_verification"]["reasons"] == ["final_report_timeout"]
    assert result["messages"][0].content == "最终报告生成超时"
    assert result["notes"] == []
    assert result["raw_notes"] == []


def test_build_failure_report_update_allows_plan_only_failure_state() -> None:
    result = build_failure_report_update(
        final_report_content="Error generating final report: Token limit exceeded",
        message_content="Report generation failed due to token limits",
        cleared_state={"notes": []},
        report_plan={"sections": ["已有计划"]},
    )

    assert result["final_report"] == "Error generating final report: Token limit exceeded"
    assert result["report_plan"] == {"sections": ["已有计划"]}
    assert result["messages"][0].content == "Report generation failed due to token limits"
    assert result["notes"] == []
    assert "report_verification" not in result
    assert "report_contract" not in result


def test_build_section_budget_repair_prompt_returns_prompt_and_allowed_ids() -> None:
    prompt, allowed_ids = build_section_budget_repair_prompt(
        current_body="## 1. 执行摘要\n\n当前正文[1]。",
        underfilled_sections=[
            {
                "anchor": "section-2",
                "title": "1. 执行摘要",
                "body_chars": 120,
                "target_chars": 900,
                "shortfall_chars": 780,
            }
        ],
        rendered_sections=[
            {
                "anchor": "section-2",
                "title": "1. 执行摘要",
                "body": "当前正文[1]。",
            }
        ],
        section_evidence_packs_text="- 核心证据[1]",
        structured_findings_guardrails="禁止新增无证据数字",
        reference_list="[1] Example - https://example.com",
        model_name="gpt-4o-mini",
    )

    assert allowed_ids == {"section-2"}
    assert "最终报告章节预算修复" not in prompt
    assert "section-2 | 1. 执行摘要" in prompt
    assert '<SECTION id="section-2">' in prompt
    assert "核心证据[1]" in prompt
    assert "禁止新增无证据数字" in prompt
    assert "[1] Example" in prompt


def test_build_incremental_expansion_prompt_returns_prompt_and_allowed_ids() -> None:
    prompt, allowed_ids = build_incremental_expansion_prompt(
        current_body=(
            '# 固态电池研究报告 <a id="section-1"></a>\n\n'
            '## 1. 执行摘要 <a id="section-2"></a>\n\n'
            '当前摘要[1]。\n\n'
            '## 2. 风险 <a id="section-3"></a>\n\n'
            '当前风险[1]。'
        ),
        target_min_chars=2400,
        section_evidence_packs_text="- 风险证据[1]",
        structured_findings_guardrails="禁止新增 URL",
        reference_list="[1] Example - https://example.com",
        model_name="gpt-4o-mini",
    )

    assert allowed_ids == {"section-2", "section-3"}
    assert "不少于 2400 字符" in prompt
    assert "section-2" in prompt
    assert "当前摘要[1]" in prompt
    assert "风险证据[1]" in prompt
    assert "禁止新增 URL" in prompt


class FakeReportResponse:
    def __init__(self, content: str) -> None:
        self.content = content


class FakeReportModel:
    def __init__(self, content: str) -> None:
        self.content = content
        self.configs: list[dict] = []

    def with_config(self, config: dict):
        self.configs.append(config)
        return self

    async def ainvoke(self, messages):
        return FakeReportResponse(self.content)


@pytest.mark.asyncio
async def test_run_section_budget_repair_applies_valid_supplement(monkeypatch) -> None:
    async def fake_invoke(call_factory, **kwargs):
        return await call_factory()

    monkeypatch.setattr(
        "pipeline.final_report_repair.invoke_with_timeout_and_retries",
        fake_invoke,
    )
    model = FakeReportModel(
        """
<SUPPLEMENTS>
<SUPPLEMENT id="section-2">
补写正文继续解释证据边界[1]。
</SUPPLEMENT>
</SUPPLEMENTS>
"""
    )

    result = await run_section_budget_repair(
        current_body=(
            '# 固态电池研究报告 <a id="section-1"></a>\n\n'
            '## 1. 执行摘要 <a id="section-2"></a>\n\n'
            '当前摘要[1]。'
        ),
        underfilled_sections=[
            {
                "anchor": "section-2",
                "title": "1. 执行摘要",
                "body_chars": 20,
                "target_chars": 600,
                "shortfall_chars": 580,
            }
        ],
        rendered_sections=[
            {"anchor": "section-2", "title": "1. 执行摘要", "body": "当前摘要[1]。"}
        ],
        section_evidence_packs_text="- 证据[1]",
        structured_findings_guardrails="禁止新增 URL",
        reference_list="[1] Example - https://example.com",
        model_name="gpt-4o-mini",
        configurable_model=model,
        writer_model_config={"model": "fake"},
        reference_lines=["[1] Example - https://example.com"],
    )

    assert result["changed"] is True
    assert "补写正文继续解释证据边界[1]" in result["report_content"]
    assert result["supplements"] == {"section-2": "补写正文继续解释证据边界[1]。"}
    assert model.configs == [{"model": "fake"}]


@pytest.mark.asyncio
async def test_run_incremental_expansion_applies_first_valid_round(monkeypatch) -> None:
    async def fake_invoke(call_factory, **kwargs):
        return await call_factory()

    monkeypatch.setattr(
        "pipeline.final_report_repair.invoke_with_timeout_and_retries",
        fake_invoke,
    )
    model = FakeReportModel(
        """
<SUPPLEMENTS>
<SUPPLEMENT id="section-2">
扩写正文继续说明机制和边界[1]。
</SUPPLEMENT>
</SUPPLEMENTS>
"""
    )

    result = await run_incremental_expansion(
        final_report_content=(
            '## 1. 执行摘要 <a id="section-2"></a>\n\n'
            '当前摘要[1]。\n\n'
            '## 参考资料\n\n[1] Example - https://example.com'
        ),
        target_min_chars=2000,
        expand_rounds=1,
        section_evidence_packs_text="- 证据[1]",
        structured_findings_guardrails="禁止新增 URL",
        reference_list="[1] Example - https://example.com",
        model_name="gpt-4o-mini",
        configurable_model=model,
        writer_model_config={"model": "fake"},
        reference_lines=["[1] Example - https://example.com"],
    )

    assert result["changed"] is True
    assert result["rounds_completed"] == 1
    assert "扩写正文继续说明机制和边界[1]" in result["report_content"]


@pytest.mark.asyncio
async def test_run_global_length_repair_accepts_longer_rewrite(monkeypatch) -> None:
    async def fake_invoke(call_factory, **kwargs):
        return await call_factory()

    monkeypatch.setattr(
        "pipeline.final_report_repair.invoke_with_timeout_and_retries",
        fake_invoke,
    )
    model = FakeReportModel("# 固态电池研究报告\n\n" + ("更长正文[1]。" * 12))

    result = await run_global_length_repair(
        final_report_content="# 固态电池研究报告\n\n短正文[1]。",
        target_min_chars=1200,
        section_evidence_packs_text="- 证据[1]",
        structured_findings_guardrails="禁止新增 URL",
        reference_list="[1] Example - https://example.com",
        model_name="gpt-4o-mini",
        configurable_model=model,
        writer_model_config={"model": "fake"},
        reference_lines=["[1] Example - https://example.com"],
        current_body="短正文[1]。",
    )

    assert result["changed"] is True
    assert result["accepted"] is True
    assert "更长正文[1]" in result["report_content"]


@pytest.mark.asyncio
async def test_run_monolithic_report_repair_accepts_stronger_grounding(monkeypatch) -> None:
    async def fake_invoke(call_factory, **kwargs):
        return await call_factory()

    def fake_measure_report_grounding(report_text: str, **kwargs):
        assert "整稿修复正文[1][2]" in report_text
        return (0.9, [], 10, 9, 2, 2)

    def fake_apply_report_grounding(report_text: str, **kwargs):
        assert kwargs["enforce_reference_floor"] is False
        return (report_text + "\n\n## 参考资料\n\n[1] Example", 0.9, [], 10, 9, 2)

    monkeypatch.setattr(
        "pipeline.final_report_repair.invoke_with_timeout_and_retries",
        fake_invoke,
    )
    monkeypatch.setattr(
        "pipeline.final_report_repair.measure_report_grounding",
        fake_measure_report_grounding,
    )
    monkeypatch.setattr(
        "pipeline.final_report_repair.apply_report_grounding",
        fake_apply_report_grounding,
    )
    model = FakeReportModel("整稿修复正文[1][2]。")

    result = await run_monolithic_report_repair(
        final_report_prompt="请整稿修复",
        configurable_model=model,
        writer_model_config={"model": "fake"},
        evidence_clusters=[{"cluster_id": "c1"}],
        citation_map={},
        reference_lines=["[1] Example"],
        coverage_threshold=0.8,
        coverage_matrix={},
        fact_lookup={},
        current_body_reference_count=0,
        current_coverage_ratio=0.2,
    )

    assert result["accepted"] is True
    assert result["raw_content"] == "整稿修复正文[1][2]。"
    assert result["report_with_appendix"].endswith("[1] Example")
    assert result["coverage_ratio"] == 0.9
    assert result["body_reference_count"] == 2
    assert model.configs == [{"model": "fake"}]


@pytest.mark.asyncio
async def test_run_report_verification_repairs_applies_global_length_repair(monkeypatch) -> None:
    calls: list[tuple[str, bool]] = []

    def verifier(report_text: str, report_contract: dict, *, rewrite_applied: bool):
        calls.append((report_text, rewrite_applied))
        if rewrite_applied:
            return {"passes": True, "reasons": [], "rewrite_applied": True}
        return {
            "passes": False,
            "reasons": ["report_body_below_min_chars"],
            "rewrite_applied": False,
        }

    async def fake_run_global_length_repair(**kwargs):
        assert kwargs["current_body"] == "短正文[1]。"
        return {
            "changed": True,
            "accepted": True,
            "report_content": "更长正文[1]。\n\n## 参考资料\n\n[1] Example",
            "body": "更长正文[1]。",
        }

    monkeypatch.setattr(
        "pipeline.final_report_verification.run_global_length_repair",
        fake_run_global_length_repair,
    )

    result = await run_report_verification_repairs(
        final_report_content="短正文[1]。\n\n## 参考资料\n\n[1] Example",
        report_contract={"target_min_chars": 1000},
        current_report_verifier=verifier,
        report_verifier_enabled=True,
        final_report_allow_global_length_rewrite=True,
        final_report_single_repair=True,
        used_deterministic_report=False,
        target_min_chars=1000,
        section_evidence_packs_text="- 证据[1]",
        structured_findings_guardrails="禁止新增 URL",
        reference_list="[1] Example",
        model_name="gpt-4o-mini",
        configurable_model=FakeReportModel("unused"),
        writer_model_config={"model": "fake"},
        reference_lines=["[1] Example"],
    )

    assert result["report_content"].startswith("更长正文[1]")
    assert result["report_verification"]["passes"] is True
    assert calls == [
        ("短正文[1]。\n\n## 参考资料\n\n[1] Example", False),
        ("更长正文[1]。\n\n## 参考资料\n\n[1] Example", True),
    ]


@pytest.mark.asyncio
async def test_run_report_verification_repairs_applies_single_repair(monkeypatch) -> None:
    calls: list[tuple[str, bool]] = []

    def verifier(report_text: str, report_contract: dict, *, rewrite_applied: bool):
        calls.append((report_text, rewrite_applied))
        if rewrite_applied:
            return {"passes": True, "reasons": [], "rewrite_applied": True}
        return {
            "passes": False,
            "reasons": ["invalid_reference_markers"],
            "rewrite_applied": False,
        }

    def fake_prepare_single_repair_output(**kwargs):
        assert kwargs["final_report_content"] == "正文[bad]。"
        return {"changed": True, "report_content": "正文[1]。"}

    monkeypatch.setattr(
        "pipeline.final_report_verification.prepare_single_repair_output",
        fake_prepare_single_repair_output,
    )

    result = await run_report_verification_repairs(
        final_report_content="正文[bad]。",
        report_contract={},
        current_report_verifier=verifier,
        report_verifier_enabled=True,
        final_report_allow_global_length_rewrite=False,
        final_report_single_repair=True,
        used_deterministic_report=False,
        target_min_chars=0,
        section_evidence_packs_text="",
        structured_findings_guardrails="",
        reference_list="",
        model_name="gpt-4o-mini",
        configurable_model=FakeReportModel("unused"),
        writer_model_config={},
        reference_lines=["[1] Example"],
    )

    assert result["report_content"] == "正文[1]。"
    assert result["report_verification"]["passes"] is True
    assert calls == [("正文[bad]。", False), ("正文[1]。", True)]


@pytest.mark.asyncio
async def test_generate_parallel_report_from_contract_fills_failed_middle_section() -> None:
    contract = {
        "title": "固态电池研究报告",
        "sections": [
            {"title": "1. 执行摘要", "write_mode": "summary"},
            {"title": "2. 竞争格局", "write_mode": "parallel"},
            {"title": "3. 风险", "write_mode": "parallel"},
            {"title": "4. 结论", "write_mode": "conclusion"},
        ],
    }

    async def section_writer(
        section: dict[str, object],
        report_title: str,
        contract_sections: list[dict[str, object]],
    ) -> str:
        if section["title"] == "3. 风险":
            raise RuntimeError("model failed")
        return f"{report_title} - {section['title']} 正文[1]。"

    async def terminal_writer(
        section: dict[str, object],
        report_title: str,
        contract_sections: list[dict[str, object]],
        completed_body: str,
        rendered_middle_sections: list[dict[str, str]],
    ) -> str:
        assert "2. 竞争格局" in completed_body
        assert "3. 风险" in completed_body
        return f"{section['title']} terminal based on {len(rendered_middle_sections)} middle sections[1]。"

    def fallback_builder(section: dict[str, object], report_title: str) -> str:
        return f"{report_title} - {section['title']} fallback[1]。"

    report = await generate_parallel_report_from_contract(
        contract=contract,
        section_writer=section_writer,
        terminal_section_writer=terminal_writer,
        middle_section_fallback=fallback_builder,
        section_concurrency=2,
    )

    assert report is not None
    assert "# 固态电池研究报告" in report
    assert "2. 竞争格局 正文" in report
    assert "3. 风险 fallback" in report
    assert "1. 执行摘要 terminal based on 2 middle sections" in report
    assert report.index("1. 执行摘要") < report.index("2. 竞争格局")
    assert report.index("2. 竞争格局") < report.index("3. 风险")
    assert report.index("3. 风险") < report.index("4. 结论")
