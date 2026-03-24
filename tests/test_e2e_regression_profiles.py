"""Regression-style end-to-end profile tests for report delivery stability."""

from benchmark_evaluator import evaluate_benchmark, parse_log_metrics, parse_report_metrics


def test_low_evidence_profile_prefers_bounded_mode_and_lower_convergence() -> None:
    log_text = """
2026-03-20 10:00:00,000 - INFO - 研究简报生成完毕 (前100字): 我需要一份行业报告。...
2026-03-20 10:00:10,000 - INFO - 最终报告来源注册表: cleaned=1 citation_candidates=1 fact_sources=1
2026-03-20 10:00:12,000 - INFO - 交付决策完成: mode=bounded_report fact_sources=1 coverage_ratio=0.15 search_failures=3
2026-03-20 10:00:13,000 - WARNING - FINAL_REPORT_SECTION_ATTEMPT section=2. 现状 attempt=1 level=normal status=quality_fail reasons=section_missing_required_citations
2026-03-20 10:00:14,000 - WARNING - FINAL_REPORT_SECTION_ATTEMPT section=2. 现状 attempt=2 level=simplified status=quality_fail reasons=section_body_too_short
2026-03-20 10:00:15,000 - WARNING - FINAL_REPORT_SECTION_ATTEMPT section=2. 现状 attempt=3 level=fallback status=fallback
2026-03-20 10:00:16,000 - INFO - 最终报告证据覆盖率: ratio=0.00 covered=0 total=4 mode=bounded_report body_reference_count=1 min_body_reference_count=1
""".strip()
    report_text = """
# 行业证据缺口报告

## 1. 执行摘要

公开来源不足，当前仅能输出检索边界与待验证事项[1]。

## 2. 现状

暂无可核验公开来源，建议补充一手披露后再下结论。

## 3. 建议

优先补充官方公告、监管披露与原始数据库。

## 4. 结论

本稿为受限交付版本。

## 参考资料
[1] Example - https://example.com
""".strip()

    result = evaluate_benchmark(parse_log_metrics(log_text), parse_report_metrics(report_text))

    assert result.key_metrics["delivery_mode"] == "bounded_report"
    assert result.key_metrics["section_fallback_count"] == 1
    assert result.key_metrics["section_convergence_ratio"] < 1.0


def test_medium_evidence_profile_converges_with_retries_without_fallback() -> None:
    log_text = """
2026-03-20 11:00:00,000 - INFO - 最终报告来源注册表: cleaned=6 citation_candidates=6 fact_sources=5
2026-03-20 11:00:01,000 - INFO - 交付决策完成: mode=standard_report fact_sources=5 coverage_ratio=0.42 search_failures=0
2026-03-20 11:00:02,000 - WARNING - FINAL_REPORT_SECTION_ATTEMPT section=3. 对比分析 attempt=1 level=normal status=quality_fail reasons=section_missing_required_citations
2026-03-20 11:00:03,000 - INFO - FINAL_REPORT_SECTION_ATTEMPT section=3. 对比分析 attempt=2 level=compact status=pass body_chars=1550 refs=4
2026-03-20 11:00:05,000 - INFO - 最终报告证据覆盖率: ratio=0.40 covered=4 total=10 mode=parallel body_reference_count=5 min_body_reference_count=5
""".strip()
    report_text = """
# 行业研究报告

## 1. 执行摘要

这一节给出关键判断与边界[1][2]。

## 2. 现状与关键事实

主体内容[1][3][4]。

## 3. 对比分析

主体内容[2][4][5][6]。

## 4. 风险与不确定性

主体内容[1][5][6]。

## 5. 结论与建议

主体内容[2][3][5]。

## 参考资料
[1] A - https://example.com/1
[2] B - https://example.com/2
[3] C - https://example.com/3
[4] D - https://example.com/4
[5] E - https://example.com/5
[6] F - https://example.com/6
""".strip()

    result = evaluate_benchmark(parse_log_metrics(log_text), parse_report_metrics(report_text))

    assert result.key_metrics["delivery_mode"] == "standard_report"
    assert result.key_metrics["section_retry_count"] >= 1
    assert result.key_metrics["section_fallback_count"] == 0
    assert result.key_metrics["section_convergence_ratio"] == 1.0


def test_high_evidence_profile_stays_stable_with_minimal_section_retries() -> None:
    log_text = """
2026-03-20 12:00:00,000 - INFO - 最终报告来源注册表: cleaned=12 citation_candidates=12 fact_sources=10
2026-03-20 12:00:01,000 - INFO - 交付决策完成: mode=standard_report fact_sources=10 coverage_ratio=0.72 search_failures=0
2026-03-20 12:00:05,000 - INFO - FINAL_REPORT_SECTION_ATTEMPT section=2. 现状与关键事实 attempt=1 level=normal status=pass body_chars=1900 refs=5
2026-03-20 12:00:06,000 - INFO - FINAL_REPORT_SECTION_ATTEMPT section=3. 对比分析 attempt=1 level=normal status=pass body_chars=2100 refs=6
2026-03-20 12:00:08,000 - INFO - 最终报告证据覆盖率: ratio=0.75 covered=9 total=12 mode=parallel body_reference_count=9 min_body_reference_count=6
""".strip()
    report_text = """
# 高证据稳定报告

## 1. 执行摘要

正文[1][2][3][4]。

## 2. 现状与关键事实

正文[1][2][5][6][7]。

## 3. 对比分析

正文[2][4][8][9][10]。

## 4. 风险与不确定性

正文[3][6][8][11]。

## 5. 结论与建议

正文[1][4][9][12]。

## 参考资料
[1] A - https://example.com/1
[2] B - https://example.com/2
[3] C - https://example.com/3
[4] D - https://example.com/4
[5] E - https://example.com/5
[6] F - https://example.com/6
[7] G - https://example.com/7
[8] H - https://example.com/8
[9] I - https://example.com/9
[10] J - https://example.com/10
[11] K - https://example.com/11
[12] L - https://example.com/12
""".strip()

    result = evaluate_benchmark(parse_log_metrics(log_text), parse_report_metrics(report_text))

    assert result.key_metrics["section_retry_count"] == 0
    assert result.key_metrics["section_fallback_count"] == 0
    assert result.key_metrics["section_convergence_ratio"] == 1.0
    assert result.scores["stability_latency"] >= 10
