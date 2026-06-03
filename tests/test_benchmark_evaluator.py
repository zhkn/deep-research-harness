"""Tests for benchmark evaluator."""

from benchmark_evaluator import (
    evaluate_benchmark,
    evaluate_files,
    parse_log_metrics,
    parse_report_metrics,
)


def test_parse_log_metrics_extracts_core_signals() -> None:
    log_text = """
2026-03-17 14:06:03,123 - INFO - 研究简报生成完毕 (前100字): 我需要一份截至2026年3月的全景式固态电池商业化前景报告。...
2026-03-17 14:06:21,653 - ERROR - [1] [GENERAL] 研究主题缺失，无法执行研究任务
2026-03-17 14:06:28,501 - WARNING - Supervisor未返回tool_calls (第1次尝试, 最多3次)
2026-03-17 14:07:07,552 - INFO - 最终报告来源注册表: cleaned=0 citation_candidates=0 fact_sources=2
2026-03-17 14:07:07,559 - INFO - 最终报告进入证据缺口报告模式: refs=0 fact_sources=2 section_packs=0 search_failure_hits=0
2026-03-17 14:07:07,560 - INFO - 最终报告证据覆盖率: ratio=0.00 covered=0 total=1 mode=evidence_gap body_reference_count=0 min_body_reference_count=0
2026-03-17 14:07:07,562 - INFO - # 应车型/客户研究报告（2025-2030）证据缺口报告
2026-03-17 14:07:07,562 - WARNING - 报告输出目录不可用，尝试回退: /export/Logs/research_outputs - [Errno 30] Read-only file system: '/export'
2026-03-17 14:07:08,000 - INFO - 报告已回退保存到本地: /tmp/report.txt
""".strip()

    metrics = parse_log_metrics(log_text)

    assert metrics.research_topic_missing_count == 1
    assert metrics.supervisor_no_toolcall_retries == 1
    assert metrics.citation_candidates == 0
    assert metrics.fact_sources == 2
    assert metrics.evidence_gap_mode is True
    assert "固态电池" in metrics.research_brief_excerpt
    assert metrics.delivery_mode_selected == ""


def test_parse_report_metrics_extracts_length_and_references() -> None:
    report_text = """
# 固态电池报告

## 目录

* 1. 执行摘要

## 1. 执行摘要

正文[1]。正文包含 2028 年量产、60 % 成本下降、15 GWh 产能。

## 参考资料
[1] Example - https://example.com
""".strip()

    metrics = parse_report_metrics(report_text)

    assert metrics.title == "固态电池报告"
    assert metrics.section_count == 1
    assert metrics.reference_count == 1
    assert metrics.body_reference_count == 1
    assert metrics.has_references_section is True
    assert metrics.references_section_present is True


def test_parse_report_metrics_accepts_deeper_reference_heading_levels() -> None:
    report_text = """
# 固态电池报告

## 1. 执行摘要

正文[2]。

### 参考资料
<a id="ref-2"></a>[2] Example - https://example.com/paper
""".strip()

    metrics = parse_report_metrics(report_text)

    assert metrics.has_references_section is True
    assert metrics.reference_count == 1
    assert metrics.body_reference_count == 1


def test_parse_report_metrics_normalizes_inline_anchor_and_heading_layout() -> None:
    report_text = """
# 全球固态电池报告<a id="section-1"></a> ## 目录
* [1. 核心摘要](#section-2)
## 1. 核心摘要 <a id="section-2"></a>
正文[3]。
### 参考资料
<a id="ref-3"></a>[3] Example - https://example.com/source
""".strip()

    metrics = parse_report_metrics(report_text)

    assert metrics.title == "全球固态电池报告"
    assert metrics.section_count == 1
    assert metrics.has_references_section is True
    assert metrics.reference_count == 1


def test_evaluate_benchmark_marks_hard_fail_for_topic_drift_and_sparse_refs() -> None:
    log_text = """
2026-03-17 12:31:13,368 - INFO - 研究简报生成完毕 (前100字): 我需要在 2026 年 3 月的知识截止前完成一份可交付的详细报告，回答以下具体疑问：全固态电池。...
2026-03-17 14:06:21,653 - ERROR - [1] [GENERAL] 研究主题缺失，无法执行研究任务
2026-03-17 14:06:28,501 - WARNING - Supervisor未返回tool_calls (第1次尝试, 最多3次)
2026-03-17 14:06:28,501 - INFO - 我注意到之前的尝试都失败了，因为我没有提供具体的研究主题。让我重新开始：
2026-03-17 12:31:40,054 - INFO - Supervisor 的回复: content='收到。' tool_calls=[{'name': 'ConductResearch', 'args': {'research_topic': '把“一级来源＋数据可追溯性”六条铁律固化为可执行标准', 'researcher_id': 'STD-01', 'role': 'general'}, 'id': 'functions.ConductResearch:0', 'type': 'tool_call'}]
2026-03-17 14:07:07,552 - INFO - 最终报告来源注册表: cleaned=1 citation_candidates=1 fact_sources=18
2026-03-17 14:07:07,560 - INFO - 最终报告证据覆盖率: ratio=0.12 covered=2 total=16 mode=parallel body_reference_count=1 min_body_reference_count=1
""".strip()
    report_text = """
# 全固态电池报告

## 1. 执行摘要

2028 年量产概率 65 %，2029 年上车概率 72 %，2030 年成本 60 $/kWh，2031 年降至 52 $/kWh，
全球前五企业排序已经明确，另有 15 GWh 扩产计划、90 % 良率、800 次循环窗口、12 分钟快充、
400 Wh/kg 能量密度、18 % IRR、45 % 毛利率与 3.2 年投资回收期。

## 参考资料
[1] github.com - https://github.com/example
""".strip()

    result = evaluate_benchmark(
        parse_log_metrics(log_text),
        parse_report_metrics(report_text),
        task_id="0317-2",
        task_class="A",
    )

    assert result.hard_fail is True
    assert "research_topic_drift" in result.hard_fail_reasons
    assert "unsupported_deterministic_claims" in result.hard_fail_reasons
    assert result.scores["report_reliability"] < 25


def test_parse_log_metrics_detects_duplicate_reports_and_drift_topics() -> None:
    log_text = """
2026-03-17 10:00:00,000 - INFO - 研究简报生成完毕 (前100字): 我需要一份固态电池商业化报告。...
2026-03-17 10:00:10,000 - INFO - Supervisor 的回复: tool_calls=[{'name': 'ConductResearch', 'args': {'topic': '量子计算创业生态'}}]
2026-03-17 10:00:20,000 - INFO - 您想要研究什么具体主题呢？
2026-03-17 10:00:30,000 - INFO - 最终报告章节锚定: section=执行摘要 local_refs=0 body_refs=0
2026-03-17 10:00:31,000 - INFO - 最终报告章节锚定: section=竞争格局 local_refs=0 body_refs=0
2026-03-17 10:00:40,000 - INFO - 报告已保存到: /tmp/report-1.txt
2026-03-17 10:00:45,000 - INFO - 报告已回退保存到本地: /tmp/report-2.txt
""".strip()

    metrics = parse_log_metrics(log_text)

    assert metrics.topic_drift_flag is True
    assert "量子计算创业生态" in metrics.drift_topics
    assert metrics.asks_user_again_flag is True
    assert metrics.section_anchor_zero_count == 2
    assert metrics.report_save_count == 2
    assert metrics.duplicate_report_flag is True


def test_parse_log_metrics_does_not_mark_equivalent_gold_macro_subtopic_as_drift() -> None:
    log_text = """
2026-05-31 23:16:51,982 - INFO - 研究简报生成完毕 (前100字): 研究对象：用两句话总结黄金价格通常受哪些宏观因素影响，并引用一个公开来源。目标问题：围绕用户请求形成一份可执行的研究简报...
2026-05-31 23:16:58,287 - INFO - Supervisor 的回复: content='...' tool_calls=[{'name': 'ConductResearch', 'args': {'research_topic': '黄金价格主要宏观驱动因素', 'sub_question': '用两句以内的话列出影响黄金价格的常见宏观因素，并给出一个公开可验证的来源'}}]
""".strip()

    metrics = parse_log_metrics(log_text)

    assert metrics.topic_drift_flag is False
    assert metrics.drift_topics == []


def test_parse_log_metrics_detects_section_grounding_fallbacks() -> None:
    log_text = """
2026-03-18 18:54:37,665 - WARNING - 最终报告章节锚定偏弱，改用确定性证据回退: section=1. 执行摘要 local_refs=5 body_refs=0
2026-03-18 18:54:39,111 - WARNING - 最终报告章节锚定偏弱，改用确定性证据回退: section=4. 风险与不确定性 local_refs=3 body_refs=0
""".strip()

    metrics = parse_log_metrics(log_text)

    assert metrics.weak_section_grounding_fallback_count == 2
    assert metrics.summary_section_fallback_count == 1


def test_parse_log_metrics_counts_blocked_conduct_and_think_only_loops() -> None:
    log_text = """
2026-03-17 21:06:56,370 - INFO - Supervisor 决定调用工具: ['think_tool']
2026-03-17 21:07:06,348 - INFO - Supervisor 决定调用工具: ['think_tool']
2026-03-17 21:07:29,870 - WARNING - 拦截 ConductResearch 调用[functions.ConductResearch:2]: 子任务主题与研究简报明显失配，已拒绝执行: 健康行业主动健康管...
2026-03-17 21:07:29,870 - WARNING - 拦截 ConductResearch 调用[functions.ConductResearch:3]: 子任务主题与研究简报明显失配，已拒绝执行: 健康经纬CRM平台...
""".strip()

    metrics = parse_log_metrics(log_text)

    assert metrics.supervisor_think_only_loops == 2
    assert metrics.conduct_research_blocked_count == 2


def test_parse_log_metrics_counts_pseudo_tool_calls_and_timeout_hotspots() -> None:
    log_text = """
2026-03-17 22:00:00,000 - INFO - Supervisor 的回复: content='ConductResearch(
2026-03-17 22:00:01,000 - WARNING - Supervisor未返回tool_calls (第1次尝试, 最多3次)
2026-03-17 22:00:10,000 - ERROR - 审查模型调用超时，进入回退模式
2026-03-17 22:00:20,000 - WARNING - 压缩超时（75秒），正在重试...
2026-03-17 22:00:30,000 - WARNING - Supervisor 检测到连续 2 轮全局低信号研究，提前结束研究并转入证据缺口/受限报告路径
""".strip()

    metrics = parse_log_metrics(log_text)

    assert metrics.supervisor_pseudo_toolcall_responses == 1
    assert metrics.review_timeout_count == 1
    assert metrics.compression_timeout_count == 1
    assert metrics.global_low_signal_termination_count == 1


def test_parse_log_metrics_extracts_delivery_decision_and_fast_synthesis_signals() -> None:
    log_text = """
2026-03-18 09:00:00,000 - INFO - 交付决策完成: mode=bounded_report fact_sources=1 coverage_ratio=0.10 search_failures=3
2026-03-18 09:00:00,100 - INFO - {"delivery_decision_reason":"fact_sources=1 citations=1 coverage_ratio=0.10 search_failures=3 heuristic_findings=True"}
2026-03-18 09:00:01,000 - INFO - 证据综合启用极速模式: 跳过 LLM reduce，使用启发式聚类与覆盖
""".strip()

    metrics = parse_log_metrics(log_text)

    assert metrics.delivery_mode_selected == "bounded_report"
    assert metrics.search_failure_hits == 3
    assert "coverage_ratio=0.10" in metrics.delivery_decision_reason
    assert metrics.fast_synthesis_triggered is True


def test_parse_log_metrics_extracts_search_candidate_statistics() -> None:
    log_text = """
2026-03-18 14:09:35,518 - INFO - 搜索结果候选统计: query=全固态电池 1GWh 量产 时间 2025 raw_hits=0 filtered_hits=0 fallback_used=False
2026-03-18 14:09:35,518 - INFO - 搜索结果候选统计: query=Toyota solid state battery raw_hits=3 filtered_hits=1 fallback_used=True
""".strip()

    metrics = parse_log_metrics(log_text)

    assert metrics.search_candidate_log_count == 2
    assert metrics.search_candidate_raw_hits_total == 3
    assert metrics.search_candidate_filtered_hits_total == 1
    assert metrics.search_candidate_zero_raw_count == 1
    assert metrics.search_candidate_fallback_count == 1


def test_parse_log_metrics_extracts_section_attempt_signals() -> None:
    log_text = """
2026-03-20 11:00:00,000 - WARNING - FINAL_REPORT_SECTION_ATTEMPT section=2. 商业化时间判断 attempt=1 level=normal status=quality_fail reasons=section_missing_required_citations
2026-03-20 11:00:02,000 - INFO - FINAL_REPORT_SECTION_ATTEMPT section=2. 商业化时间判断 attempt=2 level=compact status=pass body_chars=1200 refs=3
2026-03-20 11:00:04,000 - WARNING - FINAL_REPORT_SECTION_ATTEMPT section=4. 风险与不确定性 attempt=1 level=normal status=error error=timeout
2026-03-20 11:00:06,000 - WARNING - FINAL_REPORT_SECTION_ATTEMPT section=4. 风险与不确定性 attempt=2 level=simplified status=quality_fail reasons=section_body_too_short
2026-03-20 11:00:07,000 - WARNING - FINAL_REPORT_SECTION_ATTEMPT section=4. 风险与不确定性 attempt=3 level=fallback status=fallback
""".strip()

    metrics = parse_log_metrics(log_text)

    assert metrics.section_retry_count == 3
    assert metrics.section_simplified_degrade_count == 1
    assert metrics.section_quality_fail_count == 2
    assert metrics.section_fallback_count == 1
    assert metrics.section_convergence_ratio == 0.5


def test_parse_log_metrics_counts_researcher_loop_handoffs() -> None:
    log_text = """
2026-03-17 21:30:00,000 - INFO - TRACE_RESEARCHER {"phase":"handoff_review","reason":"max_iterations","researcher_id":"1","role":"quantitative","task_id":"task-r"}
2026-03-17 21:30:02,000 - INFO - TRACE_RESEARCHER {"phase":"handoff_review","reason":"low_signal_search_streak","researcher_id":"2","role":"market","task_id":"task-r"}
""".strip()

    metrics = parse_log_metrics(log_text)

    assert metrics.researcher_max_iteration_handoffs == 1
    assert metrics.researcher_low_signal_handoffs == 1


def test_parse_log_metrics_reconstructs_interleaved_parallel_researcher_traces() -> None:
    log_text = """
2026-03-17 20:00:00,000 - INFO - 研究简报生成完毕 (前100字): 我需要一份主动健康管理产品架构研究。...
2026-03-17 20:00:01,000 - INFO - TRACE_SUPERVISOR_DISPATCH {"event":"dispatch","researcher_id":"1","role":"general","task_id":"task-a","topic_excerpt":"用户分层与触达策略"}
2026-03-17 20:00:01,100 - INFO - TRACE_SUPERVISOR_DISPATCH {"event":"dispatch","researcher_id":"2","role":"market","task_id":"task-a","topic_excerpt":"竞品与SaaS能力"}
2026-03-17 20:00:02,000 - INFO - TRACE_RESEARCHER {"phase":"enter","researcher_id":"1","role":"general","task_id":"task-a"}
2026-03-17 20:00:02,050 - INFO - TRACE_RESEARCHER {"phase":"enter","researcher_id":"2","role":"market","task_id":"task-a"}
2026-03-17 20:00:03,000 - INFO - TRACE_TOOL_CALL {"event":"start","iteration":1,"researcher_id":"1","role":"general","task_id":"task-a","tool_call_id":"call-1","tool_index":0,"tool_name":"tavily_search"}
2026-03-17 20:00:03,020 - INFO - TRACE_TOOL_CALL {"event":"start","iteration":1,"researcher_id":"2","role":"market","task_id":"task-a","tool_call_id":"call-2","tool_index":0,"tool_name":"tavily_search"}
2026-03-17 20:00:04,000 - INFO - TRACE_TOOL_CALL {"domains":["samsungsdi.com"],"event":"finish","iteration":1,"researcher_id":"2","result_preview":"Samsung SDI investor presentation","role":"market","source_count":1,"status":"ok","task_id":"task-a","titles_preview":["Samsung SDI investor presentation"],"tool_call_id":"call-2","tool_index":0,"tool_name":"tavily_search","url_count":1}
2026-03-17 20:00:04,050 - INFO - TRACE_RESEARCHER {"phase":"search_observation_assessment","researcher_id":"2","role":"market","search_tool_calls":1,"low_signal_calls":0,"source_count":1,"task_id":"task-a","url_count":1,"next_action":"continue"}
2026-03-17 20:00:04,200 - INFO - TRACE_TOOL_CALL {"domains":[],"event":"finish","iteration":1,"researcher_id":"1","low_signal":true,"result_preview":"No valid search results found.","role":"general","source_count":0,"status":"timeout","task_id":"task-a","titles_preview":[],"tool_call_id":"call-1","tool_index":0,"tool_name":"tavily_search","url_count":0}
2026-03-17 20:00:05,000 - INFO - TRACE_RESEARCHER {"phase":"compress_end","researcher_id":"1","role":"general","status":"ok","task_id":"task-a"}
2026-03-17 20:00:05,050 - INFO - TRACE_RESEARCHER {"phase":"compress_end","researcher_id":"2","role":"market","status":"ok","task_id":"task-a"}
2026-03-17 20:00:05,100 - INFO - TRACE_SUPERVISOR_DISPATCH {"event":"complete","researcher_id":"1","role":"general","summary_length":320,"task_id":"task-a"}
2026-03-17 20:00:05,120 - INFO - TRACE_SUPERVISOR_DISPATCH {"event":"complete","researcher_id":"2","role":"market","summary_length":280,"task_id":"task-a"}
""".strip()

    metrics = parse_log_metrics(log_text)

    assert metrics.parallel_researcher_count == 2
    assert metrics.traceable_researcher_count == 2
    assert metrics.traced_tool_call_count == 2
    assert metrics.orphan_tool_event_count == 0
    assert metrics.terminal_chain_gap_count == 0
    assert metrics.search_result_trace_count == 2
    assert metrics.search_result_url_total == 1
    assert metrics.search_low_signal_result_count == 1
    assert metrics.search_analysis_trace_count == 1
    assert metrics.observed_trace_task_ids == ["task-a"]
    assert len(metrics.researcher_trace_summaries) == 2
    assert metrics.researcher_trace_summaries[0]["task_id"] == "task-a"
    assert metrics.researcher_trace_summaries[0]["tool_calls"][0]["tool_name"] == "tavily_search"
    assert metrics.researcher_trace_summaries[0]["tool_calls"][0]["status"] in {"ok", "timeout"}


def test_evaluate_benchmark_adds_search_trace_notes() -> None:
    log_text = """
2026-03-18 10:00:00,000 - INFO - TRACE_SUPERVISOR_DISPATCH {"event":"dispatch","researcher_id":"1","role":"general","task_id":"task-s","topic_excerpt":"固态电池量产"}
2026-03-18 10:00:01,000 - INFO - TRACE_RESEARCHER {"phase":"enter","researcher_id":"1","role":"general","task_id":"task-s"}
2026-03-18 10:00:02,000 - INFO - TRACE_TOOL_CALL {"domains":["toyota.com"],"event":"finish","iteration":1,"researcher_id":"1","result_preview":"Toyota workshop solid-state battery","role":"general","source_count":1,"status":"ok","task_id":"task-s","titles_preview":["Toyota workshop"],"tool_call_id":"call-s","tool_index":0,"tool_name":"tavily_search","url_count":1}
2026-03-18 10:00:02,100 - INFO - TRACE_RESEARCHER {"phase":"search_observation_assessment","researcher_id":"1","role":"general","search_tool_calls":1,"low_signal_calls":0,"source_count":1,"task_id":"task-s","url_count":1,"next_action":"review"}
2026-03-18 10:00:03,000 - INFO - TRACE_RESEARCHER {"phase":"compress_end","researcher_id":"1","role":"general","task_id":"task-s"}
2026-03-18 10:00:04,000 - INFO - 最终报告来源注册表: cleaned=1 citation_candidates=1 fact_sources=1
2026-03-18 10:00:05,000 - INFO - 最终报告证据覆盖率: ratio=0.20 covered=1 total=5 mode=bounded_report body_reference_count=1 min_body_reference_count=1
""".strip()
    report_text = """
# 固态电池报告

## 1. 执行摘要

正文[1]。

## 参考资料
[1] Toyota workshop - https://toyota.com/example
""".strip()

    result = evaluate_benchmark(
        parse_log_metrics(log_text),
        parse_report_metrics(report_text),
        task_id="search-trace-1",
        task_class="B",
    )

    assert any("搜索结果 trace" in note for note in result.notes)
    assert any("搜索结果分析 trace" in note for note in result.notes)


def test_parse_log_metrics_marks_orphan_and_terminal_trace_gaps() -> None:
    log_text = """
2026-03-17 20:10:00,000 - INFO - 研究简报生成完毕 (前100字): 我需要一份主动健康管理产品架构研究。...
2026-03-17 20:10:01,000 - INFO - TRACE_SUPERVISOR_DISPATCH {"event":"dispatch","researcher_id":"3","role":"general","task_id":"task-gap","topic_excerpt":"渠道策略"}
2026-03-17 20:10:02,000 - INFO - TRACE_RESEARCHER {"phase":"enter","researcher_id":"3","role":"general","task_id":"task-gap"}
2026-03-17 20:10:03,000 - INFO - TRACE_TOOL_CALL {"event":"start","iteration":1,"researcher_id":"3","role":"general","task_id":"task-gap","tool_call_id":"call-3","tool_index":0,"tool_name":"tavily_search"}
2026-03-17 20:10:03,500 - INFO - TRACE_TOOL_CALL {"event":"finish","iteration":1,"role":"general","status":"error","tool_index":0,"tool_name":"tavily_search"}
""".strip()

    metrics = parse_log_metrics(log_text)
    result = evaluate_benchmark(
        metrics,
        parse_report_metrics(
            """
# 测试报告

## 1. 执行摘要

正文[1]。

## 2. 现状

正文。

## 3. 风险

正文。

## 4. 建议

正文。

## 5. 结论

正文。

## 参考资料
[1] Example - https://example.com
""".strip()
        ),
        task_id="trace-gap-1",
        task_class="B",
    )

    assert metrics.parallel_researcher_count == 1
    assert metrics.traced_tool_call_count == 1
    assert metrics.orphan_tool_event_count == 1
    assert metrics.terminal_chain_gap_count == 1


def test_parse_log_metrics_handles_mixed_numeric_and_string_researcher_ids() -> None:
    log_text = """
2026-03-18 21:00:00,000 - INFO - TRACE_SUPERVISOR_DISPATCH {"event":"dispatch","researcher_id":"2","role":"market","task_id":"task-mixed","topic_excerpt":"玩家格局"}
2026-03-18 21:00:00,100 - INFO - TRACE_SUPERVISOR_DISPATCH {"event":"dispatch","researcher_id":"OX-tech","role":"quantitative","task_id":"task-mixed","topic_excerpt":"氧化物路线"}
2026-03-18 21:00:01,000 - INFO - TRACE_RESEARCHER {"phase":"enter","researcher_id":"2","role":"market","task_id":"task-mixed"}
2026-03-18 21:00:01,100 - INFO - TRACE_RESEARCHER {"phase":"enter","researcher_id":"OX-tech","role":"quantitative","task_id":"task-mixed"}
2026-03-18 21:00:02,000 - INFO - TRACE_RESEARCHER {"phase":"compress_end","researcher_id":"2","role":"market","task_id":"task-mixed"}
2026-03-18 21:00:02,100 - INFO - TRACE_RESEARCHER {"phase":"compress_end","researcher_id":"OX-tech","role":"quantitative","task_id":"task-mixed"}
""".strip()

    metrics = parse_log_metrics(log_text)

    assert metrics.traceable_researcher_count == 2
    assert metrics.parallel_researcher_count == 2


def test_parse_log_metrics_filters_trace_chains_by_task_id() -> None:
    log_text = """
2026-03-17 20:20:00,000 - INFO - TRACE_SUPERVISOR_DISPATCH {"event":"dispatch","researcher_id":"1","role":"general","task_id":"task-a","topic_excerpt":"用户分层"}
2026-03-17 20:20:00,100 - INFO - TRACE_RESEARCHER {"phase":"enter","researcher_id":"1","role":"general","task_id":"task-a"}
2026-03-17 20:20:00,200 - INFO - TRACE_TOOL_CALL {"event":"start","iteration":1,"researcher_id":"1","role":"general","task_id":"task-a","tool_call_id":"call-a","tool_index":0,"tool_name":"tavily_search"}
2026-03-17 20:20:00,300 - INFO - TRACE_RESEARCHER {"phase":"compress_end","researcher_id":"1","role":"general","task_id":"task-a"}
2026-03-17 20:20:01,000 - INFO - TRACE_SUPERVISOR_DISPATCH {"event":"dispatch","researcher_id":"1","role":"market","task_id":"task-b","topic_excerpt":"竞品对标"}
2026-03-17 20:20:01,100 - INFO - TRACE_RESEARCHER {"phase":"enter","researcher_id":"1","role":"market","task_id":"task-b"}
2026-03-17 20:20:01,200 - INFO - TRACE_TOOL_CALL {"event":"start","iteration":1,"researcher_id":"1","role":"market","task_id":"task-b","tool_call_id":"call-b","tool_index":0,"tool_name":"tavily_search"}
2026-03-17 20:20:01,300 - INFO - TRACE_RESEARCHER {"phase":"compress_end","researcher_id":"1","role":"market","task_id":"task-b"}
""".strip()

    metrics = parse_log_metrics(log_text, trace_task_id="task-b")

    assert metrics.parallel_researcher_count == 1
    assert metrics.traceable_researcher_count == 1
    assert metrics.traced_tool_call_count == 1
    assert metrics.observed_trace_task_ids == ["task-b"]
    assert metrics.researcher_trace_summaries[0]["task_id"] == "task-b"
    assert metrics.researcher_trace_summaries[0]["role"] == "market"


def test_parse_report_metrics_flags_internal_markers_and_short_main_body() -> None:
    report_text = """
# 测试报告

## 1. 执行摘要

围绕当前公开证据，补充分析如下。

## 参考资料
[1] Example - https://example.com
""".strip()

    metrics = parse_report_metrics(report_text)

    assert metrics.contains_internal_marker is True
    assert metrics.main_body_chars < 12000
    assert metrics.reference_count == 1


def test_parse_report_metrics_detects_bounded_report_and_boundary_status() -> None:
    report_text = """
# 主动健康管理研究证据缺口报告

## 1. 执行摘要

当前公开来源不足，以下内容仅保留边界、检索范围和待验证事项[1]。

## 参考资料
[1] Example - https://example.com
""".strip()

    metrics = parse_report_metrics(report_text)

    assert metrics.delivery_mode_detected == "bounded_report"
    assert metrics.bounded_report_boundary_ok is True


def test_evaluate_benchmark_does_not_mark_zero_coverage_without_gap_for_evidence_gap_run() -> None:
    log_text = """
2026-03-17 14:06:03,123 - INFO - 研究简报生成完毕 (前100字): 我需要一份固态电池证据缺口报告。...
2026-03-17 14:07:07,552 - INFO - 最终报告来源注册表: cleaned=0 citation_candidates=0 fact_sources=1
2026-03-17 14:07:07,559 - INFO - 最终报告进入证据缺口报告模式: refs=0 fact_sources=1 section_packs=0 search_failure_hits=4
2026-03-17 14:07:07,560 - INFO - 最终报告证据覆盖率: ratio=0.00 covered=0 total=12 mode=evidence_gap body_reference_count=0 min_body_reference_count=0
""".strip()
    report_text = """
# 固态电池证据缺口报告

## 1. 执行摘要

本次仅整理已验证的检索边界与后续补证路径。

## 2. 检索范围

已覆盖公司公告、SEC、期刊 DOI 与政府公告。

## 3. 缺口说明

当前公开来源不足以支撑确定性量化结论。

## 4. 后续建议

优先转向付费数据库与企业 IR。

## 5. 结论

这是一份受限交付稿。

## 参考资料
[1] 检索范围记录 - https://example.com/search-scope
""".strip()

    result = evaluate_benchmark(
        parse_log_metrics(log_text),
        parse_report_metrics(report_text),
        task_id="gap-1",
        task_class="C",
    )

    assert "zero_coverage_without_gap_mode" not in result.hard_fail_reasons
    assert "本次运行进入了证据缺口降级模式。" in result.notes


def test_evaluate_files_reads_temp_files_and_respects_topic_override(tmp_path) -> None:
    log_path = tmp_path / "sample.log"
    report_path = tmp_path / "sample.txt"
    log_path.write_text(
        """
2026-03-17 10:00:00,000 - INFO - 研究简报生成完毕 (前100字): 我需要一份固态电池报告。...
2026-03-17 10:01:00,000 - INFO - 最终报告来源注册表: cleaned=3 citation_candidates=3 fact_sources=3
2026-03-17 10:01:10,000 - INFO - 最终报告证据覆盖率: ratio=0.40 covered=4 total=10 mode=parallel body_reference_count=3 min_body_reference_count=3
""".strip(),
        encoding="utf-8",
    )
    report_path.write_text(
        """
# 原始标题

## 1. 执行摘要

正文[1][2][3]。

## 2. 现状

正文。

## 3. 竞争格局

正文。

## 4. 风险

正文。

## 5. 结论

正文。

## 参考资料
[1] A - https://example.com/1
[2] B - https://example.com/2
[3] C - https://example.com/3
""".strip(),
        encoding="utf-8",
    )

    result = evaluate_files(
        log_path=str(log_path),
        report_path=str(report_path),
        task_id="tmp-1",
        task_class="B",
        topic="override-topic",
    )

    assert result.task_id == "tmp-1"
    assert result.task_class == "B"
    assert result.topic == "override-topic"
    assert result.scores["total"] > 0
