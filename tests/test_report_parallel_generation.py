"""Tests for report contract parsing and section assembly helpers."""

from report_generation_utils import (
    build_cluster_packets_from_clusters,
    build_evidence_gap_report,
    build_fallback_report_title,
    build_fallback_report_contract,
    build_grounded_fallback_section_body,
    clean_generated_section_body,
    count_valid_reference_numbers,
    dedupe_report_paragraphs,
    extract_evidence_lines_from_pack,
    extract_evidence_gap_lines,
    extract_provisional_findings_lines,
    extract_reference_numbers_from_text,
    force_attach_citations_to_section_body,
    infer_public_source_url,
    format_user_facing_report,
    is_probably_low_value_reference,
    match_report_section_keys,
    merge_section_cluster_packets_with_topics,
    parse_report_contract_payload,
    report_contract_looks_misaligned,
    report_text_looks_like_failure,
    render_report_markdown,
    score_section_packet_relevance,
    strip_unsupported_numeric_references,
    should_enter_evidence_gap_mode,
    should_allow_monolithic_report_repair,
    should_retry_with_monolithic_report,
    build_section_degradation_prompt_block,
    evaluate_section_quality,
    verify_report_mode_compliance,
)
from pipeline.final_report_section_enrichment import ground_section_body_with_evidence


def test_match_report_section_keys_prefers_semantic_overlap() -> None:
    available_keys = [
        "技术成熟度与验证进展",
        "商业化时间判断",
        "领先企业与产业链对比",
        "风险与不确定性",
    ]

    matched = match_report_section_keys(
        requested_keys=["商业化进度"],
        available_keys=available_keys,
        section_title="什么时候能够商业化",
        section_purpose="判断落地时间窗口和量产边界",
    )

    assert matched
    assert matched[0] == "商业化时间判断"


def test_match_report_section_keys_ignores_section_number_prefix() -> None:
    available_keys = [
        "技术成熟度与验证进展",
        "商业化时间判断",
        "风险与不确定性",
    ]

    matched = match_report_section_keys(
        requested_keys=["技术成熟度"],
        available_keys=available_keys,
        section_title="2. 技术成熟度与验证进展",
        section_purpose="判断验证进度和关键技术门槛",
    )

    assert matched
    assert matched[0] == "技术成熟度与验证进展"


def test_parse_report_contract_payload_sanitizes_modes_and_keys() -> None:
    raw_payload = """
    {
      "title": "固态电池产业深度研究",
      "sections": [
        {
          "title": "1. 执行摘要",
          "purpose": "提炼核心结论",
          "target_chars": 1000,
          "write_mode": "parallel",
          "evidence_keys": ["商业化进度"]
        },
        {
          "title": "2. 商业化时间判断",
          "purpose": "判断何时能成",
          "target_chars": 1800,
          "write_mode": "parallel",
          "evidence_keys": ["商业化时间判断"],
          "must_cover": ["量产时间窗口", "验证瓶颈"]
        },
        {
          "title": "3. 领先企业与竞争格局",
          "purpose": "比较谁最厉害",
          "target_chars": 1800,
          "write_mode": "parallel",
          "evidence_keys": ["领先企业"]
        },
        {
          "title": "4. 主要风险与坑",
          "purpose": "梳理关键风险",
          "target_chars": 1800,
          "write_mode": "parallel",
          "evidence_keys": ["风险与不确定性"]
        },
        {
          "title": "5. 结论与建议",
          "purpose": "收束判断",
          "target_chars": 1200,
          "write_mode": "parallel",
          "evidence_keys": ["商业化进度"]
        }
      ]
    }
    """
    available_keys = [
        "商业化时间判断",
        "领先企业与产业链对比",
        "风险与不确定性",
    ]

    contract = parse_report_contract_payload(
        raw_payload,
        available_keys=available_keys,
        target_min_chars=18000,
    )

    assert contract is not None
    assert contract["title"] == "固态电池产业深度研究"
    assert contract["sections"][0]["write_mode"] == "summary"
    assert contract["sections"][-1]["write_mode"] == "conclusion"
    assert contract["sections"][1]["evidence_keys"][0] == "商业化时间判断"
    assert contract["sections"][2]["evidence_keys"][0] == "领先企业与产业链对比"
    assert contract["sections"][0]["target_chars"] >= 1200


def test_build_fallback_report_contract_contains_summary_and_conclusion() -> None:
    contract = build_fallback_report_contract(
        research_brief="调研固态电池什么时候能成、谁最强、有哪些坑",
        available_keys=["商业化时间判断", "领先企业与产业链对比", "风险与不确定性"],
        target_min_chars=16000,
    )

    titles = [section["title"] for section in contract["sections"]]

    assert contract["title"]
    assert titles[0] == "1. 执行摘要"
    assert titles[-1].endswith("结论与建议")
    assert len(contract["sections"]) >= 5
    assert titles[1] == "2. 现状与关键事实"
    assert titles[2] == "3. 商业化时间判断"


def test_build_fallback_report_contract_uses_concise_answer_sections() -> None:
    contract = build_fallback_report_contract(
        research_brief=(
            "研究对象：用两句话总结黄金价格通常受哪些宏观因素影响，并引用一个公开来源。\n"
            "用户原始请求：用两句话总结黄金价格通常受哪些宏观因素影响，并引用一个公开来源。"
        ),
        available_keys=["现状与关键事实", "驱动因素与机制", "风险与不确定性"],
        target_min_chars=16000,
    )

    titles = [section["title"] for section in contract["sections"]]
    joined_titles = " ".join(titles)

    assert contract["title"].startswith("用两句话总结黄金价格")
    assert contract["compact_answer"] is True
    assert contract["target_min_chars"] <= 1800
    assert len(contract["sections"]) <= 4
    assert sum(section["target_chars"] for section in contract["sections"]) <= 1800
    assert "商业化" not in joined_titles
    assert "竞争格局" not in joined_titles
    assert any("简要答案" in title or "直接答案" in title for title in titles)
    assert any("来源" in title for title in titles)


def test_compact_answer_contract_disables_monolithic_repair() -> None:
    contract = build_fallback_report_contract(
        research_brief="用户原始请求：用两句话总结黄金价格通常受哪些宏观因素影响，并引用一个公开来源。",
        available_keys=["现状与关键事实"],
        target_min_chars=16000,
    )

    assert should_allow_monolithic_report_repair(contract) is False


def test_report_contract_misalignment_detects_short_answer_commercial_template() -> None:
    contract = {
        "title": "象研究报告",
        "sections": [
            {"title": "1. 执行摘要"},
            {"title": "2. 现状与关键事实"},
            {"title": "3. 商业化时间判断"},
            {"title": "4. 领先参与者与竞争格局"},
            {"title": "5. 风险与不确定性"},
            {"title": "6. 结论与建议"},
        ],
    }

    assert report_contract_looks_misaligned(
        "用户原始请求：用两句话总结黄金价格通常受哪些宏观因素影响，并引用一个公开来源。",
        contract,
    )


def test_build_fallback_report_title_sanitizes_raw_user_request() -> None:
    title = build_fallback_report_title(
        "我需要在 2026–2035 年这一时间窗口内，对全球固态电池（all-solid-state battery, ASSB）做系统分析。"
    )

    assert title == "全球固态电池研究报告（2026-2035）"


def test_build_fallback_report_title_prefers_original_request_field() -> None:
    title = build_fallback_report_title(
        "研究对象：用两句话总结黄金价格通常受哪些宏观因素影响，并引用一个公开来源。\n"
        "用户原始请求：用两句话总结黄金价格通常受哪些宏观因素影响，并引用一个公开来源。"
    )

    assert title.startswith("用两句话总结黄金价格")
    assert "对象研究报告" not in title
    assert "象研究报告" not in title


def test_verify_report_mode_compliance_respects_explicit_short_minimum() -> None:
    report_text = (
        "# 简要答案\n\n"
        "黄金价格通常受实际利率、美元走势、通胀预期和避险需求影响。[1]\n\n"
        "## 参考资料\n[1] Source - https://example.com\n"
    )

    result = verify_report_mode_compliance(
        report_text,
        "standard_report",
        minimum_body_chars=40,
    )

    assert "standard_report_body_too_short" not in result["reasons"]
    assert "report_body_below_min_chars" not in result["reasons"]


def test_build_fallback_report_title_strips_json_artifacts() -> None:
    title = build_fallback_report_title("{")

    assert title == "Deep Research Report"


def test_build_fallback_report_title_ignores_late_instruction_clauses() -> None:
    title = build_fallback_report_title(
        "我需要一份面向健康运营伙伴的主动健康管理产品架构方案，对未明确部分请标注为开放式。"
    )

    assert title.startswith("面向健康运营伙伴的主动健康管理产品架构方案")
    assert "未明确部分" not in title


def test_render_report_markdown_builds_single_title_and_toc() -> None:
    report_text = render_report_markdown(
        "固态电池产业深度研究",
        [
            {"title": "1. 执行摘要", "body": "第一段。"},
            {"title": "2. 商业化时间判断", "body": "第二段。"},
        ],
    )

    assert report_text.startswith("# 固态电池产业深度研究")
    assert "## 目录" in report_text
    assert "* [1. 执行摘要](#section-2)" in report_text
    assert "## 2. 商业化时间判断 <a id=\"section-3\"></a>" in report_text


def test_clean_generated_section_body_removes_stray_hash_lines() -> None:
    cleaned = clean_generated_section_body("正文第一段。\n\n#\n\n正文第二段。")

    assert cleaned == "正文第一段。\n\n正文第二段。"


def test_clean_generated_section_body_removes_horizontal_rules() -> None:
    cleaned = clean_generated_section_body("正文第一段。\n\n---\n\n正文第二段。")

    assert cleaned == "正文第一段。\n\n正文第二段。"


def test_force_attach_citations_to_section_body_preserves_body_and_adds_refs() -> None:
    body = (
        "这一节先解释商业化窗口如何受良率、成本和认证节奏共同影响。"
        "\n\n"
        "后文再分别展开供应链、专利和量产爬坡的边界。"
    )

    repaired = force_attach_citations_to_section_body(
        body,
        [3, 5, 8],
        target_unique=2,
    )

    assert "良率、成本和认证节奏共同影响" in repaired
    assert "[3][5]" in repaired


def test_build_cluster_packets_from_clusters_preserves_topic_and_citations() -> None:
    packets = build_cluster_packets_from_clusters(
        evidence_clusters=[
            {
                "cluster_id": "cluster-1",
                "topic": "商业化时间判断",
                "conflict": False,
                "sources": ["https://example.com/a"],
                "fact_ids": ["fact-1"],
            }
        ],
        fact_lookup={
            "fact-1": {
                "fact_id": "fact-1",
                "claim": "2027 年前仍受良率约束",
                "source": "https://example.com/b",
            }
        },
        citation_map={
            "https://example.com/a": 3,
            "https://example.com/b": 5,
        },
    )

    assert len(packets) == 1
    assert packets[0]["topic"] == "商业化时间判断"
    assert packets[0]["citations"] == [3, 5]
    assert packets[0]["facts"][0]["citation_numbers"] == [5]


def test_merge_section_cluster_packets_with_topics_backfills_topic_key() -> None:
    merged = merge_section_cluster_packets_with_topics(
        {
            "风险与不确定性": [
                {"cluster_id": "cluster-risk", "topic": "风险与不确定性", "facts": [], "citations": [2]}
            ]
        },
        [
            {
                "cluster_id": "cluster-time",
                "topic": "商业化时间判断",
                "facts": [{"claim": "量产窗口仍待验证"}],
                "citations": [4],
            }
        ],
    )

    assert "商业化时间判断" in merged
    assert merged["商业化时间判断"][0]["cluster_id"] == "cluster-time"


def test_extract_reference_numbers_from_text_returns_sorted_unique_numbers() -> None:
    numbers = extract_reference_numbers_from_text("结论[5][2][5]，补充[3]。")

    assert numbers == [2, 3, 5]


def test_dedupe_report_paragraphs_removes_near_duplicate_long_paragraphs() -> None:
    duplicated = dedupe_report_paragraphs(
        """
## 1. 执行摘要

固态电池量产窗口仍受工艺良率、认证进度和原材料约束共同限制，因此时间表必须附加条件，不能把样线封顶等同于规模商用。

固态电池量产窗口仍受工艺良率、认证进度和原材料约束共同限制，因此时间表必须附加条件，不能把样线封顶直接等同于规模商用。

## 2. 风险与不确定性

另一段内容保留。
""".strip()
    )

    assert duplicated.count("固态电池量产窗口仍受工艺良率") == 1
    assert "另一段内容保留。" in duplicated


def test_format_user_facing_report_strips_internal_anchors_and_links() -> None:
    formatted = format_user_facing_report(
        """# 标题 <a id="section-1"></a>

## 目录

* [1. 核心摘要](#section-2)

---

## 1. 核心摘要 <a id="section-2"></a>

正文[1](#ref-1)。

### References
<a id="ref-1"></a>[1] Example Source - https://example.com
"""
    )

    assert '<a id="section-1"></a>' not in formatted
    assert "* 1. 核心摘要" in formatted
    assert "---" not in formatted
    assert "正文[1]。" in formatted
    assert "## References" in formatted
    assert "<a id=\"ref-1\"></a>" not in formatted


def test_strip_unsupported_numeric_references_removes_unmapped_markers() -> None:
    cleaned, removed = strip_unsupported_numeric_references(
        "正文[1][3]，还有[9]。",
        max_reference_number=3,
    )

    assert removed == 1
    assert cleaned == "正文[1][3]，还有。"


def test_build_section_degradation_prompt_block_returns_levels() -> None:
    compact = build_section_degradation_prompt_block("compact", chinese=True)
    simplified = build_section_degradation_prompt_block("simplified", chinese=True)
    normal = build_section_degradation_prompt_block("normal", chinese=True)

    assert "compact" in compact
    assert "simplified" in simplified
    assert normal == ""


def test_ground_section_body_with_evidence_falls_back_for_weak_grounding() -> None:
    result = ground_section_body_with_evidence(
        section={
            "title": "2. 风险与不确定性",
            "purpose": "说明公开证据边界",
            "write_mode": "parallel",
        },
        section_body="这一节给出结论[99]。",
        local_evidence_pack="- 公开披露仍不足以支持确定量产时间[1][2]。",
        reference_lines=[
            "[1] Source A - https://example.com/a",
            "[2] Source B - https://example.com/b",
        ],
        local_reference_list="[1] Source A\n[2] Source B",
        structured_findings_excerpt="公开披露仍不足",
        evidence_summary_excerpt="证据摘要",
        evidence_digest_excerpt="- 公开披露仍不足[1]",
        full_reference_list="[1] Source A\n[2] Source B",
        section_cluster_packets={},
        all_section_cluster_packets=[],
    )

    assert result["weak_grounding"] is True
    assert result["local_ref_count"] == 2
    assert result["final_body_ref_count"] >= 1
    assert "[99]" not in result["section_body"]
    assert "公开披露仍不足" in result["section_body"]


def test_evaluate_section_quality_flags_short_body_and_missing_refs() -> None:
    result = evaluate_section_quality(
        section_body="过短内容。",
        write_mode="parallel",
        minimum_chars=300,
        minimum_citations=2,
        local_reference_count=2,
    )

    assert result["passes"] is False
    assert "section_body_too_short" in result["reasons"]
    assert "section_missing_required_citations" in result["reasons"]


def test_count_valid_reference_numbers_only_counts_existing_numbers() -> None:
    numbers = count_valid_reference_numbers("正文[1][2][8]", max_reference_number=2)

    assert numbers == {1, 2}


def test_extract_evidence_lines_from_pack_skips_headings_and_dedupes() -> None:
    lines = extract_evidence_lines_from_pack(
        """
## 商业化时间判断
- 公司 A 披露 2027 年量产目标 [1]
- 公司 A 披露 2027 年量产目标 [1]
## 风险与不确定性
- 公开资料未披露良率口径 [2]
""".strip()
    )

    assert lines == [
        "公司 A 披露 2027 年量产目标 [1]",
        "公开资料未披露良率口径 [2]",
    ]


def test_build_grounded_fallback_section_body_uses_evidence_lines_and_refs() -> None:
    body = build_grounded_fallback_section_body(
        section_title="2. 商业化时间判断",
        section_purpose="判断落地时间窗口和延迟条件",
        local_evidence_pack="""
## 商业化时间判断
- 公司 A 披露 2027 年量产目标 [1]
- 公司 B 表示当前仍处于样线验证阶段 [2]
- 未披露 GWh 级稳定量产对应的良率口径 [3]
""".strip(),
        max_reference_number=3,
    )

    assert "公司 A 披露 2027 年量产目标 [1]。" in body
    assert "公司 B 表示当前仍处于样线验证阶段 [2]。" in body
    assert "[1]" in body and "[2]" in body and "[3]" in body
    assert "未披露" in body


def test_build_grounded_fallback_section_body_handles_empty_evidence_pack() -> None:
    body = build_grounded_fallback_section_body(
        section_title="4. 风险与不确定性",
        section_purpose="说明现阶段无法确认的事项",
        local_evidence_pack="",
        max_reference_number=0,
        evidence_gap_note="后续应优先补充官方白皮书、标准原文与原始论文。",
    )

    assert "一手公开证据仍然不足" in body
    assert "后续应优先补充官方白皮书" in body


def test_report_text_looks_like_failure_detects_placeholder_error_text() -> None:
    assert report_text_looks_like_failure("Error generating final report: boom")
    assert report_text_looks_like_failure("最终报告生成超时，请稍后重试。")
    assert not report_text_looks_like_failure("# 正常报告\n\n正文。")


def test_build_evidence_gap_report_produces_deliverable_sections() -> None:
    report = build_evidence_gap_report(
        research_brief="调研固态电池什么时候能成、谁最厉害、有哪些坑",
        findings_text="""
- 搜索API持续返回 No valid search results found
- 已尝试中文、英文、公司名与技术路线关键词
- 未获取到可核验的一手网页来源
""".strip(),
        messages_text="研究员记录：本次任务出现明显证据缺口，不能形成双源结论。",
    )

    assert "# 固态电池什么时候能成、谁最厉害、有哪些坑证据缺口报告" in report
    assert "## 3. 本次检索范围与失败现象" in report
    assert "## 5. 已获取但尚未满足引用门槛的公开线索" in report
    assert "## 7. 建议的补证路径" in report
    assert "No valid search results found" in report
    assert "围绕概括最重要的判断" not in report


def test_extract_evidence_gap_lines_skips_internal_diagnostics() -> None:
    lines = extract_evidence_gap_lines(
        """
- 调用 think_tool 汇总内部诊断信息
- 审查反馈：研究员仅输出一行工具报错信息
- 公开网络未检索到健康经纬CRM平台 2022-2026 年人群分层模型
- 未列出已尝试的检索关键词与范围
- 未检索到与 AI 研究员 绩效评估 维度 覆盖率 直接相关的网页结果
""".strip(),
        markers=["调用", "未检索到", "审查反馈", "未列出"],
        max_items=8,
    )

    assert "调用 think_tool 汇总内部诊断信息" not in lines
    assert not any("审查反馈" in line for line in lines)
    assert "公开网络未检索到健康经纬CRM平台 2022-2026 年人群分层模型" in lines
    assert "未列出已尝试的检索关键词与范围" in lines
    assert not any("AI 研究员" in line for line in lines)


def test_build_evidence_gap_report_is_domain_neutral_for_health_architecture() -> None:
    report = build_evidence_gap_report(
        research_brief=(
            "我需要一份面向健康运营伙伴的主动健康管理产品架构方案，"
            "基于 CRM 平台说明人群分层、触达矩阵与 AI 能力。"
            "对未明确部分请标注为开放式。"
        ),
        findings_text="""
- 公开网络未检索到健康经纬CRM平台 2022-2026 年人群分层模型
- 未找到官方产品文档或白皮书
""".strip(),
        messages_text="研究员记录：多轮搜索失败，当前只能输出证据边界与补证路径。",
    )

    assert "# 面向健康运营伙伴的主动健康管理产品架构方案证据缺口报告" in report
    assert "量产时间点" not in report
    assert "产能、良率、成本" not in report
    assert "官方文档、产品白皮书、标准原文" in report


def test_extract_provisional_findings_lines_keeps_source_like_lines_only() -> None:
    lines = extract_provisional_findings_lines(
        """
- Toyota Technical Workshop 2024-06-13 官方纪要披露目标 2027-28 量产
- 未获取到 AEC-Q100 通过节点
- QuantumScape Business Update 2024-02-21 提到 16-layer prototype
""".strip(),
        max_items=4,
    )

    assert len(lines) == 2
    assert any("Toyota Technical Workshop" in line for line in lines)
    assert all("未获取到" not in line for line in lines)


def test_infer_public_source_url_from_doi_and_patent_identifiers() -> None:
    assert (
        infer_public_source_url("DOI:10.1002/aenm.202500123 表 2")
        == "https://doi.org/10.1002/aenm.202500123"
    )
    assert (
        infer_public_source_url("TW I803811 权利要求 1, 7")
        == "https://patents.google.com/patent/TWI803811"
    )


def test_is_probably_low_value_reference_rejects_orcid_and_toc_pages() -> None:
    assert is_probably_low_value_reference(
        "orcid.org",
        "https://orcid.org/0000-0001-2345-6789",
    )
    assert is_probably_low_value_reference(
        "ACS Applied Energy Materials Vol. 5 No. 2 - ACS Publications",
        "https://pubs.acs.org/toc/aaemcq/5/2",
    )
    assert not is_probably_low_value_reference(
        "DOI:10.1002/aenm.202500123",
        "https://doi.org/10.1002/aenm.202500123",
    )


def test_score_section_packet_relevance_matches_specific_section_to_generic_packet() -> None:
    packet = {
        "topic": "风险与不确定性 | 上游原材料",
        "citations": [2, 5],
        "conflict": True,
        "facts": [
            {"claim": "锂、镍等关键材料供应集中度较高，出口与关税变化会影响成本。"},
        ],
    }

    score = score_section_packet_relevance(
        section_title="3. 供应链与原材料风险",
        section_purpose="量化原材料供应集中度、关税变化和成本敏感度。",
        must_cover=["供应集中度", "地缘政治", "成本影响"],
        packet=packet,
    )

    assert score > 0


def test_should_retry_with_monolithic_report_for_evidence_rich_weak_parallel_output() -> None:
    assert should_retry_with_monolithic_report(
        used_parallel_report=True,
        hard_evidence_gap=False,
        coverage_total=18,
        coverage_ratio=0.0,
        parallel_acceptance_ratio=0.25,
        body_reference_count=0,
        minimum_body_references=6,
        reference_line_count=15,
        fact_source_count=10,
    )
    assert not should_retry_with_monolithic_report(
        used_parallel_report=True,
        hard_evidence_gap=False,
        coverage_total=18,
        coverage_ratio=0.67,
        parallel_acceptance_ratio=0.25,
        body_reference_count=4,
        minimum_body_references=6,
        reference_line_count=15,
        fact_source_count=10,
    )
    assert not should_retry_with_monolithic_report(
        used_parallel_report=True,
        hard_evidence_gap=True,
        coverage_total=18,
        coverage_ratio=0.0,
        parallel_acceptance_ratio=0.25,
        body_reference_count=0,
        minimum_body_references=6,
        reference_line_count=15,
        fact_source_count=10,
    )


def test_should_enter_evidence_gap_mode_for_zero_source_run() -> None:
    assert should_enter_evidence_gap_mode(
        reference_line_count=0,
        fact_source_count=0,
        evidence_cluster_count=0,
        section_pack_count=0,
        observed_external_url_count=3,
        search_failure_hits=0,
        structured_findings_text="",
        evidence_summary_text="",
    )


def test_should_not_enter_evidence_gap_mode_when_grounded_evidence_exists() -> None:
    assert not should_enter_evidence_gap_mode(
        reference_line_count=5,
        fact_source_count=4,
        evidence_cluster_count=3,
        section_pack_count=4,
        observed_external_url_count=8,
        search_failure_hits=0,
        structured_findings_text='{"facts":[{"claim":"x"}]}',
        evidence_summary_text="summary",
    )


def test_should_enter_evidence_gap_mode_when_references_are_too_sparse() -> None:
    assert should_enter_evidence_gap_mode(
        reference_line_count=1,
        fact_source_count=8,
        evidence_cluster_count=10,
        section_pack_count=6,
        observed_external_url_count=1,
        search_failure_hits=0,
        structured_findings_text='{"facts":[{"claim":"x"}]}',
        evidence_summary_text="summary",
    )


def test_should_enter_evidence_gap_mode_for_gap_like_0316_5_run() -> None:
    assert should_enter_evidence_gap_mode(
        reference_line_count=0,
        fact_source_count=1,
        evidence_cluster_count=6,
        section_pack_count=5,
        observed_external_url_count=12,
        search_failure_hits=6,
        structured_findings_text='{"facts":[{"claim":"公开搜索无有效结果"}]}',
        evidence_summary_text="多轮搜索失败，应转为线索与缺口说明。",
    )
