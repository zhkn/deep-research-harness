# pipeline

`pipeline/` 放顶层 LangGraph 主流程节点的实现。`core/graph.py` 只负责注册节点和边，是唯一主流程编排入口；旧 `deep_researcher.py` 兼容入口已删除。

## 文件职责

| 文件 | 职责 |
| --- | --- |
| `brief.py` | `clarify_with_user`、`write_research_brief` |
| `findings.py` | `structured_findings_generation` |
| `delivery.py` | `delivery_decision` |
| `final_report.py` | `final_report_generation` 主节点编排 |
| `final_report_planning.py` | 最终报告蓝图 |
| `final_report_budget.py` | token 限制解析和安全预算 |
| `final_report_prompting.py` | 整稿 prompt 构造、prompt 上下文构建和 findings 截断 |
| `final_report_prompt_fields.py` | prompt 字段裁剪和预算压缩 |
| `final_report_text.py` | 报告正文清洗、章节补充合并、伪引用清理 |
| `final_report_sections.py` | 章节列表、章节引用阈值、章节 fallback |
| `final_report_sources.py` | 来源 registry 清理、引用编号、section evidence pack |
| `final_report_section_packets.py` | 章节 cluster packet 构建、排序和选择 |
| `final_report_evidence_pack.py` | 章节本地 evidence pack 构建和 prompt 上下文包装 |
| `final_report_section_enrichment.py` | 章节正文引用补齐 |
| `final_report_fallback.py` | 确定性报告构造、确定性报告 wrapper 和终端章节 fallback |
| `final_report_persistence.py` | 最终报告本地落盘 |
| `final_report_guardrails.py` | 结构化发现 guardrails |
| `final_report_grounding.py` | 来源覆盖、证据锚定度量、coverage grounding 补齐和章节引用补齐 |
| `final_report_verification.py` | 报告校验 payload、当前上下文 wrapper 和 rewrite 标记 |
| `final_report_writer.py` | 报告写作模型调用适配 |

## 后续拆分

`final_report.py` 仍是当前最大的 pipeline 文件。继续整理时优先把写作 orchestration 分离，但主图节点仍保持 `final_report_generation` 不变。
