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
| `final_report_token_retry.py` | token 超限后的 retry 状态、prompt budget 和 findings 截断编排 |
| `final_report_contract.py` | 报告契约生成、fallback 契约、契约校验和 report_plan 构造 |
| `final_report_prompting.py` | 整稿 prompt 构造、章节生成 prompt 构造、prompt 上下文构建和 findings 截断 |
| `final_report_prompt_fields.py` | prompt 字段裁剪和预算压缩 |
| `final_report_text.py` | 报告正文清洗、章节补充合并、伪引用清理 |
| `final_report_sections.py` | 章节列表、章节引用阈值、章节尝试计划、章节 fallback |
| `final_report_sources.py` | 来源 registry 清理、来源上下文准备、引用编号、section evidence pack |
| `final_report_section_packets.py` | 章节 cluster packet 构建、排序和选择 |
| `final_report_evidence_pack.py` | 章节本地 evidence pack 构建和 prompt 上下文包装 |
| `final_report_section_enrichment.py` | 章节正文清洗、引用补齐和弱锚定 fallback |
| `final_report_fallback.py` | 确定性报告构造、确定性报告 wrapper、终端章节 fallback、fallback 输出定稿、fallback update 状态装配和 deterministic fallback orchestration |
| `final_report_state.py` | 成功/失败报告返回状态装配 |
| `final_report_persistence.py` | 最终报告本地落盘 |
| `final_report_guardrails.py` | 结构化发现 guardrails |
| `final_report_grounding.py` | 来源覆盖、证据锚定度量、coverage grounding 补齐和章节引用补齐 |
| `final_report_verification.py` | 报告校验 payload、当前上下文 wrapper、rewrite 标记和校验后修复编排 |
| `final_report_writer.py` | 报告写作模型调用适配 |
| `final_report_orchestration.py` | 分章并行写作调度、章节失败 fallback 拼装 |
| `final_report_coverage_repair.py` | coverage grounding 应用和整稿证据修复编排 |
| `final_report_length_repair.py` | 章节预算补写和增量扩写编排 |
| `final_report_repair.py` | 定稿补写/增量扩写/整稿长度修复/整稿证据修复 prompt 构造、模型调用编排、章节补充解析过滤、正文回填、修复输出规范化和接受判断 |
| `final_report_postprocess.py` | 报告长度/扩写策略解析和章节引用补齐后处理 |
| `final_report_handoff.py` | 定稿、格式化、校验后修复和 URL 统计交接 |
| `final_report_finalization.py` | 定稿清洗、无效引用处理、参考资料补齐和引用统计 |

## 后续拆分

`final_report.py` 仍是当前最大的 pipeline 文件。分章并行写作 orchestration、coverage repair orchestration、length repair orchestration、finalization-verification handoff、token retry orchestration、contract generation、补写/扩写/长度修复/整稿证据修复 prompt 构造、模型调用编排、解析、正文回填、单次/长度修复输出规范化、接受判断、定稿清洗、fallback 输出定稿、fallback update 状态装配、deterministic fallback orchestration、postprocess 和成功/失败报告状态装配已分离。后续可继续压缩主节点写作循环内的 section writer 内联 helper，但主图节点仍保持 `final_report_generation` 不变。
