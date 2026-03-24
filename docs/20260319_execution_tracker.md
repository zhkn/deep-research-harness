# 2026-03-19 实施追踪

## 当前架构判断

原始目标是：

1. researcher 负责子 topic 研究；
2. researcher 产出压缩后的研究摘要给 supervisor；
3. supervisor 基于精华摘要判断研究进度，而不是消费爆炸长原始材料。

当前代码仍然基本满足这个边界，但已经演化成“双通道”：

- supervisor 通道：
  - `modules/supervisor_module.py` 中 `supervisor_tools()` 只把 researcher 的 `compressed_research` 作为 `ToolMessage` 回灌给 supervisor；
  - supervisor 不直接消费 researcher 的 `raw_notes`、搜索结果全文或原始 URL 列表。
- downstream 证据通道：
  - researcher 会累计 `raw_notes` / `evidence_facts`，用于后续 evidence synthesis、structured findings 和 final report grounding；
  - 这部分是为了防止“summary 够短，但报告阶段证据丢光”的结构性问题。

结论：

- supervisor 上下文洁净设计仍然成立；
- 但系统整体不再是“只保留摘要”，而是“supervisor 看摘要，下游保留原始证据”；
- 当前没有发现 researcher 把大段原始材料直接塞回 supervisor prompt 的主路径。

## 当前约束判断

### 本地测试限额

本地 FastAPI 默认值此前并不符合当前测试诉求：

- `max_iterations` 默认是 `6`
- `max_react_tool_calls` 在 `main_fastapi.py` 中硬编码为 `4`

这会导致：

- 本地测试和当前希望的 `5 / 5` 口径不一致；
- 日志分析和调参时，默认预算并不透明。

本轮先改为：

- 本地默认 `supervisor max research rounds = 5`
- 本地默认 `researcher max tool calls = 5`

说明：

- 当前架构里 supervisor 的最大研究轮次仍复用 `max_researcher_iterations`；
- 尚未单独拆出 `max_supervisor_rounds` 字段，本轮不做这类结构扩展。

### 20 分钟约束

当前 20 分钟目标在实践中并没有被硬性满足，属于“目标存在，但预算约束没有收口”。

已知原因：

1. supervisor 轮次仍可能偏多；
2. researcher 仍可能在 `think -> search -> think -> search` 上消耗过多预算；
3. final report 阶段存在写作、验证、扩写、整稿修复等多段串行开销；
4. 多个超时配置仍然偏大，导致总时长没有被真正硬切断。

结论：

- 当前“20 分钟内完成”更像软目标，不是硬预算；
- 后续优化必须从节点预算、循环停止条件、最终报告阶段预算三条线同时收口。

## 本轮先做的最小改动

1. 把本地 FastAPI 默认测试限额收紧到 `5 / 5`。
2. 用测试锁住这个默认值合同。
3. 修复 final report 的 section packet 回补链路：
   - 不再只依赖 `coverage_matrix` 派生 `all_section_cluster_packets`
   - 当 `coverage_matrix` 稀薄时，直接从 `evidence_clusters` 构建全局 cluster packets
   - 再按 `cluster.topic` 回补 section packet key，降低“有证据但章节只拿到 generic digest”的概率

## 本轮已完成

### A. 本地默认测试预算改为 5 / 5

- 新增 `core/local_runtime_defaults.py`
- `main_fastapi.py` 现在默认使用：
  - `max_iterations=5`
  - `max_react_tool_calls=5`
- 并保留环境变量覆盖能力

验证：

- `tests/test_local_runtime_defaults.py`

### B. 修复 coverage 稀薄场景下的 section packet 构造

问题：

- 之前 `all_section_cluster_packets` 依赖 `coverage_matrix`
- 若 `coverage_matrix` 稀薄，但 `evidence_clusters` 本身并不空，章节证据包仍可能退回到 generic digest
- 这会推高 `zero_coverage_without_gap_mode` 风险

处理：

- 在 `report_generation_utils.py` 新增：
  - `build_cluster_packets_from_clusters()`
  - `merge_section_cluster_packets_with_topics()`
- 在 `deep_researcher.py` 中改为：
  - 先从 `evidence_clusters` 直接构建全局 packets
  - 再把这些 packets 按 `cluster.topic` 回补到 `section_cluster_packets`

验证：

- `tests/test_report_parallel_generation.py`
- `tests/test_final_report_pipeline.py`
- `tests/test_delivery_decision.py`

### C. 新增章节级预算修复

问题：

- 分章写作已有 `target_chars`，但此前只是软提示；
- 一旦后续切入整稿修复或整稿扩写，章节预算基本失效；
- 结果是“每章结构都在，但正文整体仍明显偏短”。

处理：

- 在 `report_generation_utils.py` 新增：
  - `extract_report_sections()`
  - `identify_underfilled_report_sections()`
- 在 `deep_researcher.py` 中改为：
  - 在整稿扩写前，先识别明显低于目标字数的章节；
  - 只对这些章节发起一次“章节级补写”；
  - 补写内容仍以 `SUPPLEMENT` 块回灌，直接并入原章节正文。

意图：

- 优先补齐短章节，而不是直接整篇再写一遍；
- 更贴近原始“分章写作”设计；
- 为后续把长度控制从“全局软目标”推进到“章节级可验证预算”打基础。

验证：

- `tests/test_final_report_pipeline.py`
- `tests/test_report_parallel_generation.py`

## 下一轮建议顺序

1. 先围绕 benchmark 中的 `zero_coverage_without_gap_mode` 修 coverage/grounding。
2. 再收紧 `unsupported_deterministic_claims`，限制低证据长文放行。
3. 再压 researcher 循环预算，把更多预算让给 final report。
