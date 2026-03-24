# file_breakdown.md

## 1. 文档目的

本文件是 `spec_v2.md` 的实施拆分版，面向后续 Codex 开发使用。

目标不是重复完整 spec，而是把本轮重构按**仓库文件**拆成可执行任务，明确：

- 每个文件为什么要改
- 每个文件要改什么
- 输入/输出合同如何变化
- 需要补哪些测试
- 每个文件的验收标准是什么

本拆分严格遵循以下原则：

1. 只围绕已明确目标设计：通用 deep research、稳定交付高质量报告、benchmark 驱动开发。
2. 不默认用户已经完全想清楚实现路径；但在不存在关键歧义时，基于最合理解释继续。
3. 优先最小完整方案，不做无关业务扩展，不引入与当前需求无关的替代路径。
4. 允许加入必要的输入约束、状态检查和边界保护，但不扩展成复杂降级树。

---

## 2. 已确认事实

以下内容来自当前仓库代码，已确认：

1. 主图当前为：
   `clarify_with_user -> write_research_brief -> research_supervisor -> evidence_synthesis -> structured_findings_generation -> final_report_generation`
2. `AgentState` 当前已有 brief / evidence / findings / final_report 等字段，但没有统一的交付模式、报告合同、报告校验结果字段。
3. `supervisor_module.py` 已有 topic overlap / topic repair / ConductResearch 参数归一化逻辑。
4. `researcher_module.py` 已有低信号搜索、review、repair、压缩交接等机制。
5. `evidence_module.py` 已有事实抽取、聚类、coverage、fast synthesis 等机制。
6. `report_generation_utils.py` 已有 report contract、section evidence、reference subset、gap report、retry 规则等工具函数。
7. benchmark 已有 `benchmark_manifest.json`、`benchmark_evaluator.py`、`benchmark_suite.py` 闭环，评分维度为五维评分 + hard fail。

---

## 3. 设计假设与未验证前提

### 3.1 设计假设

1. 不修改当前对外 API 与调用入口。
2. 不重写整套主图，只做最小完整重构。
3. 主图只新增一个 `delivery_decision` 节点。
4. `final_report_generation` 在内部拆成 `plan -> write -> verify` 三阶段，但不拆成三个主图节点。
5. benchmark 继续沿用现有五维评分和 hard-fail 思路，在此基础上做最小必要扩展。

### 3.2 未验证前提

1. 当前线上真实任务分布与失败分布没有全量统计。
2. `structured_findings_generation` 的独立收益尚未通过节点级 benchmark 量化。
3. 当前各节点的真实耗时占比没有统一 profiling 数据。
4. trace 埋点是否在所有运行入口稳定贯通，尚未完全验证。

以上未验证项会影响后续优化优先级，但不阻碍本轮最小方案开发。

---

## 4. 本轮要交付的最小完整能力

本轮不追求“更多模式”或“更多兜底”，只交付以下最小能力：

1. 系统在进入最终报告前，显式做一次 `delivery_decision`。
2. 系统只支持两种交付模式：
   - `standard_report`
   - `bounded_report`
3. `final_report_generation` 在内部显式分为：
   - 规划（plan）
   - 成文（write）
   - 校验（verify）
4. 报告生成前后都能写入统一 state contract，便于 benchmark 与测试验证。
5. benchmark 能验证：
   - 完成率是否提升
   - 模式选择是否正确
   - hard fail 是否没有退化

---

## 5. 文件拆分总览

| 文件 | 角色 | 本轮动作 |
| --- | --- | --- |
| `state.py` | 全局状态与结构化 schema | 必改 |
| `configuration.py` | 运行参数与阈值 | 必改 |
| `graph.py` | 主图编排 | 必改 |
| `deep_researcher.py` | 主节点实现 | 必改 |
| `supervisor_module.py` | 研究调度与 topic 对齐 | 必改 |
| `researcher_module.py` | researcher 子图与 stop 条件 | 必改 |
| `evidence_module.py` | 证据综合与 coverage | 必改 |
| `structured_findings_utils.py` | findings 构造与合并 | 必改 |
| `report_generation_utils.py` | 报告 contract / writer / verify 工具 | 必改 |
| `research_brief_utils.py` | brief 规范化 | 轻改 |
| `templates.py` | prompt 模板 | 必改 |
| `utils.py` | 通用工具 | 按需改 |
| `context_manager.py` | 上下文装配 | 按需改 |
| `benchmark_evaluator.py` | benchmark 评分器 | 必改 |
| `benchmark_manifest.json` | 样本定义 | 必改 |
| `benchmark_suite.py` | suite 运行与 compare | 必改 |
| `benchmark_baseline_20260317.json` | 参考基线 | 不直接改，生成新 baseline |

---

## 6. 按文件拆分的开发任务

## 6.1 `state.py`

### 目标

把“隐式流程约束”升级成“显式状态合同”，让主图每一步都可验证。

### 需要修改

#### 6.1.1 新增枚举/结构化状态字段

在 `AgentState` 中新增：

- `delivery_mode: str`
- `delivery_decision_reason: str`
- `report_contract: Dict[str, Any]`
- `report_verification: Dict[str, Any]`
- `structured_findings_payload: Dict[str, Any]`
- `search_failure_hits: int`
- `execution_summary: Dict[str, Any]`

建议取值：

- `delivery_mode ∈ {"standard_report", "bounded_report"}`

#### 6.1.2 扩展 `ConductResearch`

当前 `ConductResearch` 只有：

- `research_topic`
- `role`
- `researcher_id`

改为最小结构化合同：

- `research_topic`
- `sub_question`
- `role`
- `researcher_id`
- `must_include_terms: List[str] = []`
- `brief_anchor_excerpt: str = ""`

要求：

- 保持对旧字段兼容
- 不引入与当前目标无关的新业务字段

#### 6.1.3 新增结构化验证模型

新增：

- `DeliveryDecisionResult`
- `ReportVerificationResult`

### 输入/输出合同变化

- `structured_findings_generation` 输出时，除了 `structured_findings` 字符串，还应回写 `structured_findings_payload`
- `delivery_decision` 回写 `delivery_mode`、`delivery_decision_reason`、`report_contract`
- `final_report_generation` 回写 `report_verification`

### 需要补的测试

- `tests/unit/test_state_contract.py`
  - 新字段默认值与可选性测试
  - `ConductResearch` 新旧 schema 兼容测试
  - `DeliveryDecisionResult` / `ReportVerificationResult` 序列化测试

### 验收标准

1. 不改现有外部 state 调用方式。
2. 新字段能被 graph 中各节点安全读写。
3. 旧日志/旧样本不会因为 state schema 增长而崩溃。

---

## 6.2 `configuration.py`

### 目标

把本轮新增能力所需阈值与开关配置化，避免硬编码分散在多个模块。

### 需要修改

新增配置项：

- `enable_delivery_decision: bool = True`
- `delivery_standard_min_fact_sources: int = 2`
- `delivery_standard_min_reference_count: int = 3`
- `delivery_standard_min_section_coverage_ratio: float = 0.35`
- `bounded_report_when_search_failures: int = 2`
- `report_verifier_enabled: bool = True`
- `report_verifier_allow_rewrite: bool = True`
- `structured_findings_mode: str = "auto"`

说明：

- `structured_findings_mode ∈ {"auto", "full", "heuristic_only"}`
- 本轮不引入复杂预算控制器，只保留和最小方案直接相关的配置

### 需要补的测试

- `tests/unit/test_configuration_defaults.py`
  - 默认值测试
  - 配置反序列化测试
  - 非法枚举值校验测试

### 验收标准

1. 所有新阈值均有默认值。
2. 主流程在不传新配置时仍可运行。
3. 所有判定逻辑都通过配置读取，不在模块内部散落新 magic number。

---

## 6.3 `graph.py`

### 目标

以最小主图改动显式引入交付决策层。

### 需要修改

1. 新增节点：`delivery_decision`
2. 调整边：

现有：
`structured_findings_generation -> final_report_generation`

改为：
`structured_findings_generation -> delivery_decision -> final_report_generation`

### 需要新增/调用

从 `deep_researcher.py` 导入新节点函数：

- `delivery_decision`

### 需要补的测试

- `tests/subgraph/test_graph_topology.py`
  - 主图节点存在性测试
  - 主图边连接测试
  - graph compile 测试

### 验收标准

1. 主图只新增这一个节点。
2. 其余主图顺序保持不变。
3. graph compile 后可正常执行旧任务。

---

## 6.4 `deep_researcher.py`

### 目标

在现有主节点实现中增加显式交付决策，并把 `final_report_generation` 内部结构化为 plan/write/verify。

### 需要修改

#### 6.4.1 新增 `delivery_decision(state, config)`

功能：

- 读取 brief / evidence / findings / source_registry / notes
- 依据最小规则判断进入：
  - `standard_report`
  - `bounded_report`
- 生成最小 `report_contract`

输出：

- `delivery_mode`
- `delivery_decision_reason`
- `report_contract`

#### 6.4.2 重构 `final_report_generation`

内部显式拆成三个私有步骤：

- `_plan_report(...)`
- `_write_report(...)`
- `_verify_report(...)`

要求：

- 仍然保留现有函数作为 graph 节点入口
- 不额外增加主图节点
- 不改变最终输出字段 `final_report`

#### 6.4.3 删除或收敛重复路由逻辑

当前 final report 内部已有 evidence-gap / monolithic retry / fallback 逻辑。

本轮要求：

- mode 判定统一由 `delivery_decision` 决定
- `final_report_generation` 内部不再重复做“主模式选择”
- 允许保留必要的边界 fallback，但不得与主模式冲突

#### 6.4.4 结构化 findings 的消费改造

要求：

- 优先消费 `structured_findings_payload`
- `structured_findings` 字符串仅作为 prompt 输入补充，不再作为唯一合同来源

### 需要补的测试

- `tests/unit/test_delivery_decision.py`
  - 标准报告判定测试
  - 受限报告判定测试
  - 缺少 findings / 缺少 facts 时的边界测试

- `tests/subgraph/test_final_report_pipeline.py`
  - `_plan_report` 输出 contract 测试
  - `_write_report` 产出结构测试
  - `_verify_report` 规则测试

### 验收标准

1. `delivery_decision` 是进入最终报告前唯一的主模式判定入口。
2. `final_report_generation` 在不改主图的前提下完成内部职责拆分。
3. `final_report_generation` 不再重复做主模式路由。

---

## 6.5 `supervisor_module.py`

### 目标

减少 topic drift 和 schema mismatch，同时不扩展业务目标。

### 需要修改

#### 6.5.1 收敛 `normalize_conduct_research_args`

要求：

- 继续支持旧字段别名兼容
- 统一产出新的最小结构化 `ConductResearch` 合同
- 对 topic repair 结果显式保留：
  - `sub_question`
  - `must_include_terms`
  - `brief_anchor_excerpt`

#### 6.5.2 topic 对齐检查前移为硬校验

当前已有：

- `topic_overlap_metrics`
- `topic_matches_research_brief`

本轮要求：

- 在 dispatch 前统一执行一次
- 不合格任务直接拒绝 dispatch
- 显式记录拒绝原因，便于 benchmark 使用

#### 6.5.3 低信号停止逻辑与交付目标对齐

当前已有 supervisor 低信号终止。

本轮要求：

- 终止时不要只结束研究，还要留下明确可消费的 `search_failure_hits` / `execution_summary`
- 为下游 `delivery_decision` 提供可解释信号

### 需要补的测试

- `tests/unit/test_supervisor_dispatch_contract.py`
  - alias 输入归一化测试
  - topic drift 拒绝测试
  - 正常 topic dispatch 测试

- `tests/subgraph/test_supervisor_termination.py`
  - 连续低信号后终止测试
  - 终止时 failure 信号落 state 测试

### 验收标准

1. `ConductResearch` schema mismatch 不再进入 researcher 子图。
2. topic drift 在 supervisor 出口即被阻断。
3. 低信号终止信息可被 `delivery_decision` 直接消费。

---

## 6.6 `researcher_module.py`

### 目标

提高研究过程的收敛性，减少空转，不引入新的业务流程分支。

### 需要修改

#### 6.6.1 明确 researcher 的 stop 结果输出

当前 researcher 已有：

- `low_signal_search_streak`
- `compressed_research`
- `review_feedback`

本轮要求新增或明确输出：

- `search_failure_hits`
- `independent_source_count`
- `research_value_score`

说明：

- 不要求新增复杂打分器
- 可以复用当前 `extract_independent_sources_from_messages`、`estimate_research_value_score`

#### 6.6.2 review / repair 只保留最小必要路径

要求：

- 当低信号已经确认时，不再继续无效 repair
- review 失败后只有在“仍可能显著改善最终交付”时才进入 repair
- 否则直接压缩交给 evidence / delivery

#### 6.6.3 trace 埋点对齐 benchmark

要求：

- 现有 trace 字段与 `benchmark_evaluator.py` 中解析字段保持一致
- `trace_task_id` 在 suite 跑法中必须能稳定透传

### 需要补的测试

- `tests/unit/test_researcher_stop_logic.py`
  - 连续低信号退出测试
  - review 不触发 repair 测试
  - repair 触发条件测试

- `tests/subgraph/test_researcher_trace_contract.py`
  - trace payload 字段完整性测试
  - trace_task_id 透传测试

### 验收标准

1. 低信号场景下 researcher 更快收敛，不继续空转。
2. 输出足够支撑下游交付决策。
3. trace 结果能被 benchmark 稳定解析。

---

## 6.7 `evidence_module.py`

### 目标

把 evidence 层从“汇总器”提升为“交付判断前的证据支撑层”。

### 需要修改

#### 6.7.1 输出最小 section coverage 支撑信息

当前已有：

- `evidence_summary`
- `coverage_matrix`
- `evidence_clusters`
- `conflict_notes`

本轮要求新增：

- `section_coverage_ratio`
- `fact_source_count`
- `citation_candidate_count`

注意：

- 不要求直接生成复杂 `section_evidence_packs`
- 只要求产出供 `delivery_decision` 与 report planner 使用的最小量化指标

#### 6.7.2 保留 fast synthesis，但统一为可测行为

要求：

- fast mode 触发条件通过配置或可见阈值控制
- 触发时写入 execution_summary / debug 信号
- benchmark 可识别 fast synthesis 是否发生

### 需要补的测试

- `tests/unit/test_evidence_summary_metrics.py`
  - coverage ratio 计算测试
  - fact source count 测试
  - citation candidate count 测试

- `tests/subgraph/test_evidence_fast_mode.py`
  - fast synthesis 触发测试
  - fast synthesis 输出合同测试

### 验收标准

1. 下游不再自己重复估算关键 evidence 指标。
2. fast mode 触发条件和结果可测试、可观测。
3. evidence 输出足以支持最小交付决策。

---

## 6.8 `structured_findings_utils.py`

### 目标

让 structured findings 成为可消费合同，而不只是摘要字符串。

### 需要修改

#### 6.8.1 扩展 findings payload

在当前：

- `facts`
- `insights`
- `uncertainties`
- `recommendations`
- `argument_tree`

基础上，最小新增：

- `reportable_scope`
- `non_reportable_scope`
- `open_questions`

说明：

- 不新增复杂 section claim map
- 只保留 final report 最小必要合同字段

#### 6.8.2 统一 heuristic / full findings 输出结构

要求：

- `build_heuristic_structured_findings()` 与 LLM findings merge 后，输出结构一致
- `merge_structured_findings_payload()` 对新字段同样负责归并

### 需要补的测试

- `tests/unit/test_structured_findings_payload.py`
  - heuristic findings 结构测试
  - merge 后结构完整性测试
  - 空 facts 时输出 contract 测试

### 验收标准

1. findings 不再只是字符串。
2. heuristic/full 两条路径结构一致。
3. final report 可以直接消费 `reportable_scope` 和 `non_reportable_scope`。

---

## 6.9 `report_generation_utils.py`

### 目标

把当前“重而杂”的 report 工具层整理为最小可验证的 report contract / writer / verifier 支撑层。

### 需要修改

#### 6.9.1 保留并规范现有 contract 工具

保留现有：

- `build_fallback_report_contract`
- `parse_report_contract_payload`
- `build_reference_subset`
- `build_section_evidence_overview`
- `build_evidence_gap_report`

要求：

- contract 输出必须兼容 `delivery_mode`
- bounded report 时，contract 不允许要求高 coverage section

#### 6.9.2 新增 verifier 工具函数

新增最小 verifier：

- `verify_report_contract_alignment(...)`
- `verify_report_references(...)`
- `verify_report_mode_compliance(...)`
- `build_report_verification_result(...)`

本轮 verifier 只检查：

1. 是否有 references section
2. 是否存在正文引用
3. bounded report 是否遵守边界（不过度确定性断言）
4. 是否出现明显内部口吻/失败文本

#### 6.9.3 收敛模式判断职责

要求：

- `should_enter_evidence_gap_mode()` 不再作为主流程 mode 决策入口
- 允许保留为兼容辅助函数，但主流程只由 `delivery_decision` 决定模式

### 需要补的测试

- `tests/unit/test_report_verifier.py`
  - references 缺失测试
  - bounded report 边界测试
  - internal marker 检测测试
  - report failure text 检测测试

- `tests/unit/test_report_contract_mode_alignment.py`
  - standard report contract 测试
  - bounded report contract 测试

### 验收标准

1. report 工具层支持 `plan -> write -> verify` 三阶段。
2. verifier 是独立可测试逻辑，不与 writer prompt 混在一起。
3. bounded report 的边界可以被规则验证。

---

## 6.10 `research_brief_utils.py`

### 目标

保持 brief 作为上游合同来源的稳定性。

### 需要修改

最小修改：

1. 为 brief 归一化增加 anchor term 提取辅助函数，供 supervisor 使用。
2. 确保 brief 为空或结构化失败时，启发式 brief 至少包含：
   - 研究对象
   - 目标问题
   - 关键维度

### 需要补的测试

- `tests/unit/test_research_brief_normalization.py`
  - 空输入测试
  - heuristic brief 结构测试
  - anchor term 提取测试

### 验收标准

1. brief 始终可被 supervisor topic 对齐逻辑消费。
2. 不引入新业务结构。

---

## 6.11 `templates.py`

### 目标

使 prompt 模板与新合同一致，但不扩大业务目标。

### 需要修改

#### 6.11.1 supervisor 相关模板

要求：

- 明确要求子任务保持与 brief 对齐
- 子任务输出遵循新的 `ConductResearch` 最小结构

#### 6.11.2 structured findings 模板

要求：

- 输出 `reportable_scope`
- 输出 `non_reportable_scope`
- 输出 `open_questions`

#### 6.11.3 final report 模板

要求：

- 接受 `delivery_mode`
- `bounded_report` 时，不要求虚构完整覆盖
- 明确 references / uncertainty / evidence boundary 表达规则

### 需要补的测试

- `tests/unit/test_prompt_contract_strings.py`
  - 关键字段存在性测试
  - bounded_report 指令测试

### 验收标准

1. prompt 与 state contract 一致。
2. 不在 prompt 中引入 spec 未定义的新模式或新业务目标。

---

## 6.12 `utils.py`

### 目标

承载本轮新增但适合通用化的轻量辅助函数。

### 需要修改

按需新增：

- `safe_ratio(numerator, denominator)`
- `normalize_mode_name(value)`
- `coerce_optional_dict(value)`

说明：

- 仅在多个模块重复需要时才新增
- 不把业务逻辑搬进 utils

### 需要补的测试

- `tests/unit/test_utils_helpers.py`

### 验收标准

1. utils 仅承载通用工具。
2. 不出现“为了复用而过度抽象”。

---

## 6.13 `context_manager.py`

### 目标

仅在必要时支持新合同字段装配。

### 需要修改

按需检查并补齐：

- `delivery_mode`
- `report_contract`
- `structured_findings_payload`

说明：

- 如果当前上下文装配链路不经过该文件，可不做实质修改
- 但需要确认不会因新增 state 字段被忽略或截断

### 需要补的测试

- `tests/unit/test_context_manager_contract.py`（如有必要）

### 验收标准

1. 新字段不会在上下文层被吞掉。
2. 不做无意义重构。

---

## 6.14 `benchmark_evaluator.py`

### 目标

让 benchmark 可以验证本轮新增的“完成率 / 模式正确性 / 可交付性”目标。

### 需要修改

#### 6.14.1 扩展 `ReportMetrics`

新增：

- `delivery_mode_detected`
- `references_section_present`
- `body_reference_count`
- `bounded_report_boundary_ok`

#### 6.14.2 扩展 `LogMetrics`

新增：

- `delivery_mode_selected`
- `delivery_decision_reason`
- `search_failure_hits`
- `fast_synthesis_triggered`

#### 6.14.3 扩展评分逻辑

保留五维评分与 hard fail，不改总框架；新增下列判定：

- mode 应用错误时，扣 `deliverability` 或 `process_correctness`
- bounded report 没写清边界时，扣 `report_reliability`
- delivery decision 缺失时，扣 `process_correctness`

#### 6.14.4 保留 hard fail 范围

继续 hard fail：

- `research_topic_drift`
- `conduct_research_schema_mismatch`
- `unsupported_deterministic_claims`
- `missing_references_section`
- `internal_report_tone`

本轮不新增过多 hard fail 种类。

### 需要补的测试

- `tests/benchmark/test_evaluator_delivery_mode.py`
  - standard mode 识别测试
  - bounded mode 识别测试
  - bounded mode 边界违规测试

- `tests/benchmark/test_evaluator_hard_fail_regression.py`
  - 现有 hard fail 不退化测试

### 验收标准

1. evaluator 能识别本轮新增模式与交付信号。
2. 五维评分与 hard fail 主体框架不变。
3. 新逻辑不会把旧 baseline 全部打坏。

---

## 6.15 `benchmark_manifest.json`

### 目标

让 benchmark 明确验证“模式正确性”和“完成率提升”。

### 需要修改

为每个 task 新增可选字段：

- `expected_delivery_mode`
- `expected_completion_without_error`

现有字段保留：

- `task_id`
- `task_class`
- `topic_group`
- `topic`
- `log_path`
- `report_path`
- `expected_hard_fail`
- `expected_reasons`

### 新样本要求

在现有 6 个样本基础上，新增最少 2 个样本：

1. **C-正向样本**
   - 证据有限，但系统应正确输出 `bounded_report`
   - 不应 hard fail

2. **开放式正常样本**
   - 主题开放、分支较多，但系统应稳定完成 `standard_report`
   - 用于验证“通用研究”场景完成率

### 需要补的测试

- `tests/benchmark/test_manifest_schema.py`
  - 新字段可选性测试
  - 样本 schema 兼容测试

### 验收标准

1. manifest 能表达本轮新增目标。
2. 不破坏旧样本。
3. 至少新增 2 个样本，覆盖正向 bounded / 正向 standard。

---

## 6.16 `benchmark_suite.py`

### 目标

让 suite 在 compare 时展示本轮最关心的变化：完成率、交付模式、hard fail 是否退化。

### 需要修改

#### 6.16.1 扩展 task 汇总字段

新增展示：

- `expected_delivery_mode`
- `actual_delivery_mode`
- `completion_without_error`

#### 6.16.2 扩展 suite summary

新增：

- `completion_without_error_rate`
- `delivery_mode_match_rate`

#### 6.16.3 compare 输出增强

在 compare markdown 中展示：

- 每个 task 的 mode delta
- completion 变化
- hard fail 变化

### 需要补的测试

- `tests/benchmark/test_suite_compare_delivery.py`
  - compare 输出字段测试
  - summary 聚合测试

### 验收标准

1. suite compare 能清楚展示“这次改动是否更能交付”。
2. 不改变现有 baseline compare 运行方式。

---

## 7. 建议实施顺序

### Phase 1：先打通主合同

1. 改 `state.py`
2. 改 `configuration.py`
3. 改 `graph.py`
4. 在 `deep_researcher.py` 加 `delivery_decision`

### Phase 2：收紧上游输入与 stop 条件

5. 改 `supervisor_module.py`
6. 改 `researcher_module.py`
7. 改 `research_brief_utils.py`

### Phase 3：补齐中游证据与 findings 合同

8. 改 `evidence_module.py`
9. 改 `structured_findings_utils.py`
10. 改 `templates.py`

### Phase 4：重构最终报告与校验

11. 改 `report_generation_utils.py`
12. 改 `deep_researcher.py` 中 `final_report_generation`
13. 补 `utils.py` / `context_manager.py` 按需支持

### Phase 5：补 benchmark 与回归体系

14. 改 `benchmark_evaluator.py`
15. 改 `benchmark_manifest.json`
16. 改 `benchmark_suite.py`
17. 生成新 baseline 结果文件（不要直接覆盖旧 baseline）

---

## 8. 测试拆分

## 8.1 单元测试

应新增的最小测试集合：

- `tests/unit/test_state_contract.py`
- `tests/unit/test_configuration_defaults.py`
- `tests/unit/test_delivery_decision.py`
- `tests/unit/test_supervisor_dispatch_contract.py`
- `tests/unit/test_researcher_stop_logic.py`
- `tests/unit/test_evidence_summary_metrics.py`
- `tests/unit/test_structured_findings_payload.py`
- `tests/unit/test_report_verifier.py`
- `tests/unit/test_report_contract_mode_alignment.py`
- `tests/unit/test_research_brief_normalization.py`
- `tests/unit/test_prompt_contract_strings.py`
- `tests/unit/test_utils_helpers.py`

## 8.2 子图/流程测试

- `tests/subgraph/test_graph_topology.py`
- `tests/subgraph/test_supervisor_termination.py`
- `tests/subgraph/test_researcher_trace_contract.py`
- `tests/subgraph/test_evidence_fast_mode.py`
- `tests/subgraph/test_final_report_pipeline.py`

## 8.3 benchmark 测试

- `tests/benchmark/test_evaluator_delivery_mode.py`
- `tests/benchmark/test_evaluator_hard_fail_regression.py`
- `tests/benchmark/test_manifest_schema.py`
- `tests/benchmark/test_suite_compare_delivery.py`

---

## 9. Benchmark 完整要求

本轮 benchmark 不改评分大框架，只补足通用交付目标。

### 9.1 保留的五维评分

- `process_correctness`
- `research_effectiveness`
- `report_reliability`
- `deliverability`
- `stability_latency`

### 9.2 本轮新增观测项

- `delivery_mode_match_rate`
- `completion_without_error_rate`
- `bounded_report_boundary_ok`
- `fast_synthesis_trigger_rate`

### 9.3 必须持续监控的 hard fail

- `research_topic_drift`
- `conduct_research_schema_mismatch`
- `unsupported_deterministic_claims`
- `missing_references_section`
- `internal_report_tone`

### 9.4 样本集要求

最少 8 个样本：

- 现有 B 类 2 个
- 现有 C 类失败反例 1 个
- 新增 C 类正向样本 1 个
- 现有 D 类前段故障反例 3 个
- 新增开放式标准交付正向样本 1 个

### 9.5 本轮 compare 的通过标准

满足以下条件，才视为本轮重构完成：

1. `completion_without_error_rate` 上升或不下降
2. `delivery_mode_match_rate >= 0.9`
3. `hard_fail_count` 不上升
4. B 类样本平均总分不下降
5. C 类正向样本可以稳定通过，不被误判为 hard fail

---

## 10. 不做事项

以下内容本轮明确不做：

1. 不增加超过两个 delivery mode。
2. 不引入外部数据库、缓存、异步任务系统。
3. 不把 `final_report_generation` 拆成多个主图节点。
4. 不新增复杂 section claim graph。
5. 不引入新的 LLM judge 评分框架替代当前 benchmark。
6. 不重写整个 supervisor/researcher 子图。

---

## 11. 最终交付物

本轮开发完成后，应交付：

1. 已改动的源代码文件。
2. 新增/更新的测试文件。
3. 更新后的 `benchmark_manifest.json`。
4. 新跑出的 suite 结果与 compare 报告。
5. 一份新的 baseline 结果文件，例如：
   - `benchmark_baseline_YYYYMMDD_delivery_refactor.json`

