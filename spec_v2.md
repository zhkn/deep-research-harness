# spec.md

## 1. 文档目的

本规格文档用于指导现有 Deep Research 项目在**不改变业务目标**的前提下，完成一轮面向“通用开放式研究任务”的最小完整重构。

本次规格只围绕用户已经明确提出的目标展开：

1. 做通用 Deep Research 能力。
2. 更重要的是稳定交付一份高质量报告，而不是不断报错、降级、重试。
3. 任何改动都必须从 benchmark 和测试框架出发，做到每个环节、每个节点可验证、可测评。

本规格**不默认用户已经完全想清楚实现路径**，因此先从原始需求出发，明确已确认事实、设计假设、未验证前提，再给出最小正确方案。

---

## 2. 已确认事实

### 2.1 当前主图结构

现有 LangGraph 主图为：

`clarify_with_user -> write_research_brief -> research_supervisor -> evidence_synthesis -> structured_findings_generation -> final_report_generation`

`graph.py` 中已明确注册这 6 个节点，并按上述顺序串联。fileciteturn23file0

### 2.2 当前 state 结构

`AgentState` 当前已包含 `research_brief`、`evidence_facts`、`evidence_clusters`、`coverage_matrix`、`structured_findings`、`final_report` 等字段；但仍缺少全局执行模式、交付合同、校验结果等字段。fileciteturn25file7

### 2.3 当前已有的“交付保护”机制

系统并非没有保护机制，当前至少已有以下能力：

- `write_research_brief` 在结构化生成失败时会回退启发式 brief。fileciteturn25file6
- `evidence_synthesis` 在多 batch 或 reduce 失败时会切到 fast synthesis。fileciteturn24file4
- `structured_findings_generation` 在 facts 为空或生成失败时会回退启发式 findings。fileciteturn24file9turn25file6
- `final_report_generation` 会基于引用数、fact source、coverage 等信号计算是否进入 evidence-gap 路径。fileciteturn24file6
- `supervisor` 会在连续低信号轮次后提前结束研究。fileciteturn25file8

### 2.4 当前 benchmark 结构

当前 benchmark 已形成闭环：真实运行产物进入 `benchmark_evaluator.py`，再由 `benchmark_suite.py` 按 manifest 聚合、输出 summary / markdown / compare。fileciteturn24file2turn24file1

当前评分维度为：

- `process_correctness`
- `research_effectiveness`
- `report_reliability`
- `deliverability`
- `stability_latency`

并叠加 hard-fail 机制。fileciteturn26file1turn26file8

当前 manifest 中已有 B / C / D 类样本，其中 C 类为“信息缺口降级失败反例”，D 类为流程前段故障反例。fileciteturn24file5turn24file3

---

## 3. 假设与未验证前提

以下内容不是已确认事实，而是为了让设计闭合而采用的**最合理假设**：

### 3.1 设计假设

1. 现阶段不修改对外 API 形态，仍以现有主图为核心。
2. 现阶段不重写 supervisor / researcher 子图的业务目标，只调整其输入合同和停止条件。
3. 现阶段不引入新的外部基础设施（数据库、异步任务系统、消息队列、CI 平台）。
4. 现阶段不替换现有 benchmark 体系，而是在其基础上增量扩展。
5. 用户真正关心的是“高概率拿到一份可信、完整、可继续使用的研究报告”，不是追求所有任务都走最复杂流程。

### 3.2 未验证前提

1. 当前线上真实任务分布中，开放式任务占比、平均时长、失败率没有日志样本外的全量统计。
2. 当前 `structured_findings_generation` 的实际收益（对最终报告质量提升多少）没有独立节点级 benchmark。
3. 当前 `final_report_generation` 各子阶段耗时占比没有现成 profiling 数据。
4. 当前 trace 埋点虽然存在，但是否在所有实际运行入口中稳定贯通，仍未完全验证。benchmark baseline 中多个 trace 指标仍为 0。fileciteturn26file6

这些未验证前提会影响优化优先级，但不影响本次最小方案的正确性。

---

## 4. 原始需求解释

基于用户原始需求，本次规格采用以下解释：

> 在保持现有 Deep Research 主图和 benchmark 体系的基础上，重构系统，使其更适合通用开放式研究任务；核心目标不是增加更多保护分支，而是在有限预算内更稳定地完成研究、生成高质量报告，并且每一项改动都能被 benchmark 和测试验证。

由此推出的设计边界：

- **不新增与目标无关的业务路径**。
- **不把“失败时的降级”扩展成复杂产品逻辑**。
- **只保留为保证闭合所必需的输入约束、状态检查、边界保护**。
- **优先选择最小完整方案，而不是补丁堆叠方案**。

---

## 5. 需求链路检查

### 5.1 输入

输入仍为用户消息 `messages`，必要时通过 `clarify_with_user` 做澄清；只有在存在关键歧义时才中断，否则直接进入研究简报生成。当前实现已经满足这一点：允许澄清，但在不需要时会继续写 brief。fileciteturn23file1

### 5.2 处理流程

当前流程为：

1. 生成 `research_brief`
2. supervisor 分解与调度
3. researcher 子图产出 notes / evidence facts
4. evidence 综合
5. structured findings
6. final report

当前问题不是流程缺节点，而是：

- “什么时候停止研究并进入交付”没有独立决策层。
- `structured_findings` 与 `final_report` 的输入合同不够强。
- `final_report_generation` 承担了过多职责。fileciteturn25file5turn24file6

### 5.3 状态变化

当前 state 在 brief、evidence、report 之间已经传递关键数据，但缺少：

- 当前运行目标（继续深挖 / 准备交付）
- 当前交付模式（标准报告 / 受限证据报告）
- 当前报告合同（允许写什么、不允许写什么）
- 报告校验结果

这会导致节点内部能“自保”，但系统全局不能“自收敛”。fileciteturn25file7

### 5.4 输出

输出仍是一份 `final_report`。对本次规格来说，输出要求是：

1. 报告必须可交付。
2. 报告必须尽量 grounded。
3. 当证据不足时，应收缩为诚实、边界清晰的报告，而不是报错或继续扩写。

当前代码已有 evidence-gap 文本构造能力，说明这个输出方向与现有系统一致。fileciteturn22file2turn22file6

### 5.5 上下游影响

- 上游：不改外部调用方式，不改用户输入协议。
- 下游：必须兼容现有 `benchmark_evaluator.py`、`benchmark_suite.py`、`benchmark_manifest.json` 的运行方式。fileciteturn24file1turn24file5

结论：

**最小正确方案不是增加更多分支，而是把“何时停止研究、何时进入交付、交付是否合格”这三件事从隐式逻辑升级成显式合同。**

---

## 6. 设计目标

本次重构只追求 4 个目标：

1. **提高完成率**：减少跑不完、超时、重复生成、空转循环。
2. **保持可信度**：不放松 topic drift / schema mismatch / 无引用强断言等 hard fail。
3. **提高交付稳定性**：即使证据不足，也更稳定地产出边界清晰的报告。
4. **保持可验证性**：所有改动都能由单测、子图测试、benchmark compare 验证。

非目标：

- 不引入新的业务场景分支。
- 不增加复杂的多层降级树。
- 不把 benchmark 变成 LLM-as-a-judge 系统。fileciteturn26file8turn24file0

---

## 7. 最小完整架构方案

### 7.1 总体原则

保留现有主图结构，只做**一个主图级新增节点**和**一个内部职责拆分**：

1. 在 `structured_findings_generation` 与 `final_report_generation` 之间新增 `delivery_decision` 节点。
2. 将 `final_report_generation` 内部拆成 `planner -> writer -> verifier` 三阶段函数，但暂不增加三个主图节点。

这样做的原因：

- 主图变化最小。
- 可以保留现有 evidence / structured findings / report 资产。
- 能显式解决“何时停止深挖、转入交付”和“报告是否能交付”两个关键问题。

### 7.2 新主图

新主图为：

`clarify_with_user -> write_research_brief -> research_supervisor -> evidence_synthesis -> structured_findings_generation -> delivery_decision -> final_report_generation`

仅新增 `delivery_decision` 一个主图节点。

### 7.3 为什么不是更多节点

不新增 planner、writer、verifier 三个主图节点的原因：

- 当前 `final_report_generation` 已经具备 report contract、section evidence packs、fallback 等能力。fileciteturn25file5turn24file6
- 如果现在再把主图拆成多个节点，会显著增加 state 复杂度与边界处理成本。
- 从原始需求看，当前最重要的是稳定交付，不是把架构层级做得更细。

因此本次采用**主图最小变更 + 节点内部结构化重构**。

---

## 8. 详细设计

### 8.1 `delivery_decision` 节点

#### 目标

在进入 final report 前，显式判断当前任务是否应：

- 继续按标准长报告交付；或
- 按受限证据报告交付。

本次规格只保留两种模式：

- `standard_report`
- `bounded_report`

**不再引入更多 mode**，避免偏离最小完整方案。

#### 输入

从 state 读取：

- `research_brief`
- `evidence_facts`
- `evidence_clusters`
- `coverage_matrix`
- `evidence_summary`
- `structured_findings`
- `source_registry`
- `notes`
- `raw_notes`

#### 处理逻辑

`delivery_decision` 只做两件事：

1. 计算是否有能力支撑标准长报告。
2. 产出一份最小 `report_contract`。

判定逻辑优先复用现有系统已有信号：

- `citation_candidates`
- `fact_sources`
- `coverage_ratio`
- `body_reference_count`
- `search_failure_hits`
- `section_evidence_packs` 可构建性

这些信号当前已在 final report 和 benchmark 中出现。fileciteturn24file6turn26file4

#### 判定规则

若满足以下任一条件，进入 `bounded_report`：

- 可引用来源数为 0
- fact source 数 <= 1
- 明显存在搜索失败信号，且 coverage 无法支撑标准报告
- structured findings 只来自 heuristic seed，且 evidence facts 很薄

否则进入 `standard_report`。

#### 输出

向 state 写入：

- `delivery_mode`
- `report_contract`
- `delivery_decision_notes`

#### `report_contract` 结构

```json
{
  "mode": "standard_report | bounded_report",
  "must_have_references": true,
  "allowed_claim_strength": "standard | bounded",
  "must_cover": ["scope", "findings", "uncertainties", "references"],
  "forbidden": ["unsupported_strong_claim"],
  "reason": "..."
}
```

---

### 8.2 `final_report_generation` 内部重构

#### 目标

保持对外还是一个节点，但内部拆成三个阶段：

1. `plan_report`
2. `write_report`
3. `verify_report`

#### 原因

当前 `final_report_generation` 内部已经在做：

- source registry 清洗与排序
- citation registry 构建
- section evidence pack 构建
- prompt token budget 压缩
- evidence gap 判断
- fallback 文本拼装

说明它实际上已经是“计划 + 写作 + 修补”的混合体。fileciteturn25file5turn24file6

本次不把它拆成更多主图节点，但必须拆成内部明确阶段，便于测试。

#### 8.2.1 `plan_report`

职责：

- 生成 `section_evidence_packs`
- 生成最终章节结构
- 根据 `report_contract` 选择 `standard_report` 或 `bounded_report` 模板

要求：

- 不直接生成正文
- 必须输出结构化 plan

输出：

```json
{
  "sections": [...],
  "section_evidence_packs": {...},
  "report_outline": [...],
  "mode": "standard_report | bounded_report"
}
```

#### 8.2.2 `write_report`

职责：

- 按 `report_plan` 生成正文
- 保留现有 grounded fallback section body 能力

要求：

- `standard_report`：允许较完整论证
- `bounded_report`：只能写已披露事实、边界、不确定性、后续验证路径

现有 `build_evidence_gap_report` 与 `build_grounded_fallback_section_body` 可以复用，但必须以 `report_contract` 约束输出。fileciteturn22file2turn22file6

#### 8.2.3 `verify_report`

职责：

- 用规则校验报告是否满足交付要求
- 决定是否返回，或在节点内部做一次有限 repair

只保留一次 repair，不设计多轮 repair 流程。

校验项：

- 是否有 references section
- 正文引用数是否达到最低要求
- 是否包含 internal marker
- `bounded_report` 是否仍写出了 unsupported strong claims

这些规则直接复用 benchmark evaluator 的已有逻辑与 hard-fail 信号。fileciteturn26file1turn26file8

#### 内部 repair 策略

只允许一次、局部的 deterministic repair：

- 补 references section
- 清理 internal marker
- 当正文过强且证据不足时，替换为 bounded wording

禁止：

- 再次整篇重写
- 再开新的研究循环
- 再次进入复杂重试树

原因：这三种策略会显著损害完成率，且不符合本次“最小正确方案”目标。

---

### 8.3 `structured_findings_generation` 调整

#### 当前问题

当前节点有 facts 就尝试一次完整 LLM findings；没有 facts 才直接启发式回退。fileciteturn24file9

#### 目标

减少这个节点对完成率的影响，但不增加新的业务路径。

#### 方案

仅增加一个轻量策略：

- 若 `evidence_facts` 数量、`coverage_matrix` 规模或 token 预算低于阈值，则直接输出 heuristic + compact merge，不调用完整 findings 生成。

这不是新 mode，而只是**节点内部的执行短路**。

#### 输出要求

`structured_findings` 仍然保留当前字段兼容，但新增结构化字段写入 state：

- `structured_findings_payload`
- `structured_findings_origin` (`llm` / `heuristic`)

---

### 8.4 `research_supervisor` / `researcher` 只做必要调整

本次不重做 supervisor / researcher 业务逻辑，只做与交付稳定性直接相关的最小改动。

#### 8.4.1 supervisor

保留当前低信号提前终止机制。fileciteturn25file8

新增要求：

- 每次 `ConductResearch` dispatch 必须记录结构化 dispatch 结果：
  - `accepted`
  - `blocked`
  - `reason`

这用于 benchmark 与调试，不改变业务路径。

#### 8.4.2 researcher

保留当前低信号 handoff，不新增更多研究循环分支。

新增要求：

- researcher 输出统一产物包：

```json
{
  "compressed_research": "...",
  "raw_notes": [...],
  "evidence_facts": [...],
  "signal_snapshot": {
    "url_count": 0,
    "evidence_fact_count": 0,
    "low_signal": true
  }
}
```

当前已有 `observation_signal_snapshot()`，因此这是收口而不是新功能。fileciteturn25file9

---

## 9. State 变更规范

### 9.1 必须新增字段

在 `AgentState` 中新增以下字段：

```python
class AgentState(TypedDict, total=False):
    delivery_mode: Literal["standard_report", "bounded_report"]
    delivery_decision_notes: List[str]
    report_contract: Dict[str, Any]
    report_plan: Dict[str, Any]
    structured_findings_payload: Dict[str, Any]
    structured_findings_origin: str
    report_verification: Dict[str, Any]
```

### 9.2 字段语义

- `delivery_mode`: 当前交付目标
- `delivery_decision_notes`: 为什么进入该模式
- `report_contract`: 对最终报告的最小约束
- `report_plan`: final report 的结构化计划
- `structured_findings_payload`: 可程序消费的 findings
- `structured_findings_origin`: 区分 heuristic / llm
- `report_verification`: 最终校验结果

### 9.3 不修改字段

以下字段继续保留，不改语义：

- `research_brief`
- `evidence_facts`
- `evidence_clusters`
- `coverage_matrix`
- `final_report`
- `source_registry`

原因：这些字段已被现有 evidence、report、benchmark 使用。fileciteturn25file7turn24file4turn25file5

---

## 10. 配置项规范

本次只允许增加最少配置项：

```python
class Configuration:
    delivery_decision_min_fact_sources: int = 2
    delivery_decision_min_references: int = 2
    delivery_decision_max_search_failure_hits: int = 2
    structured_findings_skip_threshold: int = 6
    final_report_single_repair: bool = True
```

不新增复杂的 mode matrix，不新增产品级 feature flags。

---

## 11. 功能细节与验收标准

### 11.1 `delivery_decision`

#### 功能

- 在 final report 前做一次交付模式判定。

#### 验收

- 对 B 类样本，默认进入 `standard_report`。
- 对当前 `0316-5` 这类零 coverage 样本，必须进入 `bounded_report`。fileciteturn26file7
- 节点输出必须可写入 state 并被 final report 使用。

### 11.2 `final_report_generation`

#### 功能

- 生成 `report_plan`
- 生成 `final_report`
- 生成 `report_verification`

#### 验收

- 生成结果必须有 references section。
- 不允许 internal marker。
- 若为 `bounded_report`，不得写出 unsupported strong claims。

### 11.3 `structured_findings_generation`

#### 功能

- 在低价值情况下跳过完整 findings 调用。

#### 验收

- facts 为空时，直接输出 heuristic payload。
- facts 很薄时，允许 short-circuit，不算失败。
- benchmark 中 `stability_latency` 不下降。

### 11.4 `supervisor` / `researcher`

#### 功能

- 只增加结构化 trace / dispatch 结果。

#### 验收

- `benchmark_evaluator.py` 能读取更多可观测信号。
- 不改变现有主要研究行为。

---

## 12. 测试方案

本次测试分四层，全部围绕“最小完整方案”设计。

### 12.1 单元测试

#### 目标

验证纯函数与规则函数。

#### 新增测试文件

- `tests/test_delivery_decision.py`
- `tests/test_report_verifier.py`
- `tests/test_structured_findings_policy.py`

#### 覆盖内容

1. `delivery_decision` 规则：
   - 高引用 / 高 coverage -> `standard_report`
   - 0 引用 / 低 source -> `bounded_report`
2. `report_verifier`：
   - 缺 references -> fail
   - internal marker -> fail
   - bounded report 写强断言 -> fail
3. `structured_findings_policy`：
   - facts 少时 short-circuit
   - facts 多时允许 LLM path

### 12.2 节点合同测试

#### 目标

验证节点输入输出 contract。

#### 新增测试

- `test_delivery_decision_contract`
- `test_final_report_generation_contract`
- `test_structured_findings_contract`

#### 断言

- 新 state 字段一定存在
- 缺少必要字段时节点行为明确
- 节点不隐式吞掉关键错误

### 12.3 子图行为测试

#### 目标

验证 supervisor / researcher / report 内部协作。

#### 新增测试

- `test_low_signal_supervisor_ends_into_bounded_report`
- `test_researcher_low_signal_still_yields_deliverable_report`
- `test_report_single_repair_only`

### 12.4 E2E / benchmark 回归测试

#### 目标

验证真实任务级行为。

#### 要求

- 继续保留现有 suite compare 机制。fileciteturn24file1turn24file8
- 每次改动必须跑 manifest 全集。
- compare 输出必须成为 PR 合并前必看项。

---

## 13. Benchmark 扩展方案

### 13.1 保留现有框架

不重写 evaluator / suite，保留：

- 真实日志 + 真实报告评测
- 五维评分
- hard-fail
- baseline compare

这是当前系统最稳定的质量坐标系，不应推倒重来。fileciteturn26file2turn26file8

### 13.2 manifest 扩展

在 `benchmark_manifest.json` 的 task schema 中新增字段：

```json
{
  "expected_delivery_mode": "standard_report | bounded_report",
  "expected_completion": true,
  "max_elapsed_minutes": 30
}
```

### 13.3 evaluator 扩展

在 `BenchmarkResult.key_metrics` 中新增：

- `delivery_mode`
- `completion_without_error`
- `report_repair_count`
- `structured_findings_origin`

### 13.4 必须新增的样本

当前 manifest 已有 B / C / D 样本，但 C 类只有“降级失败反例”。fileciteturn24file5turn24file3

本次必须新增两类正向样本：

#### C+：正确受限交付样本

目标：

- 证据不足
- 但最终报告诚实、边界清晰、references 完整
- 非 hard fail

#### B+：标准交付样本

目标：

- 证据中等
- 能在较短时间内稳定生成标准报告
- 验证本次改动没有把正常任务都收缩成 bounded report

### 13.5 compare 通过标准

本次重构的 compare 通过条件：

1. B 类基线样本不得新增 hard fail。
2. `0316-5` 必须从失败长文转为 `bounded_report`，且移除：
   - `zero_coverage_without_gap_mode`
   - `missing_references_section`
   - `empty_references`
3. `average_total_score` 不得下降。
4. `stability_latency` 平均分不得下降。
5. 新增 C+ 样本必须 expectation_met=true。

---

## 14. 开发顺序

### Phase 1：状态与决策层

修改文件：

- `state.py`
- `graph.py`
- `deep_researcher.py`

任务：

1. 新增 state 字段
2. 新增 `delivery_decision` 节点
3. 将主图接入该节点

交付标准：

- 图可运行
- 老路径不崩
- 新字段进入 state

### Phase 2：final report 内部重构

修改文件：

- `deep_researcher.py`
- `report_generation_utils.py`

任务：

1. 拆出 `plan_report`
2. 拆出 `verify_report`
3. 保留原 writer 主体
4. 实现单次 repair

交付标准：

- `final_report_generation` 外部接口不变
- 内部阶段可单测

### Phase 3：structured findings 轻量策略

修改文件：

- `deep_researcher.py`
- `structured_findings_utils.py`
- `configuration.py`

任务：

1. 新增 short-circuit 策略
2. 写入 findings origin

交付标准：

- facts 少时不再强跑完整 LLM findings

### Phase 4：benchmark 与测试补齐

修改文件：

- `benchmark_evaluator.py`
- `benchmark_manifest.json`
- `benchmark_suite.py`
- `tests/*`

任务：

1. 新增 delivery mode 指标
2. 增加 C+ / B+ 样本
3. 增加 compare 门禁说明

交付标准：

- suite 能跑通
- compare 可读
- 新样本 expectation 生效

---

## 15. 逐文件开发要求

### 15.1 `graph.py`

- 新增节点 `delivery_decision`
- 在 `structured_findings_generation` 与 `final_report_generation` 之间插入该节点
- 不修改其他节点顺序。fileciteturn23file0

### 15.2 `state.py`

- 新增第 9 节中的 state 字段
- 不删除现有字段。fileciteturn25file7

### 15.3 `deep_researcher.py`

- 新增 `delivery_decision()`
- 改写 `structured_findings_generation()`，支持 short-circuit
- 改写 `final_report_generation()` 内部结构：plan -> write -> verify
- 仍保留现有 evidence-gap 构建能力，但纳入 `bounded_report` 统一合同。fileciteturn24file6turn25file5

### 15.4 `report_generation_utils.py`

- 保留 `build_evidence_gap_report()`
- 保留 `build_grounded_fallback_section_body()`
- 新增 `verify_report_contract()` 与 `repair_report_deterministically()`
- 不新增复杂的多轮 repair 逻辑。fileciteturn22file2turn22file6

### 15.5 `structured_findings_utils.py`

- 增加 heuristic payload 输出格式规范
- 确保可写入 `structured_findings_payload`

### 15.6 `benchmark_evaluator.py`

- 增加 delivery mode、completion、repair count 采集
- 保留现有五维分数和 hard-fail，不改其核心定义。fileciteturn26file1turn26file4

### 15.7 `benchmark_manifest.json`

- 给所有任务补 `expected_delivery_mode`
- 新增 C+ / B+ 样本。fileciteturn24file5

### 15.8 `benchmark_suite.py`

- compare 输出增加 delivery mode diff
- 其他聚合逻辑不改。fileciteturn24file1turn24file8

---

## 16. 风险与边界

### 16.1 已知风险

1. `delivery_decision` 阈值可能初期不稳定，需要用 baseline 迭代。
2. `structured_findings` short-circuit 可能导致部分 rich-evidence 任务信息密度下降。
3. `final_report_generation` 内部拆分后，若单测不充分，可能引入引用回归。

### 16.2 控制方式

1. 只保留两种 delivery mode，避免复杂 mode matrix。
2. 所有阈值通过 benchmark compare 调整，不凭主观感受修改。fileciteturn26file2turn24file0
3. 所有新逻辑都必须有单测和至少一个 benchmark 任务覆盖。

---

## 17. 完成定义（Definition of Done）

以下条件全部满足，才视为本规格完成：

1. 主图新增 `delivery_decision` 并成功运行。
2. `AgentState` 新字段接入完成。
3. `final_report_generation` 内部完成 plan / write / verify 拆分。
4. `structured_findings_generation` 支持 short-circuit。
5. 新增单元测试、合同测试、子图测试全部通过。
6. benchmark suite 全量通过。
7. compare 满足第 13.5 节的 5 条标准。
8. 文档与代码一致，没有引入本规格之外的新业务路径。

---

## 18. 本规格刻意不做的事

以下内容明确不在本次范围内：

1. 不重做 supervisor / researcher 子图架构。
2. 不增加更多 delivery mode。
3. 不把 planner / writer / verifier 拆成独立主图节点。
4. 不引入数据库、任务队列、异步 worker。
5. 不将 benchmark 改造成 LLM-as-a-judge。
6. 不扩展新的业务场景（如行业专用分支、企业专用工作流）。

原因：这些内容虽然可能未来有价值，但对当前原始需求来说不是最小完整方案。

---

## 19. 给 Codex 的实现约束

Codex 在实现时必须遵守：

1. 优先在现有文件上增量修改，不新建大规模平行模块。
2. 所有新字段、新函数、新节点必须有测试。
3. 不允许为了通过个别样本而硬编码 task-specific 逻辑。
4. 不允许删除现有 benchmark hard-fail 规则来“提高分数”。
5. 不允许新增本 spec 未定义的复杂 fallback / mode / 分支。
6. 若实现中发现关键歧义，必须先记录为 `ASSUMPTION:` 注释并保持最小实现，不得自行扩展业务目标。

