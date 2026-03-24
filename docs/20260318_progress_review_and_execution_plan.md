# 2026-03-18 进度复盘与后续执行计划

## 1. 文档目的

本文件用于在当前分支上固化三类信息，方便后续持续追踪：

1. 已经完成了什么。
2. 明确还没有完成什么。
3. 下一步应该按什么顺序继续做。

本文件不是一份泛泛的总结，而是面向后续工程推进的工作台账。它与以下文档配套使用：

- `spec_v2.md`
- `file_breakdown.md`
- `docs/20260317_benchmark_and_evaluation_framework.md`
- `docs/20260317_benchmark_driven_refactor_priorities.md`

---

## 2. 当前分支目标

当前分支的目标没有变化，仍然是：

1. 保持项目面向通用开放式 Deep Research。
2. 优先保证研究流程能稳定跑通并交付可用报告，而不是依赖大量重试、超时和复杂降级。
3. 所有改动必须能被 benchmark 和测试框架观测、验证。

这意味着当前工作的评价标准不是“某个节点更复杂了”，而是：

- 完成率有没有提升；
- 报告是否更可信、更可交付；
- 日志是否足够解释系统为什么这样运行；
- benchmark 是否能把这些变化稳定量化出来。

---

## 3. 已完成事项

## 3.1 Benchmark 与测试框架

已经完成并稳定落地：

- benchmark 评分器：`benchmark_evaluator.py`
- benchmark suite：`benchmark_suite.py`
- manifest 与 baseline：
  - `benchmark_manifest.json`
  - `benchmark_baseline_20260317.json`
- benchmark 技术文档：
  - `docs/20260317_benchmark_and_evaluation_framework.md`
  - `docs/20260317_agent_benchmark_and_test_framework_article.md`
  - `docs/20260317_benchmark_driven_refactor_priorities.md`

当前 benchmark 已覆盖：

- 流程正确性
- 研究有效性
- 报告可靠性
- 可交付性
- 稳定性与时长
- hard-fail 判定
- 并行 researcher trace 重建
- baseline 对比

当前 benchmark 已不只是“给分”，还可以明确回答：

- 主题是否漂移；
- 是否发生了伪 tool-call；
- 是否存在孤立 tool trace；
- 是否出现了章节锚定失败；
- 是否进入 evidence-gap；
- 搜索结果 trace 是否存在；
- 搜索结果后续是否进入了 researcher 分析链。

## 3.2 主流程结构化重构

已经完成的主流程结构调整包括：

- 在主图中引入 `delivery_decision`
- 强化 `structured_findings` 的输入/输出合同
- 将 `final_report_generation` 结构化为 contract/plan、write、verify 的内部职责
- 为 `delivery_mode`、`delivery_decision_reason`、`report_contract`、`report_verification`、`structured_findings_origin`、`signal_snapshot` 等字段补齐 state/config 合同

已完成的相关文件包括：

- `core/state.py`
- `core/configuration.py`
- `deep_researcher.py`
- `structured_findings_utils.py`
- `report_generation_utils.py`
- `modules/evidence_module.py`
- `prompts/templates.py`

## 3.3 Supervisor / Researcher 守门与 trace

已经做完并验证的部分：

- supervisor brief 对齐与 topic drift guard
- `ConductResearch` 参数归一化
- 并行 researcher trace 补齐 `task_id`
- 低信号 researcher 提前止损，避免无意义空转
- researcher / tool-call trace 可在共享日志中重建单 researcher 链路

已完成的相关文件包括：

- `modules/supervisor_module.py`
- `modules/researcher_module.py`
- `researcher_loop_utils.py`

## 3.4 2026-03-18 本轮新增修复

本轮新完成的重点修复有 4 项：

### A. 修复 `compress_research` 的 Python 3.9 兼容性崩溃

问题：

- `logs/0318/1.log` 中 researcher 在进入 `compress_research` 时统一报：
  `unsupported operand type(s) for |: 'type' and 'type'`

根因：

- `modules/researcher_module.py` 中局部函数返回注解使用了 `dict[str, int | bool]`
- 当前运行环境是 Python 3.9，局部注解在函数执行时求值，导致直接报错

处理：

- 将该注解改为 Python 3.9 安全写法

结果：

- researcher 在压缩阶段不再因注解而崩溃
- 本地端到端自跑已确认 `compress_start -> compress_end` 正常出现

### B. 补齐 search/web_search 的结果可观测性

问题：

- 之前日志只能看到：
  - tool call start
  - tool call finish
  - result length
- 看不到搜索到底拿到了哪些源，也看不到 researcher 如何基于搜索结果做下一步判断

处理：

- 在 `researcher_loop_utils.py` 增加搜索结果摘要抽取：
  - `domains`
  - `titles_preview`
  - `result_preview`
  - `url_count`
  - `source_count`
  - `query_count`
  - `low_signal`
- 在 `modules/researcher_module.py` 中补充：
  - `TRACE_TOOL_CALL finish` 带完整搜索摘要
  - `TRACE_RESEARCHER phase=search_observation_assessment`

结果：

- 现在日志能回答：
  - 搜索结果里有没有 URL
  - 大致命中了哪些域名/标题
  - researcher 最终是继续、审查还是压缩

### C. 把“provider 无结果”和“内部过滤过严”区分开

问题：

- 之前看到 `No valid search results found` 时，无法知道是：
  - 搜索 provider 本身没有返回候选；
  - 还是内部相关性过滤把结果清空了

处理：

- 在 `core/utils.py` 中增加逐 query 的候选统计日志：
  - `raw_hits`
  - `filtered_hits`
  - `fallback_used`
- 同时加入低置信小样本回退，避免有弱相关候选时直接变成绝对空结果

结果：

- 现在日志可以直接区分搜索失败类型
- benchmark 也能读取这些统计

### D. benchmark 接入新的搜索链路指标

处理：

- 在 `benchmark_evaluator.py` 中新增：
  - `search_result_trace_count`
  - `search_result_url_total`
  - `search_low_signal_result_count`
  - `search_analysis_trace_count`
  - `search_candidate_log_count`
  - `search_candidate_raw_hits_total`
  - `search_candidate_filtered_hits_total`
  - `search_candidate_zero_raw_count`
  - `search_candidate_fallback_count`

结果：

- benchmark 不再只能看“有没有搜索调用”
- 现在还能看“候选有没有回来、过滤后剩多少、是否发生回退、researcher 如何消化结果”

## 3.5 已完成验证

本轮结束时，针对本次新增改动的本地验证结果为：

- `py_compile` 通过
- 定向回归通过：`31 passed`

覆盖测试文件包括：

- `tests/test_utils_helpers.py`
- `tests/test_researcher_loop_guards.py`
- `tests/test_benchmark_evaluator.py`

---

## 4. 未完成事项

## 4.1 仍未闭环的主问题

### 4.1.1 Search provider 原始召回仍然偏低

在 2026-03-18 本地自跑任务中，已经明确观察到大量日志为：

- `搜索查询统计 - 成功: 3, 失败: 0`
- `raw_hits=0 filtered_hits=0 fallback_used=False`

这说明当前很多失败已不再是“内部过滤误杀”，而是 provider 响应里本来就没有候选结果。

这类问题当前只是“看得见了”，还没有从系统层面解决。

### 4.1.2 researcher 仍可能产出“无工具支撑的长文”

本地自跑中，`market` researcher 仍出现过：

- 没有新的 tool call
- 直接产出一大段结构完整、数值密集、看起来像真报告的正文
- review 还可能给出通过

这会把“证据不足”伪装成“内容完整”，是当前最危险的可靠性问题之一。

### 4.1.3 supervisor 第二轮以后仍然偏重

虽然前段守门比之前稳定，但 supervisor 在复杂任务上仍然容易：

- 反思太长
- 二轮 prompt 过重
- 一旦研究结果回灌过多，就接近超时风险

这说明 supervisor 的 token 预算与结果摘要策略还不够收敛。

### 4.1.4 ConductResearch 拦截阈值仍有误伤

本地自跑任务中，至少出现过一次：

- 合理的企业/机构列表类子任务
- 被 `topic drift` guard 误判为失配而拦截

这说明当前的对齐规则仍然偏硬，缺少“同主题不同切面”的容忍度。

## 4.2 仍未完成的文档规划项

按 `file_breakdown.md` 对照，以下内容仍未完全做完：

- 更完整的正向 benchmark 样本补充
- report verifier 对“无来源长文”的更强拦截
- supervisor 结果摘要与 token 压缩优化
- evidence-rich run 的章节锚定与 citation coverage 提升

---

## 5. 2026-03-18 日志与端到端结论

## 5.1 对 `logs/0318/1.log` 的结论

`0318/1` 当时之所以“几乎没办法正常生成报告”，主要不是因为 final report 节点独立坏掉，而是以下连锁：

1. researcher 已经进入低信号压缩路径；
2. `compress_research` 因 Python 3.9 类型注解崩溃；
3. 多个 researcher 结果都变成 error；
4. supervisor 只能提前收口；
5. final report 只能走一个很短的 evidence-gap 报告。

也就是说，`0318/1` 的第一层主故障已经修掉了。

## 5.2 本轮自跑端到端的结论

本轮我自己起服务并发起了真实 `/api/v1/research` 请求，验证了两件事：

### 已验证成立

- `compress_research` 不再因类型注解崩溃
- 日志中已经能看到搜索结果摘要与 researcher 分析决策
- 日志中已经能看到 `raw_hits / filtered_hits / fallback_used`

### 新暴露出来的真实现状

- 部分 query 的 `raw_hits` 直接为 0
- 这说明当前很多失败并不是内部过滤造成的
- 另一条 researcher 链路仍可能在无工具新证据的情况下生成长文，这会形成“像真的，但证据链不硬”的风险

---

## 6. 下一步执行计划

后续不再散点修，按以下顺序推进。

## P0：先解决“无工具支撑长文仍可能通过 review”

目标：

- 只要 researcher 长文没有新增工具证据、没有 URL、没有 citation-like signal，就不能轻易被当成“高质量研究内容”

建议动作：

- 在 `review_research` 前加入更强的 unsupported synthesis guard
- 对“长文但 source_count=0 / url_count=0 / evidence_fact_count=0”的结果显式降级
- benchmark 新增相应 hard-fail 或 notes

## P1：收紧 supervisor 二轮及以后 token 预算

目标：

- supervisor 不再因为回灌内容过重而走向超时或超长思考

建议动作：

- 对 researcher 回传结果做更强摘要
- 限制 supervisor 反思长度
- 优先保留结构化摘要而不是全文拼接

## P2：放宽 ConductResearch 的“同主题不同切面”容忍度

目标：

- 防止合理子任务被误伤

建议动作：

- topic overlap 规则增加“同一 brief 下的不同 question slot”识别
- 将企业清单、风险、瓶颈、开放项等切面视为同主题子域，而不是漂移

## P3：继续提升搜索层可恢复性

目标：

- 当 provider 有弱相关结果时，不要过早打成绝对空结果
- 当 provider 原始 `raw_hits=0` 时，能快速被识别并通过 benchmark 量化

建议动作：

- 持续观察 `search_candidate_*` 指标
- 根据真实日志数据再调整过滤阈值和 fallback 策略
- 不做针对某个行业的特化逻辑，保持通用性

---

## 7. 建议的工作方式

后续建议每完成一轮较大改动，都按以下顺序更新：

1. 更新本文件的“已完成事项 / 未完成事项 / 下一步计划”
2. 跑定向测试
3. 至少自跑一次端到端
4. 用 benchmark 记录本轮新增的可观测信号

这样后面继续推进时，不需要再回翻长对话或零散日志才能知道当前状态。

---

## 8. 当前结论

截至 2026-03-18，本分支已经完成了：

- benchmark 与测试框架的闭环建设
- 主流程关键合同与 delivery decision 的落地
- 并行 researcher trace 的可重建
- 搜索结果链路的结构化可观测性
- `0318/1` 中压缩阶段硬崩溃的修复

但还没有完成：

- 对“无证据长文”的严格可靠性收口
- supervisor 后段的稳定瘦身
- 对 provider 原始零召回场景的系统级恢复能力

因此，当前状态可以定义为：

**已经从“不可观测、难定位、容易硬崩”进入“可观测、可追踪、可继续收敛”的阶段，但离稳定高质量交付仍有明确距离。**
