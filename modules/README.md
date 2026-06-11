# modules

`modules/` 放 LangGraph 主流程中的领域节点和 Agent 子图。这里的文件负责“研究过程本身”，不负责 FastAPI 路由或 Harness API。

## 文件职责

| 文件 | 职责 |
| --- | --- |
| `supervisor_module.py` | 监督器子图：拆任务、topic guard、派发研究员 |
| `researcher_module.py` | 研究员子图装配和主循环节点 |
| `researcher_loop.py` | 研究员主循环预算、raw notes、重试、搜索观察 trace 与工具输出截断 helper |
| `researcher_planning.py` | 研究员主题子问题和查询变体规划 helper |
| `researcher_prompting.py` | 研究员主 prompt、completion gate、模型配置和工具绑定模型装配 |
| `researcher_response.py` | 研究员模型响应的文本工具调用解析、LLM 抽取 fallback 和 invalid_tool_calls 恢复 |
| `researcher_routing.py` | 研究员模型超时、no-tool-calls、完成态、低信号压缩、继续循环、review 早退/通过/软失败/失败委托/fallback 通过/fallback 失败/异常兜底、修复预算耗尽等路由决策 helper |
| `researcher_tools.py` | 研究员工具过滤、工具提示块、安全执行 |
| `researcher_review.py` | 研究质量 review schema、审查 prompt/上下文构造、模型配置、fallback 解析、来源/维度/价值评分和失败路由 helper |
| `researcher_compression.py` | 研究结果压缩、局部 evidence 抽取、map-reduce 合并 |
| `researcher_trace.py` | 研究员 trace 上下文和 `TRACE_RESEARCHER` / `TRACE_TOOL_CALL` 输出 |
| `research_plan_module.py` | 将 brief 转成结构化研究计划 |
| `evidence_module.py` | 提取事实、聚类、覆盖矩阵、证据摘要 |
| `source_quality_module.py` | 对来源的权威性、时效性、相关性、独立性和偏见风险评分 |
| `conflict_resolution_module.py` | 识别冲突证据并输出 preferred source / uncertainty |
| `claim_grounding_module.py` | 计算最终报告 claim 与 evidence 的锚定指标 |

## 主流程位置

当前主图顺序以 `core/graph.py` 为准：

```text
write_research_brief
  -> build_research_plan
  -> research_supervisor
  -> evidence_synthesis
  -> source_quality_scoring
  -> conflict_resolution
  -> structured_findings_generation
  -> delivery_decision
  -> final_report_generation
  -> claim_grounding_check
```

## 改动提醒

- 改 supervisor/researcher 时，同步看 trace 输出，因为 Harness 依赖 `TRACE_RESEARCHER`、`TRACE_TOOL_CALL`、`TRACE_SUPERVISOR_DISPATCH`。
- 改 topic guard 时，优先跑 supervisor 和 benchmark evaluator 相关测试。
- 改 evidence 或 source quality 时，检查 final report 的引用和 coverage 指标是否受影响。
