# 后端架构速读

本文是当前后端代码的阅读入口。目标是帮助先看懂系统边界，再进入具体文件。

## 一句话定位

本项目是一个 LangGraph 驱动的 Deep Research 后端服务：FastAPI 接收研究任务，LangGraph 编排多代理研究流程，Harness 负责 trace、eval、judge 和后续自进化闭环。

## 当前主链路

```mermaid
flowchart TD
    A["POST /api/v1/research"] --> B["FastAPI 后台任务"]
    B --> C["compile_graph()"]
    C --> D["clarify_with_user"]
    D --> E["write_research_brief"]
    E --> F["build_research_plan"]
    F --> G["research_supervisor"]
    G --> H["evidence_synthesis"]
    H --> I["source_quality_scoring"]
    I --> J["conflict_resolution"]
    J --> K["structured_findings_generation"]
    K --> L["delivery_decision"]
    L --> M["final_report_generation"]
    M --> N["claim_grounding_check"]
    N --> O["artifact / webhook / task registry"]
```

## 分层心智模型

| 层级 | 主要文件 | 负责什么 |
| --- | --- | --- |
| API 层 | `main_fastapi.py`, `api/*` | FastAPI 应用装配、请求模型、后台任务、Harness API、任务查询、Studio 静态入口 |
| 图编排层 | `core/graph.py` | 构建唯一 LangGraph 主图，注册节点和边 |
| 主流程节点层 | `pipeline/*` | `pipeline/` 实现澄清、brief、结构化发现、交付决策、最终报告节点 |
| Agent 层 | `modules/supervisor_module.py`, `modules/researcher_module.py`, `modules/researcher_loop.py`, `modules/researcher_planning.py`, `modules/researcher_prompting.py`, `modules/researcher_response.py`, `modules/researcher_routing.py`, `modules/researcher_tools.py`, `modules/researcher_review.py`, `modules/researcher_compression.py` | 监督器拆任务；研究员主循环、loop helper、topic planning、主 prompt/模型装配、响应解析/恢复、路由决策、工具执行、复查 prompt/模型装配/质量指标、压缩结果分层实现 |
| 质量节点层 | `modules/research_plan_module.py`, `modules/source_quality_module.py`, `modules/evidence_module.py`, `modules/conflict_resolution_module.py`, `modules/claim_grounding_module.py` | 研究计划、来源质量、证据综合、冲突处理、claim 锚定 |
| 报告层 | `report/*`, `report_generation_utils.py`, `structured_findings_utils.py` | 报告合同、章节写作、引用校验、结构化发现；旧根文件保留兼容导入 |
| Harness 层 | `harness/*`, `benchmark_evaluator.py`, `benchmark_suite.py` | 批量运行、trace 标准化、eval、judge、proposal、patch 安全规则 |
| 公共层 | `core/state.py`, `core/configuration.py`, `core/*_utils.py`, `core/*_clients.py`, `core/context_manager.py`, `core/task_artifacts.py`, `core/tool_registry.py` | 状态、配置、模型/搜索/MCP 工具、上下文、任务产物 |

## 推荐阅读顺序

1. `main_fastapi.py` 和 `api/`
   看外部 API 如何装配、后台任务怎么触发 LangGraph，以及任务结果怎么落盘。

2. `core/graph.py`
   看当前真实主图节点顺序。这个文件最短，是理解流程的锚点。

3. `pipeline/`
   看主流程节点实现：`brief.py`、`findings.py`、`delivery.py`、`final_report.py`。旧 `deep_researcher.py` 兼容入口已移除，避免形成第二个流程入口。

4. `modules/supervisor_module.py`
   看监督器如何把研究 brief 拆成多个研究员任务。

5. `modules/researcher_module.py` 和 `modules/researcher_*`
   先看 `researcher_module.py` 的子图装配和主循环，再按需要进入 `researcher_loop.py`、`researcher_planning.py`、`researcher_tools.py`、`researcher_review.py`、`researcher_compression.py`、`researcher_trace.py`。

6. `modules/evidence_module.py`
   看 raw notes 如何变成事实、聚类、覆盖矩阵和证据摘要。

7. `report/` 和 `report_generation_utils.py`
   新代码优先看 `report/contract.py`、`report/citations.py`、`report/sections.py`、`report/verification.py`、`report/rendering.py`；旧 `report_generation_utils.py` 只做兼容导入。

8. `harness/run_manager.py` 和 `harness/evolution_loop.py`
   看如何从 dataset 批量跑真实流程并生成 eval 产物。

## 运行入口

后端服务：

```bash
uv run python main_fastapi.py
```

指定监听地址：

```bash
HOST=0.0.0.0 PORT=5000 uv run python main_fastapi.py
```

Harness 单轮：

```bash
uv run python -m harness.evolution_loop run-once \
  --dataset evals/datasets/smoke_5.jsonl \
  --config configs/baseline.yaml
```

常用质量检查：

```bash
uv run python scripts/quality_runner.py tests
```

## 输出目录

| 目录 | 内容 |
| --- | --- |
| `logs/` | 服务日志和调试日志 |
| `research_outputs/` | 研究报告输出 |
| `task_runs/` | API 任务注册表和单任务产物 |
| `traces/runs/` | Harness run trace 和执行产物 |
| `evals/reports/` | Harness eval JSON、summary 和 judge 结果 |

## 当前代码组织问题

代码能跑，但阅读负担主要来自几个超大文件：

| 文件 | 大致行数 | 问题 |
| --- | ---: | --- |
| `pipeline/final_report.py` | 约 1282 | 最终报告节点仍偏大；planning、budget、contract generation、prompting、section generation prompting、prompt fields、text、sections、section attempt planning、sources、source context、section packet、evidence pack、section body grounding/enrichment、fallback、fallback output、fallback update、deterministic fallback orchestration、success/failure update、postprocess、persistence、guardrails、coverage grounding、coverage repair orchestration、length repair orchestration、finalization/verification handoff、token retry orchestration、writer helper、parallel orchestration、repair prompt、repair parsing、repair application、single repair normalization、length repair normalization、length repair decision 已下沉到 `pipeline/final_report_*.py` / `report/contract.py` |
| `core/utils.py` | 约 165 | 旧兼容聚合入口；token、shared helper、模型调用、搜索工具、MCP、工具协议、工具聚合和 evidence extraction guard 已下沉到 `core/token_utils.py`、`core/shared_utils.py`、`core/model_clients.py`、`core/search_clients.py`、`core/mcp_clients.py`、`core/tool_protocol.py`、`core/tool_registry.py`、`evidence/extraction_guards.py` |
| `modules/researcher_module.py` | 约 834 | 研究员主循环仍偏大；trace、loop helper、topic planning、主 prompt/模型装配、响应解析/恢复、模型超时/no-tool-calls/完成态/低信号压缩/继续循环/review 早退/通过/软失败/失败委托/fallback pass/fail/error/修复预算路由、工具过滤/执行、review prompt/上下文构造/质量指标/模型装配/fallback 解析、review helper、compression 已下沉到 `modules/researcher_trace.py`、`modules/researcher_loop.py`、`modules/researcher_planning.py`、`modules/researcher_prompting.py`、`modules/researcher_response.py`、`modules/researcher_routing.py`、`modules/researcher_tools.py`、`modules/researcher_review.py`、`modules/researcher_compression.py` |
| `report/generation_utils.py` | 约 70 | 兼容聚合层；真实实现已下沉到 `report/contract.py`、`report/citations.py`、`report/sections.py`、`report/verification.py`、`report/rendering.py` |
| `modules/evidence_module.py` | 约 330 | 证据综合主节点保留状态读取、事实抽取循环和最终 Command 拼装；覆盖率/来源统计、事实评分/筛选、启发式 coverage、证据摘要/分批、fact extraction 纯 helper、fact extraction guard、fact extraction LLM 编排、source registry、reduce payload、fast synthesis、reduce/coverage orchestration、scoring/digest、reduce/fast fallback 主路径、状态摘要更新、模型装配和 chunk 调度已下沉到 `evidence/coverage.py`、`evidence/facts.py`、`evidence/clusters.py`、`evidence/synthesis.py`、`evidence/extraction.py`、`evidence/extraction_guards.py`、`evidence/fact_extraction.py`、`evidence/source_registry.py`、`evidence/reduce_payloads.py`、`evidence/fast_synthesis.py`、`evidence/reduce_orchestration.py`、`evidence/scoring.py`、`evidence/reduce_runner.py`、`evidence/state_updates.py`、`evidence/model_setup.py`、`evidence/chunk_planning.py` |

## 近期整理原则

1. 先文档化边界，再移动文件。
2. 优先拆 API、报告工具、搜索工具这类依赖方向清晰的模块。
3. 每次迁移保留兼容导入，避免一次性改断测试和线上入口。
4. `openspec/` 只作为历史目录，不作为当前改造计划来源。
5. 不恢复 AutoBots、financial scene 或财务工具特化流程。

## 建议的下一步重构顺序

1. 继续收敛 `api/`
   请求模型、主要路由、root/health/studio 路由已经迁入 `api/` 包，`main_fastapi.py` 保留为启动装配入口。

2. 收敛 report 包调用
   报告实现已从 `report/generation_utils.py` 下沉到 `report/contract.py`、`report/citations.py`、`report/sections.py`、`report/verification.py`、`report/rendering.py`；后续只保留旧入口作测试和外部兼容。

3. 继续拆 `core/utils.py`
   `core/token_utils.py`、`core/shared_utils.py`、`core/model_clients.py`、`core/search_clients.py`、`core/mcp_clients.py`、`core/tool_protocol.py`、`core/tool_registry.py`、`evidence/extraction_guards.py` 已承载真实实现并完成主要调用方迁移；后续可继续收敛 `core/utils.py` 的日志初始化和历史 re-export。

4. 拆 `modules/researcher_module.py`
   `modules/researcher_trace.py`、`modules/researcher_loop.py`、`modules/researcher_planning.py`、`modules/researcher_prompting.py`、`modules/researcher_response.py`、`modules/researcher_routing.py`、`modules/researcher_tools.py`、`modules/researcher_review.py`、`modules/researcher_compression.py` 已抽出 trace、loop helper、topic planning、主 prompt/模型装配、响应解析/恢复、模型超时/no-tool-calls/完成态/低信号压缩/继续循环/review 早退/通过/软失败/失败委托/fallback pass/fail/error/修复预算路由、工具执行、review prompt/上下文构造/质量指标/模型装配/fallback 解析、review helper 和压缩节点；后续继续拆 researcher 节点内部其他 handoff 路由编排。

5. 拆 Harness API 与 CLI
   API 层只负责请求响应，`harness/` 继续负责领域逻辑。

6. 继续拆 `pipeline/final_report.py`
   当前已完成从旧 `deep_researcher.py` 迁出，并已抽出 planning / budget / contract generation / prompting / section generation prompting / prompt fields / text / sections / section attempt planning / sources / source context / section packet / evidence pack / section body grounding-enrichment / fallback / fallback output / fallback update / deterministic fallback orchestration / success/failure update / postprocess / persistence / guardrails / coverage grounding / coverage repair orchestration / length repair orchestration / finalization-verification handoff / token retry orchestration / writer helper / parallel orchestration / repair prompt / repair parsing / repair application / single repair normalization / length repair normalization / length repair decision；后续继续压缩主节点写作循环内的 section writer 内联 helper。
