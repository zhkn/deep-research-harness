# 后端文件职责地图

本文按“打开项目时应该先看什么”组织，不按字母顺序组织。

## 第一入口

| 文件 | 职责 | 什么时候看 |
| --- | --- | --- |
| `main_fastapi.py`, `api/` | FastAPI 应用装配、`/api/v1/research`、Harness API、任务查询、Studio 静态资源 | 想知道服务对外暴露了什么 |
| `core/graph.py` | 当前真实 LangGraph 主图节点注册和边顺序 | 想确认主流程顺序 |
| `pipeline/` | 主图节点实现，负责 brief、findings、delivery、final report | 想理解一次研究任务内部怎么推进 |

## API 与任务产物

| 文件 | 职责 | 备注 |
| --- | --- | --- |
| `api/schemas.py` | 请求/响应模型 | `main_fastapi.py` 不再内联定义 API schema |
| `api/research_routes.py` | 研究任务提交、后台任务、webhook | `/api/v1/research` |
| `api/harness_routes.py` | Harness run/eval/proposal API | `/api/v1/harness/*` |
| `api/task_routes.py` | 研究任务 registry/report 查询 | `/api/v1/tasks/*` |
| `api/service_routes.py` | root、health、Studio index 和静态资源挂载 | `/`, `/health`, `/studio` |
| `main_fastapi.py` | FastAPI app 装配和 graph 编译 | 保留为启动入口 |
| `core/task_artifacts.py` | 任务 registry、report、state、summary 等产物读写 | API 和后台任务共享 |
| `core/local_runtime_defaults.py` | 本地运行时默认环境变量 | CLI / FastAPI 启动前加载 |

## LangGraph 状态与配置

| 文件 | 职责 | 备注 |
| --- | --- | --- |
| `core/state.py` | `AgentState`、`SupervisorState`、`ResearcherState`、结构化输出模型 | 所有节点共享状态合同 |
| `core/configuration.py` | 模型、搜索、证据、报告、预算、输出目录等配置 | 不传配置时默认值从这里来 |
| `core/context_manager.py` | 上下文压缩和消息预算管理 | 研究员和报告生成会间接依赖 |
| `core/model_clients.py` | 模型调用、模型元数据、API key 选择 | 已承载真实实现，`core/utils.py` 保留兼容导入 |
| `core/search_clients.py` | Tavily/JDCloud 搜索、URL 校验、网页摘要、search tool 选择 | 已承载真实搜索实现 |
| `core/mcp_clients.py` | MCP token exchange、认证包装、工具加载 | 已承载真实实现，`core/utils.py` 保留兼容导入 |
| `core/tool_protocol.py` | 工具调用文本解析、参数修复、think_tool、native websearch 标记判断 | 已承载真实实现，研究员/监督器直接依赖 |
| `core/tool_registry.py` | `get_all_tools` 工具聚合入口 | 装配 ResearchComplete、think_tool、search 和 MCP 工具 |
| `core/token_utils.py` | token 计数、截断和分块 | 已承载真实实现 |
| `core/shared_utils.py` | 小型通用 helper | 已承载真实实现 |

## 主流程节点

| 文件 | 节点/函数 | 职责 |
| --- | --- | --- |
| `pipeline/brief.py` | `clarify_with_user` | 可选澄清 |
| `pipeline/brief.py` | `write_research_brief` | 把用户问题固化为研究 brief |
| `modules/research_plan_module.py` | `build_research_plan` | 生成结构化研究计划 |
| `modules/supervisor_module.py` | `supervisor_subgraph` | 监督器拆分任务并调度研究员 |
| `modules/evidence_module.py` | `evidence_synthesis` | 从研究员结果提取事实、聚类、覆盖矩阵 |
| `modules/source_quality_module.py` | `source_quality_scoring` | 给来源打 authority/freshness/relevance/independence/bias 分 |
| `modules/conflict_resolution_module.py` | `conflict_resolution` | 识别冲突证据并给出 preferred source / uncertainty |
| `pipeline/findings.py` | `structured_findings_generation` | 生成结构化发现 |
| `pipeline/delivery.py` | `delivery_decision` | 决定标准报告或边界报告 |
| `pipeline/final_report.py` | `final_report_generation` | 写最终报告和执行报告校验 |
| `pipeline/final_report_planning.py` | `build_report_blueprint` | 最终报告蓝图 |
| `pipeline/final_report_budget.py` | `extract_token_limits` / `compute_safety_tokens` | token 限制解析和安全预算 |
| `pipeline/final_report_token_retry.py` | `handle_token_limit_retry` | token 超限后的 retry 状态、prompt budget 和 findings 截断编排 |
| `pipeline/final_report_contract.py` | `generate_report_contract_with_plan` | 报告契约生成、fallback 契约、契约校验和 report_plan 构造 |
| `pipeline/final_report_prompting.py` | prompt helpers | 整稿 prompt 构造、章节生成 prompt 构造、prompt 上下文构建和 findings 截断 |
| `pipeline/final_report_prompt_fields.py` | prompt field helpers | prompt 字段裁剪和预算压缩 |
| `pipeline/final_report_text.py` | text cleanup helpers | 正文清洗、章节补充合并、伪引用清理 |
| `pipeline/final_report_sections.py` | section helpers | 章节列表、章节引用阈值、章节尝试计划、章节 fallback |
| `pipeline/final_report_sources.py` | source/citation helpers | 来源 registry 清理、来源上下文准备、引用编号、section evidence pack |
| `pipeline/final_report_section_packets.py` | section packet helpers | 章节 cluster packet 构建、排序和选择 |
| `pipeline/final_report_evidence_pack.py` | local evidence pack helper | 章节本地 evidence pack 构建和 prompt 上下文包装 |
| `pipeline/final_report_section_enrichment.py` | section body grounding/enrichment helper | 章节正文清洗、引用补齐和弱锚定 fallback |
| `pipeline/final_report_fallback.py` | fallback helpers | 确定性报告构造、确定性报告 wrapper、终端章节 fallback、fallback 输出定稿、fallback update 状态装配和 deterministic fallback orchestration |
| `pipeline/final_report_state.py` | state update helpers | 成功/失败报告返回状态装配 |
| `pipeline/final_report_persistence.py` | `save_final_report_locally` | 最终报告本地落盘 |
| `pipeline/final_report_guardrails.py` | `build_structured_findings_guardrails` | 结构化发现 guardrails |
| `pipeline/final_report_grounding.py` | `ensure_sources_in_report` / `compute_coverage` / `measure_report_grounding` / `apply_report_grounding` / `build_cluster_grounding_supplements` / `build_section_reference_supplements` | 来源覆盖、证据锚定度量、coverage grounding 补齐和章节引用补齐 |
| `pipeline/final_report_verification.py` | `verify_report_output` / `verify_current_report_output` / `run_report_verification_repairs` | 报告校验 payload、当前上下文 wrapper、rewrite 标记和校验后修复编排 |
| `pipeline/final_report_writer.py` | `call_report_writer` | 报告写作模型调用适配 |
| `pipeline/final_report_orchestration.py` | `generate_parallel_report_from_contract` | 分章并行写作调度、章节失败 fallback 拼装 |
| `pipeline/final_report_coverage_repair.py` | `apply_grounding_and_maybe_repair` | coverage grounding 应用和整稿证据修复编排 |
| `pipeline/final_report_length_repair.py` | `apply_length_repairs` | 章节预算补写和增量扩写编排 |
| `pipeline/final_report_repair.py` | `build_section_budget_repair_prompt` / `build_incremental_expansion_prompt` / `build_global_length_repair_prompt` / `run_section_budget_repair` / `run_incremental_expansion` / `run_global_length_repair` / `run_monolithic_report_repair` / `parse_section_supplements` / `apply_section_supplements_to_report_body` / `prepare_length_repair_output` / `prepare_single_repair_output` / `should_accept_length_repair` | 定稿补写/增量扩写/整稿长度修复/整稿证据修复 prompt 构造、模型调用编排、章节补充解析过滤、正文回填、修复输出规范化和接受判断 |
| `pipeline/final_report_handoff.py` | `finalize_and_verify_report` | 定稿、格式化、校验后修复和 URL 统计交接 |
| `pipeline/final_report_postprocess.py` | `resolve_report_length_policy` / `apply_reference_supplements_to_report` | 报告长度/扩写策略解析和章节引用补齐后处理 |
| `pipeline/final_report_finalization.py` | `finalize_report_for_verification` | 定稿清洗、无效引用处理、参考资料补齐和引用统计 |
| `modules/claim_grounding_module.py` | `claim_grounding_check` | 校验关键 claim 是否被 evidence 支撑 |

## Agent 子图

| 文件 | 职责 | 备注 |
| --- | --- | --- |
| `modules/supervisor_module.py` | 监督器 prompt、topic guard、派发 ConductResearch 工具调用 | 负责“研究什么、派给谁” |
| `modules/researcher_module.py` | 研究员子图装配和主循环节点 | 负责“怎么查、查到什么”的主控入口 |
| `modules/researcher_loop.py` | context budget、raw notes、无工具调用重试、搜索观察 trace、工具输出截断 | 研究员 main loop helper 边界 |
| `modules/researcher_planning.py` | 子问题计划、查询变体提示 | 研究员 topic planning 边界 |
| `modules/researcher_prompting.py` | 主 prompt、completion gate、模型配置和工具绑定模型装配 | 研究员 prompt/model 装配边界 |
| `modules/researcher_response.py` | 文本工具调用解析、LLM 抽取 fallback、invalid_tool_calls 恢复 | 研究员响应修复边界 |
| `modules/researcher_routing.py` | 模型超时交给 review、no-tool-calls 重试/交给 review、ResearchComplete/最大迭代交给 review、低信号搜索交给 compression、工具执行后继续 researcher、review 禁用/次数耗尽/通过交给 compression、review 软失败回 researcher、review fail 委托失败处理、fallback pass/fail/error 路由、修复预算耗尽交给 compression 的路由决策 | 研究员路由 helper 边界 |
| `modules/researcher_tools.py` | 工具过滤、工具提示块、安全执行 | 研究员工具执行边界 |
| `modules/researcher_review.py` | review schema、审查 prompt/上下文构造、模型配置、fallback 解析、来源/维度/价值评分、失败路由 helper | 研究质量复查边界 |
| `modules/researcher_compression.py` | 压缩节点、局部 evidence 抽取、map-reduce 合并 | 研究结果交接边界 |
| `modules/researcher_trace.py` | 研究员 trace 上下文、researcher/tool trace 输出、tool trace status | Harness trace 依赖 |
| `researcher_loop_utils.py` | URL/域名抽取、低信号判断、搜索摘要、timeout handoff | 研究员循环的纯函数工具 |
| `research_brief_utils.py` | brief fallback、scope expansion 检测、anchor terms | 防止研究主题漂移 |

## 证据与报告

| 文件 | 职责 | 备注 |
| --- | --- | --- |
| `modules/evidence_module.py` | 状态读取、事实抽取循环、最终 Command 拼装 | 证据综合主节点；覆盖率/来源统计、事实评分/筛选、启发式 coverage、摘要/分批、fact extraction、source registry、reduce payload、fast synthesis、reduce/coverage orchestration、scoring/digest、reduce/fast fallback 主路径、状态摘要更新、模型装配和 chunk 调度已下沉到 `evidence/` |
| `evidence/coverage.py` | 覆盖率、来源去重、URL 规范化、引用链接格式化 | `modules/evidence_module.py` 保留兼容导入 |
| `evidence/facts.py` | 事实质量评分、边界信号识别、事实去重与筛选 | `modules/evidence_module.py` 保留兼容导入 |
| `evidence/clusters.py` | 默认 coverage sections、启发式 cluster-to-section coverage | `modules/evidence_module.py` 保留兼容导入 |
| `evidence/synthesis.py` | 快速证据摘要、reduce 输入分批 | `modules/evidence_module.py` 保留兼容导入 |
| `evidence/extraction.py` | 事实抽取文本分块、代表性 chunk 采样、fallback 响应解析、fact 去重 | `modules/evidence_module.py` 保留兼容导入 |
| `evidence/fact_extraction.py` | 事实抽取 LLM 调用、fallback 解析、降级分块重试 | `modules/evidence_module.py` 保留兼容导入 |
| `evidence/source_registry.py` | 从 facts/notes 构建和合并来源注册表 | `modules/evidence_module.py` 保留兼容导入 |
| `evidence/reduce_payloads.py` | reduce prompt 的 fact payload、列表分批、去重和 cluster 摘要 | `modules/evidence_module.py` 保留兼容导入 |
| `evidence/fast_synthesis.py` | 极速模式下的启发式章节分配、聚类、coverage 和摘要生成 | `modules/evidence_module.py` 保留兼容导入 |
| `evidence/reduce_orchestration.py` | 摘要合并、coverage section 提取、coverage matrix 生成的 LLM 编排 helper | `modules/evidence_module.py` 保留兼容导入 |
| `evidence/scoring.py` | fact scoring payload、digest facts 选择、evidence digest、质量摘要 | `modules/evidence_module.py` 保留兼容导入 |
| `evidence/reduce_runner.py` | LLM reduce 与 fast synthesis fallback 选择、覆盖矩阵最低章节补齐 | `modules/evidence_module.py` 保留兼容导入 |
| `evidence/state_updates.py` | evidence execution summary 指标构造 | `modules/evidence_module.py` 保留兼容导入 |
| `evidence/model_setup.py` | evidence fact/reduce 模型实例、token 限制、超时预算装配 | `modules/evidence_module.py` 保留兼容导入 |
| `evidence/chunk_planning.py` | raw_notes/notes 选择、事实抽取分块和采样计划 | `modules/evidence_module.py` 保留兼容导入 |
| `evidence/extraction_guards.py` | fact extraction 输入清洗、chunk/fact 预算和截断 JSON 数组恢复 | `core/utils.py` 保留兼容导入 |
| `structured_findings_utils.py` | 结构化发现 packet、fallback findings、payload 合并 | final report 前的中间表达 |
| `pipeline/final_report.py` | 最终报告节点编排 | 仍偏大，planning/budget/contract generation/prompting/section generation prompting/prompt fields/text/sections/section attempt planning/sources/source context/section packet/evidence pack/section body grounding-enrichment/fallback/fallback output/fallback update/deterministic fallback orchestration/success-failure update/postprocess/persistence/guardrails/coverage grounding/coverage repair orchestration/length repair orchestration/finalization-verification handoff/token retry orchestration/writer helper/parallel orchestration/repair prompt/repair parsing/repair application/single repair normalization/length repair normalization/length repair decision 已拆到 `pipeline/final_report_*.py` / `report/contract.py` |
| `report/generation_utils.py` | 报告兼容聚合层 | 旧根文件 `report_generation_utils.py` 只做兼容导入 |
| `report/contract.py` | 报告合同、交付模式、monolithic repair 判定 helper | 已承载真实实现 |
| `report/citations.py` | 引用和 reference helper | 已承载真实实现 |
| `report/sections.py` | 章节和 fallback section helper | 已承载真实实现 |
| `report/verification.py` | 报告校验 helper | 已承载真实实现 |
| `report/rendering.py` | 报告渲染 helper | 已承载真实实现 |
| `prompts/templates.py` | supervisor/researcher/evidence/report 等 prompt 模板 | prompt contract 相关测试依赖 |

## Harness 与评测

| 文件 | 职责 | 备注 |
| --- | --- | --- |
| `harness/schemas.py` | Harness 标准 schema | trace/eval/run 的数据合同 |
| `harness/run_manager.py` | 加载 dataset、运行 graph、写 run artifacts | Stage 1 主入口 |
| `harness/trace_collector.py` | 将日志 trace 转成 `trace.jsonl` | 读取 `TRACE_*` 日志 |
| `harness/eval_runner.py` | 调用 benchmark evaluator，写 eval JSON/summary | Harness eval 适配层 |
| `harness/evolution_loop.py` | `python -m harness.evolution_loop run-once` CLI | 人工触发一次闭环 |
| `harness/judge_runner.py` | LLM-as-Judge 诊断结构 | 当前是规则化初版 |
| `harness/improvement_planner.py` | 从诊断生成小 proposal | Stage 3 proposal 入口 |
| `harness/approval_gate.py` | proposal approve/reject | 未审批不得 apply patch |
| `harness/code_evolver.py` | patch 生成、安全规则、验证命令、保留/回滚决策 | 默认只生成 patch，不自动 merge |
| `harness/cost_meter.py` | token/model/耗时等成本记录 | 成本观测 |
| `harness/budget_controller.py` | 简单预算控制 | 后续可扩展 |
| `benchmark_evaluator.py` | 日志和报告评分器 | 旧 benchmark 与 Harness eval 都会复用 |
| `benchmark_suite.py` | benchmark suite 运行与比较 | 本地回归评测入口 |

## 配置、数据和输出

| 路径 | 职责 |
| --- | --- |
| `configs/` | Harness 和运行时 YAML 配置 |
| `evals/datasets/` | Harness eval dataset |
| `evals/reports/` | eval JSON、summary、judge 输出 |
| `traces/runs/` | 每次 Harness run 的 trace 和中间产物 |
| `task_runs/` | API 任务 registry 和按任务保存的产物 |
| `research_outputs/` | 最终研究报告输出 |
| `logs/` | 服务日志和 debug 日志 |

## 当前暂不作为主线阅读的目录

| 路径 | 说明 |
| --- | --- |
| `frontend/` | Studio 前端，不是后端主流程 |
| `openspec/` | 历史目录，当前改造不再以 OpenSpec 为准 |
| `spec.md`, `spec_v2.md`, `file_breakdown.md` | 历史设计/拆分材料，可参考但不是当前唯一事实来源 |

## 最大文件和拆分建议

| 优先级 | 文件 | 建议拆分方向 |
| --- | --- | --- |
| P0 | `main_fastapi.py` | 已拆出 `api/schemas.py`, `api/research_routes.py`, `api/harness_routes.py`, `api/task_routes.py`, `api/service_routes.py`；保留启动装配和 graph 编译 |
| P1 | `report/generation_utils.py` | 已拆完真实实现，保留兼容聚合层 |
| P1 | `core/utils.py` | `core/token_utils.py`、`core/shared_utils.py`、`core/model_clients.py`、`core/search_clients.py`、`core/mcp_clients.py`、`core/tool_protocol.py`、`core/tool_registry.py`、`evidence/extraction_guards.py` 已搬移实现；后续可继续收敛日志初始化和历史 re-export |
| P2 | `modules/researcher_module.py` | 已拆出 `modules/researcher_trace.py`、`modules/researcher_loop.py`、`modules/researcher_planning.py`、`modules/researcher_prompting.py`、`modules/researcher_response.py`、`modules/researcher_routing.py`、`modules/researcher_tools.py`、`modules/researcher_review.py`、`modules/researcher_compression.py`；主 prompt/模型装配、响应解析/恢复、模型超时/no-tool-calls/完成态/低信号压缩/继续循环/review 早退/通过/软失败/失败委托/fallback pass/fail/error/修复预算路由和 review prompt/上下文构造/模型配置/fallback 解析已迁出，后续继续拆 researcher 节点内部其他 handoff 路由编排 |
| P2 | 旧 `deep_researcher.py` | 已拆出 `pipeline/brief.py`, `pipeline/findings.py`, `pipeline/delivery.py`, `pipeline/final_report.py`；兼容入口已删除，`core/graph.py` 是唯一主流程编排入口 |
| P3 | `modules/evidence_module.py` | 已抽出 `evidence/coverage.py`, `evidence/facts.py`, `evidence/clusters.py`, `evidence/synthesis.py`, `evidence/extraction.py`, `evidence/extraction_guards.py`, `evidence/fact_extraction.py`, `evidence/source_registry.py`, `evidence/reduce_payloads.py`, `evidence/fast_synthesis.py`, `evidence/reduce_orchestration.py`, `evidence/scoring.py`, `evidence/reduce_runner.py`, `evidence/state_updates.py`, `evidence/model_setup.py`, `evidence/chunk_planning.py`；后续优先转向 `pipeline/final_report.py` 或 `modules/researcher_module.py` |

## 改文件时的安全边界

1. 改主图节点顺序时，先看 `tests/test_graph_topology.py`。
2. 改配置字段时，先看 `tests/test_configuration_defaults.py`。
3. 改报告合同或引用规则时，先看 `tests/test_report_*` 和 `tests/test_benchmark_evaluator.py`。
4. 改研究员/监督器 topic guard 时，先看 `tests/test_supervisor_guards.py` 和 `tests/test_research_brief_fallback.py`。
5. 改 Harness 输出时，先看 `tests/test_harness_stage1.py` 和 `tests/test_harness_stage2_stage3.py`。
