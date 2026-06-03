# Deep Research Self-Evolving Harness 实施计划

> 目标：把 `deep-research-harness` 从 Deep Research 流程项目升级为一个具备自动运行、自动采集 Trace、自动评测、LLM-as-Judge 诊断、人工审批、自动代码进化、回归验证能力的自进化 Agent Harness。

## 0. 当前共识

### 项目定位

项目不再只是 Deep Research demo，而是：

**Deep Research Self-Evolving Harness**

它包含两部分：

1. Deep Research Core：负责完成高质量研究任务。
2. Self-Evolving Harness：负责自动运行、观测、评测、诊断、提出改进、审批、代码进化和回归验证。

### 总体原则

- 不先做完整 Harness，也不裸改 Deep Research。
- 先做最小诊断 Harness，让失败可见。
- 再优化 Deep Research 核心质量。
- 最后产品化 Harness，并形成自进化闭环。
- LLM 可以给建议和生成 patch，但不能无验证地直接修改主分支。
- 所有自动进化必须经过人工审批、测试和回归 eval。

---

## 1. 三阶段路线

### 阶段 1：最小诊断 Harness

目标：自动执行 Deep Research，自动收集 trace/log/artifact，自动评测，生成 baseline 报告。

#### 核心交付

```text
harness/
  schemas.py
  run_manager.py
  trace_collector.py
  eval_runner.py
  storage.py

evals/
  datasets/
    smoke_10.jsonl
    core_30.jsonl
  rubrics/
    deep_research_quality.md
    citation_grounding.md
    source_quality.md
  reports/

traces/
  runs/

docs/
  failure_taxonomy.md
  eval_methodology.md
```

#### 必须具备

- 批量运行 eval dataset。
- 每个任务生成 run_id。
- 每个 run 记录 trace.jsonl。
- 保存 final_report、final_state、execution_summary、logs。
- 自动执行规则评分。
- 输出 baseline eval report。

#### TraceEvent 设计

```python
class TraceEvent(BaseModel):
    run_id: str
    task_id: str
    ts: datetime
    stage: str
    event_type: Literal[
        "node_start",
        "node_end",
        "llm_call",
        "tool_call",
        "tool_result",
        "state_snapshot",
        "error",
        "metric",
    ]
    agent: str | None = None
    input: Any = None
    output: Any = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
```

#### 验收命令

```bash
python -m harness.evolution_loop run-once \
  --dataset evals/datasets/smoke_10.jsonl \
  --config configs/baseline.yaml
```

#### 验收产物

```text
traces/runs/{run_id}/trace.jsonl
traces/runs/{run_id}/final_report.md
traces/runs/{run_id}/final_state.json
evals/reports/{run_id}.eval.json
evals/reports/{run_id}.summary.md
```

---

### 阶段 2：Deep Research 核心质量优化

目标：用阶段 1 的 trace/eval/judge 结果，针对 Deep Research 本体做可验证优化。

#### Deep Research Core 推荐链路

```text
clarify_with_user
→ write_research_brief
→ build_research_plan
→ research_supervisor
→ source_quality_scoring
→ evidence_synthesis
→ conflict_resolution
→ structured_findings_generation
→ delivery_decision
→ final_report_generation
→ report_verification
```

#### 新增模块

```text
modules/research_plan_module.py
modules/source_quality_module.py
modules/claim_grounding_module.py
modules/conflict_resolution_module.py
modules/report_verifier_module.py
```

#### 重点优化

1. Structured Research Plan
   - 固化研究意图、子问题、来源要求、成功标准、停止条件。
   - 降低任务分解随机性。

2. Source Quality Scoring
   - 对来源进行 authority、freshness、relevance、independence、bias risk 评分。
   - 降低低质量来源对最终报告的影响。

3. Evidence Table
   - 报告中的关键 claim 必须来自 evidence table。
   - 降低 hallucination 和 citation mismatch。

4. Conflict Resolver
   - 处理来源冲突。
   - 明确 preferred source、冲突原因、不确定性。

5. Report Verifier
   - 从格式检查升级为事实检查。
   - 检查引用支撑、关键维度覆盖、过期来源、未 grounding claim。

#### 阶段 2 验收指标

至少输出：

```text
baseline:
  overall_score
  citation_grounding
  source_quality
  coverage
  cost
  latency

+ structured_research_plan:
  eval diff

+ source_quality_scoring:
  eval diff

+ claim_grounding:
  eval diff

+ report_verifier:
  eval diff
```

每次优化只能改一个主要变量，必须产生 before/after eval diff。

---

### 阶段 3：自进化 Harness 产品化

目标：形成完整闭环：

```text
运行 → Trace/Log 收集 → Eval → LLM Judge → Proposal → 人工审批 → Code Patch → 测试 → 回归 Eval → 保留/回滚 → 下一轮
```

#### 新增模块

```text
harness/
  judge_runner.py
  improvement_planner.py
  approval_gate.py
  code_evolver.py
  evolution_loop.py

visualization/
  web/
    app/
    components/
    pages/
    services/
```

#### Self-Evolution 状态机

```text
IDLE
→ RUN_RESEARCH_BATCH
→ COLLECT_ARTIFACTS
→ RUN_EVAL
→ RUN_LLM_JUDGE
→ GENERATE_PROPOSAL
→ WAIT_APPROVAL
→ APPLY_PATCH
→ RUN_TESTS
→ RUN_REGRESSION_EVAL
→ DECIDE_KEEP_OR_ROLLBACK
→ NEXT_ROUND
```

#### 保留 patch 条件

- pytest 通过。
- smoke_10 不退化。
- core_30 overall_score 提升 >= 3%。
- citation_grounding 不下降。
- source_quality 不下降。
- 平均成本上涨不超过 25%。
- 平均耗时上涨不超过 30%。
- 未修改 secrets、环境变量、测试绕过逻辑。

---

## 2. 自进化闭环详细设计

### 2.1 Run Manager

职责：

- 读取 eval dataset。
- 创建 round_id、run_id。
- 批量执行 Deep Research。
- 管理运行状态。

输入：

```text
dataset_path
config_path
round_id
model_provider
max_concurrency
```

输出：

```text
run_ids
run_status
artifact_paths
```

---

### 2.2 Trace Collector

职责：

- 捕获 LangGraph 节点开始/结束。
- 捕获 LLM 调用。
- 捕获工具调用。
- 捕获 state snapshot。
- 捕获日志、错误、metric。

输出目录：

```text
traces/runs/{run_id}/
  trace.jsonl
  final_state.json
  final_report.md
  execution_summary.json
  logs.txt
```

---

### 2.3 Eval Runner

职责：

- 规则评分。
- LLM-as-Judge 评分。
- 汇总任务级、维度级、整体指标。
- 生成 regression diff。

评分维度：

```text
coverage
source_quality
citation_grounding
freshness
conflict_handling
factuality
usefulness
structure
cost
latency
```

失败分类：

```text
F1: query decomposition failure
F2: source quality failure
F3: source freshness failure
F4: missing key evidence
F5: irrelevant evidence
F6: citation mismatch
F7: contradiction not resolved
F8: hallucinated claim
F9: weak synthesis
F10: premature stop
```

---

### 2.4 LLM Judge

职责：

- 读取 trace、eval、final_report、failure taxonomy。
- 分析失败根因。
- 输出结构化诊断和改进建议。

约束：

- 只能基于 trace/eval/log 提建议。
- 必须标注 affected_files。
- 必须说明预期指标收益和风险。
- 每轮最多提出 1-3 个小改动。
- 不允许建议大范围重写。

输出示例：

```json
{
  "root_causes": [
    {
      "tag": "source_quality_failure",
      "evidence": "5/10 failed runs used low-authority sources",
      "affected_files": ["modules/researcher_module.py", "tools/search.py"],
      "confidence": 0.82
    }
  ],
  "improvement_proposals": [
    {
      "title": "Add source quality scoring before evidence synthesis",
      "target_files": ["modules/source_quality_module.py", "modules/evidence_module.py"],
      "expected_gain": {"source_quality": 0.12},
      "risk": "medium"
    }
  ]
}
```

---

### 2.5 Approval Gate

职责：

- 展示 proposal。
- 接受人工审批或拒绝。
- 记录审批约束。

CLI 第一版：

```bash
python -m harness.approval_gate list
python -m harness.approval_gate approve proposal_001
python -m harness.approval_gate reject proposal_001 --reason "scope too large"
```

Web 版：

- Proposal 列表。
- 风险等级。
- affected files。
- 预期指标收益。
- 审批 / 拒绝按钮。
- 审批约束输入框。

---

### 2.6 Code Evolver

职责：

- 基于 proposal 生成 patch。
- 创建 evolve branch。
- 应用 patch。
- 运行 tests。
- 运行 regression eval。
- 根据规则保留或回滚。

第一版：只生成 patch 文件，不自动 apply。

第二版：自动开分支、apply、test、eval、commit。

安全边界：

- 禁止修改 `.env`、secrets、credentials。
- 禁止删除 tests。
- 禁止绕过 eval/test。
- 单次修改文件数上限。
- 单次变更行数上限。
- 禁止自动 merge 到 main。

---

## 3. 可视化 / OpenDesign 开发计划

### 3.1 目标

项目不能强依赖 CLI。CLI 只作为开发者入口之一，主入口应升级为 Web 可视化控制台。

目标界面：

```text
Deep Research Harness Console
```

主要用户动作：

- 提交 research task。
- 启动 eval batch。
- 查看 run timeline。
- 查看 trace/log/artifact。
- 查看 eval report。
- 查看 LLM Judge 诊断。
- 审批 evolution proposal。
- 查看 patch diff。
- 启动 regression eval。
- 查看 keep/rollback 决策。

### 3.2 前端技术建议

```text
Next.js / React
TypeScript
Tailwind CSS
shadcn/ui
React Flow 或 Mermaid 渲染 agent graph
Monaco Editor 展示 prompt / patch / trace JSON
Recharts 展示指标趋势
SSE / WebSocket 展示实时运行状态
```

OpenDesign 用法：

- 用 OpenDesign 先生成页面设计稿和组件规范。
- 将设计结果固化为 `docs/design/`。
- 前端实现遵守设计稿，不临时拼界面。
- 每个页面都要有对应 screenshot 或 Storybook 示例。

建议目录：

```text
visualization/
  web/
    app/
      dashboard/
      runs/
      evals/
      proposals/
      patches/
      settings/
    components/
      RunTimeline.tsx
      TraceViewer.tsx
      EvalReportPanel.tsx
      ProposalReviewPanel.tsx
      PatchDiffViewer.tsx
      MetricTrendChart.tsx
      AgentGraphView.tsx
    services/
      api.ts
      websocket.ts
```

### 3.3 页面规划

#### Dashboard

展示：

- 最近 round。
- 总体 score 趋势。
- pass rate。
- citation grounding。
- source quality。
- 平均 cost / latency。
- 待审批 proposal。

#### Runs

展示：

- run 列表。
- task_id、status、score、耗时、成本。
- 一键查看 trace。

#### Run Detail

展示：

- Agent timeline。
- 每个 LangGraph node 的输入输出。
- LLM calls。
- tool calls。
- state snapshots。
- final report。

#### Eval Reports

展示：

- overall score。
- dimension scores。
- failure tags。
- before/after diff。
- regression trend。

#### Proposals

展示：

- LLM Judge 根因分析。
- 改进 proposal。
- affected files。
- 风险等级。
- 预期指标收益。
- 审批 / 拒绝。

#### Patch Review

展示：

- unified diff。
- 修改文件。
- 测试结果。
- regression eval 结果。
- keep/rollback 决策。

### 3.4 后端 API

```text
POST /api/v1/harness/runs
GET  /api/v1/harness/runs
GET  /api/v1/harness/runs/{run_id}
GET  /api/v1/harness/runs/{run_id}/trace
GET  /api/v1/harness/runs/{run_id}/artifacts

POST /api/v1/harness/evals/run
GET  /api/v1/harness/evals/reports
GET  /api/v1/harness/evals/reports/{report_id}

POST /api/v1/harness/evolution/rounds
GET  /api/v1/harness/evolution/rounds
GET  /api/v1/harness/evolution/rounds/{round_id}

GET  /api/v1/harness/proposals
GET  /api/v1/harness/proposals/{proposal_id}
POST /api/v1/harness/proposals/{proposal_id}/approve
POST /api/v1/harness/proposals/{proposal_id}/reject

GET  /api/v1/harness/patches/{patch_id}
POST /api/v1/harness/patches/{patch_id}/apply
POST /api/v1/harness/patches/{patch_id}/rollback
```

### 3.5 可视化验收标准

第一版 Web 控制台必须做到：

- 不通过 CLI 也能启动 run。
- 不通过 CLI 也能查看 trace。
- 不通过 CLI 也能查看 eval report。
- 不通过 CLI 也能审批 proposal。
- 不通过 CLI 也能查看 patch diff 和 regression result。

---

## 4. 是否类似模型训练过程

这个系统确实类似模型训练，但不是训练模型参数。

更准确地说：

```text
模型训练：
数据 → 模型前向 → loss/eval → optimizer → 更新参数 → 下一轮

Self-Evolving Harness：
任务集 → Agent 运行 → trace/eval → LLM Judge/规则判断 → 人工审批 + Code Evolver → 更新代码/Prompt/工具/流程 → 下一轮
```

对应关系：

| 模型训练 | 自进化 Harness |
|---|---|
| training dataset | eval dataset / research tasks |
| forward pass | run deep research |
| logits/output | final report / trace / artifacts |
| loss function | eval metrics / judge score |
| backprop | failure analysis / root cause diagnosis |
| optimizer | improvement planner / code evolver |
| parameter update | code / prompt / tool / workflow patch |
| validation set | regression eval dataset |
| early stopping | keep/rollback decision |
| human alignment | approval gate |

核心差异：

- 模型训练更新的是模型参数。
- 你的 Harness 更新的是代码、prompt、工具、流程和配置。
- 模型训练通常自动反向传播。
- 你的系统需要人工审批和工程验证。
- 模型训练的 loss 相对连续。
- Deep Research 的质量指标更离散、更主观，因此必须混合规则评分、LLM Judge 和人工 review。

更合适的名称：

```text
Agent System Optimization Loop
AgentOps CI/CD
Self-Evolving Agent Harness
LLM Application Training Loop
```


---

## 7. 成本控制层：LLM 调用与 Eval 预算

### 7.1 背景问题

Deep Research 一次任务可能触发几十到上百次 LLM API 调用，包括：

```text
任务澄清
研究规划
子问题拆解
网页内容摘要
证据抽取
来源评分
冲突消解
结构化发现
报告生成
报告验证
LLM-as-Judge 评测
改进建议生成
代码 patch 生成
```

因此，自进化 Harness 必须把 cost 作为一等指标，而不是只看 research quality。

### 7.2 成本治理原则

- 每个 run 必须记录 token、cache hit、模型、价格、耗时、tool call count。
- 每个 eval batch 必须有预算上限。
- 每个阶段必须有 hard budget 和 soft budget。
- Eval 默认分层执行，不允许每次都跑完整 core_30 / regression_100。
- LLM-as-Judge 默认只审失败样本、边界样本和抽样样本。
- Code evolution 默认只允许小 patch。
- 任何成本上涨超过阈值的 patch，即使质量提升，也必须进入人工复核。

### 7.3 新增模块

```text
harness/
  cost_meter.py
  budget_controller.py
  cache_manager.py
  eval_scheduler.py
```

### 7.4 CostMeter

职责：统一记录所有 LLM 调用和外部搜索调用成本。

建议记录字段：

```python
class CostRecord(BaseModel):
    run_id: str
    task_id: str | None = None
    stage: str
    provider: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    prompt_cache_hit_tokens: int = 0
    prompt_cache_miss_tokens: int = 0
    estimated_cost_usd: float = 0.0
    latency_ms: int = 0
    request_id: str | None = None
```

每次 LLM 调用结束后写入：

```text
traces/runs/{run_id}/cost.jsonl
```

### 7.5 BudgetController

职责：在运行前、运行中、运行后控制预算。

配置示例：

```yaml
budget:
  per_task_max_usd: 0.20
  per_round_max_usd: 5.00
  max_llm_calls_per_task: 40
  max_search_calls_per_task: 12
  max_output_tokens_per_stage:
    planner: 1200
    researcher_summary: 800
    evidence_synthesis: 1500
    final_report: 2500
    judge: 1500
  abort_policy:
    on_budget_exceeded: stop_task
    on_search_budget_exceeded: use_cache_only
    on_judge_budget_exceeded: rule_eval_only
```

### 7.6 分层 Eval 策略

Eval 不应每次全量跑。

```text
smoke_5:
  用途：每次代码改动后快速检查
  成本：最低
  judge：默认关闭，只做规则评分

smoke_10:
  用途：proposal 生成前
  成本：低
  judge：只审失败样本

core_30:
  用途：人工审批前 / patch apply 后
  成本：中
  judge：失败样本 + 随机 20% 成功样本

regression_100:
  用途：release 前 / 重大改动后
  成本：高
  judge：抽样 + 重点失败分类
```

### 7.7 LLM 调用降本策略

#### 1. 模型分级路由

```text
便宜模型：query rewrite、网页摘要、轻量分类、规则补全
中等模型：evidence extraction、source scoring、structured findings
强模型：final synthesis、conflict resolution、judge、code evolution
```

#### 2. 规则优先，LLM 兜底

优先用规则完成：

```text
引用数量
来源域名类型
发布日期检测
required_dimensions 覆盖率
报告结构检查
是否包含 uncertainty
是否有 conflict handling
```

只有规则无法判断的质量项才交给 LLM-as-Judge。

#### 3. Judge 抽样

默认策略：

```text
所有失败样本：judge
低分样本：judge
高成本样本：judge
成功样本：随机抽 10%-20%
稳定通过样本：跳过 judge
```

#### 4. Prompt Cache 友好结构

所有稳定内容必须放 prompt 前缀：

```text
system instruction
rubric
failure taxonomy
output schema
tool schema
固定示例
```

动态内容放后面：

```text
task question
trace excerpt
final report
run metrics
```

#### 5. Trace 压缩后再 Judge

不要把完整 trace 直接塞给 judge。

先生成：

```text
trace_summary.json
failure_spans.json
cost_summary.json
关键 LLM 调用摘要
关键 tool 调用摘要
```

Judge 只看压缩后的证据包。

#### 6. 结果缓存

缓存对象：

```text
网页抓取结果
网页正文抽取结果
网页摘要
source score
claim grounding 结果
LLM judge 对同一 report 的评分
embedding
```

缓存 key：

```text
hash(model + prompt_version + input_content + rubric_version)
```

### 7.8 成本相关验收指标

Dashboard 必须展示：

```text
单任务成本
单 round 成本
每个阶段成本占比
每个模型成本占比
平均 LLM calls / task
平均 search calls / task
cache hit ratio
prompt_cache_hit_tokens
prompt_cache_miss_tokens
judge cost ratio
cost per quality point
```

Patch 保留条件中新增：

```text
overall_score 提升 >= 3%
且 cost_per_task 上涨 <= 20%
或 cost_per_quality_point 下降 >= 10%
```

---

## 8. 低成本 / 本地 Web Search 替代方案

### 8.1 目标

减少对昂贵外部 Web Search API 的依赖。

搜索系统改为四级路由：

```text
L0: 本地缓存 / 已抓取网页索引
L1: 垂直来源连接器（官方文档、GitHub、arXiv、Wikipedia、公司官网）
L2: 自托管 meta-search / 本地搜索引擎
L3: 付费 Web Search API
```

默认先查 L0/L1/L2，只有在 freshness required、缓存 miss、或结果质量不足时才调用 L3。

### 8.2 SearchRouter

新增模块：

```text
harness/search/
  search_router.py
  local_index.py
  source_cache.py
  searxng_provider.py
  yacy_provider.py
  paid_search_provider.py
  source_quality_filter.py
```

路由逻辑：

```python
def search(query, freshness_required: bool, budget: SearchBudget):
    results = local_index.search(query)
    if enough_quality(results, freshness_required):
        return results

    results += vertical_connectors.search(query)
    if enough_quality(results, freshness_required):
        return results

    results += searxng.search(query)
    if enough_quality(results, freshness_required):
        return results

    if budget.allow_paid_search:
        results += paid_search.search(query)

    return rank_and_dedupe(results)
```

### 8.3 本地缓存优先

每次 Deep Research 抓取网页后，必须写入本地库：

```text
data/search_cache/
  pages.sqlite
  documents.parquet
  raw_html/
  extracted_text/
  source_scores/
  embeddings/
```

建议记录：

```text
url
domain
title
published_at
fetched_at
content_hash
extracted_text
summary
source_type
authority_score
freshness_score
relevance_score
last_used_at
```

本地索引可先用 SQLite FTS5，后续再换 Meilisearch、Tantivy、OpenSearch 或 Elasticsearch。

### 8.4 SearXNG 方案

定位：低成本 meta-search。

优点：

```text
自托管
统一多个搜索源
无直接按次 API 费用
容易接入 JSON API
适合作为 L2 搜索层
```

限制：

```text
它不是自己的全网索引，本质上仍依赖上游搜索服务
可能遇到限流、CAPTCHA、结果不稳定
不适合作为唯一生产搜索源
```

### 8.5 YaCy 方案

定位：真正本地 / P2P 搜索引擎。

优点：

```text
可本地运行
可以自建自己的 web index
可以用于组织内搜索、固定站点搜索、长期积累索引
边际搜索成本低
```

限制：

```text
全网搜索质量通常不如商业搜索
需要本地存储、爬虫、索引维护
freshness 取决于自己的 crawl 策略
```

### 8.6 Nutch + OpenSearch/Solr 方案

定位：自建可控爬虫与搜索索引。

适合：

```text
官方文档集合
技术博客白名单
GitHub README / docs
公司官网 / 招聘站点
论文站点
```

不适合：

```text
快速获得全网新鲜结果
个人机器上做大规模全网搜索
```

### 8.7 Common Crawl 方案

定位：免费开放网页语料，不是实时搜索 API。

适合：

```text
构建离线语料
历史网页分析
冷启动本地索引
特定域名批量抽取
训练 source quality / dedup / extraction 模块
```

限制：

```text
不够实时
数据量巨大
需要清洗、解析、去重和索引
不适合直接替代实时 web search
```

### 8.8 推荐落地顺序

第一版：

```text
SQLite FTS5 本地缓存
+ SearXNG 自托管
+ 少量付费 search fallback
```

第二版：

```text
固定高质量来源白名单 crawler
+ YaCy 或 Nutch 小规模站点索引
+ source quality ranking
```

第三版：

```text
Common Crawl / 垂直语料冷启动
+ 本地 hybrid search
+ paid search 只用于 freshness-critical query
```

### 8.9 Search 成本验收指标

Dashboard 必须展示：

```text
search_calls_per_task
paid_search_calls_per_task
cache_hit_rate
local_search_hit_rate
source_reuse_rate
avg_search_cost_per_task
search_cost / total_cost
freshness_required_ratio
paid_fallback_reason
```

默认目标：

```text
普通 research：80% 以上搜索来自本地缓存或自托管搜索
freshness-critical research：付费搜索调用不超过总搜索调用的 30%
regression eval：尽量 cache-only，避免每次重新付费搜索
```

---

---

## 5. 近期实施顺序

### Week 1

- 新增 `harness/schemas.py`。
- 新增 `harness/trace_collector.py`。
- 新增 `harness/run_manager.py`。
- 新增 `evals/datasets/smoke_10.jsonl`。
- 新增 `docs/failure_taxonomy.md`。
- 跑出 baseline eval report。

### Week 2

- 新增 `harness/eval_runner.py`。
- 接入规则评分。
- 输出 score、failure tags、summary report。
- Web 侧完成 Dashboard / Runs / Run Detail 设计稿。

### Week 3

- 新增 `modules/research_plan_module.py`。
- 修改 graph，插入 `build_research_plan`。
- 跑 before/after eval。
- Web 侧实现 run list 和 trace viewer。

### Week 4

- 新增 `modules/source_quality_module.py`。
- 新增 source scoring 指标。
- 跑 before/after eval。
- Web 侧实现 eval report 页面。

### Week 5

- 新增 `harness/judge_runner.py`。
- 新增 `harness/improvement_planner.py`。
- 自动生成 proposal。
- Web 侧实现 proposal review 页面。

### Week 6

- 新增 `harness/approval_gate.py`。
- 新增 `harness/code_evolver.py` 第一版，只生成 patch。
- Web 侧实现 patch diff viewer。

### Week 7-8

- 自动开分支。
- 自动 apply patch。
- 自动 pytest。
- 自动 regression eval。
- 自动 keep/rollback decision。
- Web 侧实现 evolution round 页面和指标趋势图。

---

## 6. 后续维护规则

本文件作为项目长期实施计划。

每当后续对话中出现新的设计决策、模块调整、优先级变化、接口变化、评测指标变化，都应同步更新本文件。

建议文件路径：

```text
docs/implementation_plan.md
```

建议每次更新在文件末尾增加：

```text
## Change Log

- YYYY-MM-DD: 更新内容摘要。
```

---

## Change Log

- 2026-05-29: 初始化实施计划，融合三阶段路线、自进化闭环、可视化/OpenDesign、模型训练类比。
- 2026-05-30: 新增成本控制层与低成本 / 本地 Web Search 替代方案，包括 CostMeter、BudgetController、分层 Eval、SearchRouter、本地缓存、SearXNG、YaCy、Nutch、Common Crawl 路线。
