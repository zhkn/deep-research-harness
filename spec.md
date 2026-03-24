# SPEC.md - Deep Research Agent 系统规格

**版本**: 1.0.0  
**日期**: 2026-02-03  
**状态**: Active  

---

## 0. 背景与目标
本系统提供 LangGraph 驱动的多代理研究服务，支持通用研究与企业财报分析。目标是通过统一流程、严格证据闭环与可配置模型/工具体系，生成高可追溯、可复现的研究报告，并支持异步调用与企业级扩展。

## 1. 范围与非范围
### 1.1 范围
- FastAPI 无状态异步接口，接收研究任务并异步执行。
- LangGraph 流程：澄清 → 简报 → 监督器 → 证据综合 → 最终报告。
- 多研究角色（general/quantitative/qualitative/market）及工具调用治理。
- 证据综合（事实抽取、聚类、覆盖矩阵、冲突检测）。
- 结果落盘输出与日志审计。

### 1.2 非范围
- Web 前端 UI。
- 持久化数据库存储最终报告（仅文件输出）。
- 新增外部数据源（除配置的搜索/财务工具）。
- 实时流式响应（当前为 Fire-and-Forget）。

## 2. 接口规范（FastAPI）
| 接口 | 方法 | 说明 |
| --- | --- | --- |
| `/api/v1/research` | POST | 提交研究任务（异步执行，返回 task_id） |
| `/health` | GET | 健康检查 |
| `/` | GET | 服务信息与端点索引 |

### 2.1 POST `/api/v1/research`
**Request JSON**
- `topic` (string, required): 研究主题。
- `webhook_url` (string, required): 回调地址。
- `max_iterations` (int, optional): 最大迭代次数。
- `concurrent_units` (int, optional): 并发研究员数量。
- `scene` (string, optional): 场景（`financial` 表示财报分析）。
- `credit_code` (string, optional): 统一社会信用代码（财报场景必填）。
- `customer_name` (string, optional): 企业名称（财报场景必填）。
- `erp` (string, optional): AutoBots 上传使用的 ERP 标识。

**Response JSON**
- `task_id`: 任务 ID。
- `status`: `accepted`。
- `message`: 排队提示。

**校验**
- `scene=financial` 时必须提供 `credit_code` 与 `customer_name`。

### 2.2 Webhook 回调（预期）
回调负载结构定义在 `WebhookPayload`：
- `task_id`, `topic`, `report`, `status`, `completed_at`。
> 当前发送逻辑仍需在工作流内显式实现。

## 3. 核心流程与状态
### 3.1 LangGraph 流程
```
clarify_with_user (可选澄清)
  ↓
write_research_brief (生成研究简报)
  ↓
research_supervisor (监督器派发研究员)
  ↓
evidence_synthesis (证据抽取/聚类/覆盖矩阵)
  ↓
final_report_generation (生成报告 + 保存到文件)
```

### 3.2 状态字段（摘要）
- `AgentState`: `messages`, `research_brief`, `notes/raw_notes`, `evidence_*`, `final_report`。
- `SupervisorState`: `supervisor_messages`, `research_iterations`, `raw_notes`, `evidence_facts`。
- `ResearcherState`: `role`, `tool_call_iterations`, `financial_tool_used`, `review_feedback`。

## 4. 技术架构
### 4.1 组件分层
- **API 层**：`main_fastapi.py` 负责请求模型、后台任务与入口路由。
- **流程编排**：`core/graph.py` 组装 StateGraph，并使用 MemorySaver 作为无状态检查点。
- **核心节点**：`deep_researcher.py` 定义澄清、简报、报告生成。
- **子模块**：`modules/` 下的监督器、研究员、证据综合。
- **工具与搜索**：`core/utils.py` 与 `tools/` 提供搜索、财务工具、MCP。
- **提示词**：`prompts/templates.py` 维护双语模板。

### 4.2 关键模块
| 模块 | 位置 | 说明 |
| --- | --- | --- |
| 监督器 | `modules/supervisor_module.py` | 拆分任务并行执行、迭代控制 |
| 研究员 | `modules/researcher_module.py` | 工具调用、质量审查、压缩 |
| 证据综合 | `modules/evidence_module.py` | 事实抽取、聚类、覆盖矩阵 |
| 配置 | `core/configuration.py` | 全量运行配置与 UI 元数据 |
| 状态 | `core/state.py` | Agent/Supervisor/Researcher 状态结构 |

## 5. 角色与工具策略
- 角色：`general` / `quantitative` / `qualitative` / `market`。
- 财报场景下监督器确保至少 1 个 `quantitative` 角色。
- `quantitative` 可调用 `financial_calculator_tool`（每研究员最多一次）。
- `qualitative` 禁止调用 `financial_calculator_tool`。
- `quantitative` 禁止使用 `tavily_search`。
- 工具调用默认并行（`parallel_tool_calls=False`），避免速率限制。

## 6. 配置与环境变量
配置入口：`core/configuration.py`（Pydantic + UI metadata）。

| 类别 | 关键配置 | 说明 |
| --- | --- | --- |
| 并发与迭代 | `max_concurrent_research_units`, `max_researcher_iterations` | 监督器并发/迭代控制 |
| 模型 | `research_model`, `final_report_model`, `evidence_synthesis_model` | 各阶段模型选择 |
| 超时重试 | `llm_request_timeout_*`, `tool_call_timeout_*`, `researcher_task_timeout_*` | 全链路超时治理 |
| 证据综合 | `evidence_synthesis_*` | 抽取/聚类/覆盖矩阵参数 |
| 输出 | `output_directory` | 报告文件输出目录 |
| 财报缓存 | `enable_financial_cache`, `financial_cache_*` | 财务工具缓存策略 |
| MCP | `mcp_config`, `mcp_prompt` | MCP 工具接入配置 |

## 7. 输出与日志
- 报告输出：`final_report_generation` 保存至 `output_directory`。
- 运行日志：`logs/deep_research_service.log`。
- 调试日志：`logs/deep_research_debug.log`。

## 8. 运行与部署
```bash
python main_fastapi.py
HOST=0.0.0.0 PORT=5000 python main_fastapi.py
pip install -r requirements.txt
```

## 9. 测试与验收
- `tests/test_financial_optimizations.py`
- `tests/test_map_reduce_compression.py`

## 10. 已知限制
- Webhook 回调尚未在 API 层显式发送。
- AutoBots 上传逻辑存在短路 `return`，默认不触发。
- MemorySaver 为内存检查点，服务无状态，重启后上下文丢失。

---

# 附录 A: 企业财务分析优化（OPT-001 ~ OPT-010）

**项目**: Deep Research Agent - Financial Analysis Optimizations  
**版本**: 0.1.0  
**日期**: 2026-01-27  
**状态**: Spec Draft  

---

## 0. 背景与目标（金融分析优化）
在不改变财务数据来源（仅 financial_calculator_tool）的前提下，针对企业财务状况分析补齐稳定性、可解释性与一致性缺口，形成可测试、可落地的优化规范。

目标：
- 输出质量可量化：数据缺失、零值、异常趋势可追踪。
- 指标计算可解释：平均值口径明确、单位一致、趋势摘要可读。
- 结构更完整：关键科目补齐，报告引用标注清晰。
- 性能更稳：财务工具输出具备 TTL 缓存，减少重复调用。

## 1. 范围与非范围（金融分析优化）
### 1.1 范围
- financial_calculator_tool 输出增强（_data_quality、trend_summary、unit 归一化）。
- 平均值计算升级（期初 + 期末）与“期末近似”标注。
- 资产结构关键科目补齐与占比指标。
- 报告来源标注统一为 [财务数据库]。
- 财务场景自动补齐定量研究角色。
- 报告期筛选逻辑去重。
- 指标解释模板注入最终报告。
- 财务工具输出缓存（内存 + TTL）。

### 1.2 非范围
- 新增外部财务数据源或爬取。
- 前端 UI 调整。
- 最终报告缓存与数据库落地。

## 2. 优化项总览
| OPT | 目标 | 主要落地点 |
| --- | --- | --- |
| OPT-001 | 数据质量与异常标注 | tools/financial_tools.py, core/calculator.py |
| OPT-002 | 平均值计算升级 | tools/profitability_calc.py, tools/operation_calc.py |
| OPT-003 | 关键科目覆盖补齐 | tools/asset_calc.py |
| OPT-004 | 指标单位标准化 | core/calculator.py |
| OPT-005 | 趋势摘要 | tools/*_calc.py |
| OPT-006 | 报告来源与财务标注 | prompts/templates.py |
| OPT-007 | 财务场景自动委派定量角色 | modules/supervisor_module.py |
| OPT-008 | 报告期筛选逻辑去重 | core/calculator.py |
| OPT-009 | 指标解释模板 | prompts/templates.py |
| OPT-010 | 财务工具输出缓存 | tools/financial_tools.py, core/configuration.py |

## 3. 详细规格
### OPT-001 数据质量与异常标注
- financial_calculator_tool 返回值新增 `_data_quality`。
- `_data_quality` 包含：`missing_fields`、`zero_value_ratio`、`negative_metrics`、`missing_years`、`completeness_score`。
- 统计范围：以 period_analysis 的 metrics + components 为基准；缺失字段包含未出现或值为 None 的字段。
- completeness_score: 0-1，按“非缺失字段数 / 期望字段数”估算。
- 日志输出数据质量摘要，便于定位异常期次。

### OPT-002 平均值计算升级（期初 + 期末）
- 当 `contentStart` 可用时，使用 `(期初 + 期末) / 2` 计算平均值。
- 平均值口径信息写入指标字段：
  - `average_basis`: `"period_start_end"` 或 `"period_end_approx"`。
  - `average_note`: 当缺失期初数据时写入 `"期末近似"`。
- 适用指标：ROE、资产周转率、存货周转率、应收/应付周转率等。

### OPT-003 关键科目覆盖补齐
- 资产结构模块新增：
  - 预付账款（pre_payment）
  - 其他流动资产（othr_current_assets）
  - 对应占比指标（如：预付账款/总资产）
- period_analysis 中必须包含新增科目及占比指标，单位为 `currency` / `percent`。

### OPT-004 指标单位标准化
- 建立 `normalize_unit` 逻辑，输入映射到枚举：`percent` / `times` / `currency` / `ratio`。
- 输出指标 unit 字段只允许上述四种值；空单位统一写为 `ratio` 或 `currency`（按指标定义）。

### OPT-005 趋势摘要
- trend_analysis 的每个指标新增 `trend_summary`：
  - `direction`: `up` / `down` / `flat`
  - `latest_change_rate`: 最近两期变化率
  - `max_change_rate`: 历史最大变化率（绝对值）
- 当历史数据不足两期时，`trend_summary` 应标记为 `None` 或缺失字段，并记录原因。

### OPT-006 报告来源与财务标注
- final_report_generation_prompt 明确要求：
  - 财务数据引用统一为 `[财务数据库]`。
  - 外部来源必须使用 `[Title](URL)`。
  - Sources 中必须区分内部与外部来源。

### OPT-007 财务场景自动委派定量角色
- 当 `config.scene == "financial"` 或研究任务为财务分析时，Supervisor 必须保证 tool calls 至少包含一个 `role="quantitative"`。
- 若不存在定量角色，自动将第一条 research task 补齐为定量或新增一条定量任务。

### OPT-008 报告期筛选逻辑去重
- 统一 period filter 逻辑为单一函数（core/calculator.py）。
- 所有财务模块通过该函数获取 period 列表，并记录一致日志。

### OPT-009 指标解释模板
- 新增 `financial_metrics_explanation_template`（prompts/templates.py）。
- 模板要求每个指标解释包含：公式、含义、风险提示、数据来源（[财务数据库]）。

### OPT-010 财务工具输出缓存
- financial_calculator_tool 增加内存级 TTL 缓存：
  - 缓存键：`social_credit_code + year + period + tool_version`
  - TTL: `financial_cache_ttl_seconds`
  - 最大容量：`financial_cache_max_entries`
- 缓存命中输出日志 `FINANCIAL_CACHE_HIT`，未命中 `FINANCIAL_CACHE_MISS`。

## 4. 数据结构与配置
### 4.1 _data_quality
```json
{
  "missing_fields": ["total_assets", "inventory"],
  "zero_value_ratio": 0.2,
  "negative_metrics": ["净利润率"],
  "missing_years": ["2022", "2023Q3"],
  "completeness_score": 0.85
}
```

### 4.2 trend_summary
```json
{
  "direction": "up",
  "latest_change_rate": 0.12,
  "max_change_rate": 0.28
}
```

### 4.3 配置项（core/configuration.py）
```python
enable_financial_cache: bool
financial_cache_ttl_seconds: int
financial_cache_max_entries: int
```

## 5. 测试策略（pytest）
- 新增 `tests/test_financial_optimizations.py`，每个 OPT 对应至少 1 个用例。
- 覆盖点：
  - `_data_quality` 字段完整性与评分。
  - 平均值口径标注与“期末近似”提示。
  - 资产结构新增科目与占比指标。
  - unit 归一化枚举。
  - trend_summary 输出。
  - 财务场景自动补齐定量角色。
  - 报告 prompt 中 [财务数据库] 标注。
  - 财务工具输出缓存命中与 TTL 行为。

## 6. 交付与验收
- 通过所有 pytest 用例。
- 验收标准以 docs/financial_analysis_optimization_plan.md 为准。
- 不新增外部财务来源或伪造链接。

## 附录 A: 旧版 SPEC（Plan C）
> 以下内容为 Plan C 旧版方案，保留供参考，与本次 OPT 优化项无直接实现依赖。

## 0. 背景与目标

在**仅依赖本地资源**（无 PG/Redis/ES）条件下，提升企业财务分析的：
- **稳定性**：同企业多次分析结构与结论一致，差异主要来自数据变化  
- **一致性**：不同企业报告结构统一  
- **丰富度**：充分分析、验证与推理，不仅给结论  
- **来源覆盖**：引用来源完整、可追溯  

本规格定义**可运行、可落地**的工程实现细节，支持多工程师并行开发。

---

## 1. 范围与非范围

### 1.1 范围
- 使用 **SQLite + 本地文件** 实现证据缓存、长期记忆与相似度召回  
- 固定查询模板与 `query_template_type` 生成规则  
- Evidence Pack 与 Dossier（档案袋）机制  
- Cache-first 的 `tavily_search` 调用  
- 结构化事实表（facts_json）与报告结构约束  

### 1.2 非范围
- 最终报告缓存（报告已入数据库，外部系统负责）  
- 引入新的外部财务数据源  
- Web 前端/UI 变更  

---

## 2. 总体架构与流程

```
用户请求
  ↓
研究简报（固定模板）
  ↓
Cache Recall（SQLite 召回 Evidence Pack / Dossier）
  ↓
研究监督与研究员（cache-first 工具调用）
  ↓
证据归一化与结构化事实表（facts_json）
  ↓
报告渲染（固定结构 + 引用覆盖校验）
  ↓
最终报告入库（不缓存）
```

---

## 3. 关键概念定义

### 3.1 query_template_type
用于标识“查询模板类型”，不是具体 query 文本。  
通过**规则映射**生成，必要时回退到通用模板。

### 3.2 Evidence Pack
同一企业/周期的可复用证据集合，注入上下文以提升一致性。

### 3.3 Dossier（档案袋）
长期记忆：只存“可追溯事实”，用于跨任务增量分析。

---

## 4. 模块拆分与职责

### 4.1 core/normalization.py
**职责**：公司身份与查询归一化  
```python
def normalize_company_id(name: str, credit_code: str | None, stock_code: str | None) -> str
def normalize_query_text(query: str) -> str
def normalize_time_range(text: str) -> str
```
**规则**：
- 统一社会信用代码优先  
- 企业名称清理（空格/括号/常见后缀）  
- 时间范围统一为 `YYYY-YYYY`  

### 4.2 core/query_templates.py
**职责**：模板库与模板类型判定  
```python
QUERY_TEMPLATES = {
    "personnel_changes_5y": "...",
    "litigation_risks_3y": "...",
    "mna_changes_5y": "...",
    "financial_highlights_annual": "...",
    "industry_trends": "...",
    "market_sentiment": "...",
    "regulatory_events_3y": "...",
    "general_company_info": "..."
}

def detect_query_template_type(text: str) -> str
```
**规则映射**（示例）：
- 命中 “人事/高管/CEO/任命/离任” → `personnel_changes_5y`  
- 命中 “诉讼/仲裁/处罚/立案” → `litigation_risks_3y`  
- 命中 “并购/重组/股权/投资” → `mna_changes_5y`  
- 命中 “营收/利润/现金流/负债” → `financial_highlights_annual`  
- 无命中 → `general_company_info`  

### 4.3 core/storage/sqlite_repo.py
**职责**：SQLite 数据读写  
```python
async def save_evidence(item: EvidenceItem) -> None
async def save_evidence_pack(pack: EvidencePack) -> None
async def load_evidence_pack(company_id: str, period: str, limit: int) -> list[EvidenceItem]
async def save_dossier_fact(fact: DossierFact) -> None
async def load_dossier(company_id: str, period: str, limit: int) -> list[DossierFact]
async def save_query_cache(key: str, payload: str, expires_at: str) -> None
async def load_query_cache(key: str) -> Optional[str]
async def cleanup_expired() -> None
```

### 4.4 core/storage/file_store.py
**职责**：原文落盘与读取  
```python
def save_raw_content(key: str, text: str) -> str  # returns path
def load_raw_content(path: str) -> str
```
**规则**：
- 路径基于 SHA256 命名  
- 定期清理过期文件  

### 4.5 core/simhash.py
**职责**：相似度召回（无向量依赖）  
```python
def compute_simhash(text: str) -> int
def hamming_distance(a: int, b: int) -> int
```
**策略**：
- Hamming 距离 <= 3 视为相似  

### 4.6 modules/cache_recall_node.py
**职责**：注入 Evidence Pack 与 Dossier  
```python
async def cache_recall(state: AgentState, config: RunnableConfig) -> Command[Literal["research_supervisor"]]
```
**行为**：
- `company_id + period` 召回 evidence + dossier  
- 写入 `state.cached_evidence` 与 `state.dossier_context`  

### 4.7 core/utils.py（工具缓存封装）
**职责**：cache-first tavily_search  
```python
async def cached_tavily_search(queries: list[str], company_id: str, period: str, config: RunnableConfig) -> str
```
**规则**：
- 先查精确缓存（query_hash）  
- 再查相似缓存（simhash + 同企业 + time_range 一致）  
- 命中则直接返回并记录日志  
- 未命中则调用 tavily_search，保存 Evidence + Cache  

### 4.8 core/memory/dossier_service.py
**职责**：档案袋构建与更新  
```python
async def build_dossier_context(company_id: str, period: str, max_items: int, max_tokens: int) -> str
async def update_dossier(company_id: str, period: str, new_facts: dict) -> None
```
**规则**：
- 仅事实入档案  
- 每条事实必须带来源与时间戳  
- 冲突事实标注 `conflict=true`  

---

## 5. 数据模型（SQLite）

### 5.1 research_evidences
```sql
CREATE TABLE research_evidences (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    company_id TEXT NOT NULL,
    period TEXT NOT NULL,
    query_template_type TEXT NOT NULL,
    query_text TEXT NOT NULL,
    query_hash TEXT NOT NULL,
    query_simhash INTEGER NOT NULL,
    source_url TEXT,
    title TEXT,
    summary TEXT,
    raw_content_path TEXT,
    facts_json TEXT, -- JSON string
    reliability_score REAL,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);
CREATE INDEX idx_company_period ON research_evidences(company_id, period);
CREATE INDEX idx_query_hash ON research_evidences(query_hash);
CREATE INDEX idx_simhash ON research_evidences(query_simhash);
```

### 5.2 query_cache
```sql
CREATE TABLE query_cache (
    cache_key TEXT PRIMARY KEY,
    payload TEXT NOT NULL,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);
CREATE INDEX idx_query_cache_expire ON query_cache(expires_at);
```

### 5.3 dossier_facts
```sql
CREATE TABLE dossier_facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    company_id TEXT NOT NULL,
    period TEXT NOT NULL,
    fact_text TEXT NOT NULL,
    source_url TEXT,
    timestamp TEXT,
    reliability_score REAL,
    conflict INTEGER DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE INDEX idx_dossier_company_period ON dossier_facts(company_id, period);
```

---

## 6. 关键流程细节

### 6.1 query_template_type 生成
1. 归一化用户请求与研究简报  
2. 规则匹配映射到模板类型  
3. 无命中则回退 `general_company_info`  

### 6.2 Evidence Pack 召回
- 读取 `research_evidences`  
- 过滤过期内容  
- 组装为 Evidence Pack  

### 6.3 Dossier 注入
- 从 `dossier_facts` 读取高可靠事实  
- 只注入 Top-N（可靠性+新鲜度排序）  
- 限制 token 预算（建议 20%-30%）  

### 6.4 cache-first tavily_search
1. 精确命中：`company_id + period + query_template_type + time_range + query_hash`  
2. 相似命中：`company_id + time_range` + simhash  
3. 未命中：真实调用后回写  

### 6.5 结构化事实表生成
LLM 输出 JSON `facts_json`，结构示例：
```json
{
  "company_id": "xxx",
  "period": "2020-2024",
  "facts": [
    {
      "claim": "营收增长",
      "evidence": [{"source_url": "...", "data_point": "...", "date": "..."}],
      "reasoning": "..."
    }
  ]
}
```

---

## 7. 过期与清理策略

**TTL 规则**（按模板类型）：
- 人事变动：90 天  
- 诉讼/处罚：90 天  
- 行业趋势：180 天  
- 财务指标：按年度/季度变更  

**清理方式**：
- 应用层定时任务调用 `cleanup_expired()`  
- 同步删除 `query_cache` 与 `research_evidences`  
- 删除本地 `raw_content_path` 文件  

---

## 8. 日志与监控

**日志关键字**：
- `CACHE_HIT` / `CACHE_MISS`
- `SIMILARITY_HIT` / `SIMILARITY_MISS`
- `EVIDENCE_PACK_LOADED`
- `DOSSIER_LOADED`
- `FACTS_JSON_GENERATED`
- `CLEANUP_RUN`

---

## 9. 配置项（core/configuration.py）

```python
enable_local_cache: bool
local_cache_db_path: str
local_raw_store_dir: str
similarity_hamming_threshold: int
dossier_max_items: int
dossier_max_tokens: int
dossier_min_reliability: float
evidence_retention_days: int
query_cache_default_ttl_days: int
```

---

## 10. 验收标准

- 同企业重复分析 3 次：结构一致、核心结论一致  
- 相同/相近查询命中缓存 ≥ 70%  
- 报告引用来源完整，Sources 不缺失  
- Dossier 注入可见且不超过上下文预算  
- 过期清理任务执行无错误  

---

## 11. 与设计文档对齐（docs/financial_report_stability_plan.md）

| 设计功能点 | 本方案实现 | 说明 |
|---|---|---|
| 固定报告结构 | ✅ | 固定模板 + 结构校验 |
| 确定性配置 | ✅ | 低温度 + 固定模板 |
| 证据缓存与快照 | ✅ | SQLite evidence + query_cache |
| 证据归一化 | ✅ | normalize + URL 去重 |
| 结构化事实表 | ✅ | facts_json |
| 引用覆盖校验 | ✅ | 校验规则保留 |
| tavily_search 相似度缓存 | ✅ | simhash + hamming |
| Cache Recall Node | ✅ | cache_recall_node |
| 不缓存最终报告 | ✅ | 外部系统负责 |
| 长期记忆（Dossier） | ✅ | dossier_facts |
| PG/Redis 组合 | ⚠️ 替代 | 使用 SQLite + 本地文件 |

---

## 12. 任务分工拆解清单（并行开发）

### 12.1 Engineer A - 存储与清理
- 实现 `core/storage/sqlite_repo.py`（evidence/query_cache/dossier_facts）
- 实现 `cleanup_expired()` 及文件清理
- 建立 SQLite schema 初始化脚本
- 单元验证：TTL 过期与索引可用性

### 12.2 Engineer B - 归一化与模板
- 实现 `core/normalization.py`（公司/时间范围/查询文本）
- 实现 `core/query_templates.py`（模板枚举 + 规则映射）
- 提供模板覆盖率测试用例

### 12.3 Engineer C - 相似度与缓存命中
- 实现 `core/simhash.py`（simhash + hamming）
- 实现 `cached_tavily_search` 的相似命中策略
- 日志埋点：`CACHE_HIT` / `SIMILARITY_HIT`

### 12.4 Engineer D - Dossier 与 Evidence Pack
- 实现 `core/memory/dossier_service.py`（构建/更新）
- 实现 Evidence Pack 组装与注入
- 负责上下文裁剪与 token 预算策略

### 12.5 Engineer E - 工作流集成
- 新增 `modules/cache_recall_node.py` 并接入主图
- 在研究员 prompt 注入 `<Cached Evidence>` 与 `<Company Dossier>`
- 贯通 `facts_json` 生成与引用校验入口

### 12.6 QA / 验收
- 编写验收脚本：重复分析一致性、缓存命中率、引用完整性
- 记录基线日志样例，确保关键日志可用

---

## 13. Evidence Synthesis 与引用闭环（新增）

目标：在不增加搜索成本的前提下，**最大化利用已获取事实**，避免多次压缩导致事实丢失，并形成“事实-来源-正文”的引用闭环。

### 13.1 新增流程节点（Evidence Synthesis）
新增节点插入位置：
```
research_supervisor
  ↓
evidence_synthesis   ← 新增
  ↓
final_report_generation
```

### 13.2 证据分层
- **raw_notes**：研究员工具输出与网页摘要（原始证据）
- **evidence_facts（事实账本）**：结构化事实列表（不丢失事实）
- **evidence_digest（证据摘要）**：按事实账本生成的可读证据清单
- **coverage_matrix（覆盖矩阵）**：章节 → 证据簇映射，显式标注缺口
- **conflict_notes（冲突提示）**：同一指标/主体存在冲突时的差异说明
- **source_registry（来源注册表）**：标题/URL/类型统一登记，用于引用闭环

### 13.3 Evidence Synthesis 多步处理
**Step A｜事实抽取（Map）**  
对 raw_notes 分块，抽取 FactRecord：
```
FactRecord = {
  fact_id, claim, entity, time,
  value, unit, source, excerpt
}
```
要求：保留所有事实，尤其是数字、时间、主体与原句摘录。

### 13.3.1 流水式局部抽取（研究员阶段）
- 在 `compress_research` 阶段对该 researcher 的 raw_notes 做局部抽取（同一事实抽取提示词）。
- 抽取后的事实清单注入压缩提示，用于校验遗漏（遇到 token 超限则移除）。
- 抽取结果 `evidence_facts` 随 `compressed_research` 一并返回。
- Supervisor 汇总各 researcher 的 `evidence_facts` 到全局状态。
- 若全局已有 `evidence_facts`，终局 `evidence_synthesis` 跳过 Map，仅执行 Reduce。

**Step B｜事实去重与聚类（Reduce）**  
按 entity + time + metric 聚类，生成 EvidenceCluster，保留多来源证据。

**Step C｜冲突检测（Reduce）**  
对同一簇内不一致的数值/时间/主体标注冲突，输出 conflict_notes。

**Step D｜覆盖矩阵（Reduce）**  
基于研究简报章节生成 coverage_matrix，缺口需注明检索范围与缺失原因。

**Step E｜证据摘要（Reduce + 拼装）**  
使用 FactRecord 生成 evidence_digest（每条事实携带引用）。

### 13.4 引用闭环规则
- 正文引用必须为 `[Title](URL)`；内部数据使用 `[财务数据库]` 或 `[Internal Data]`。
- Sources 列表只允许 Markdown 链接或内部标签。
- 若来源在 Sources 但正文未引用，必须补入“未使用来源清单”并说明原因。

### 13.5 成本约束与审查策略（补充）
- **搜索预算**：每研究员 2-3 次 `tavily_search`，每次 1-2 条精准查询。
- **先窄后深**：优先主体+事项+文种+年份+地区/信用代码。
- **无命中即止**：记录检索范围与结论，不再加搜。
- **审查放宽**：若明确声明“无公开信息”且给出检索范围，可通过审查。

### 13.6 最终报告生成策略
- 以 `evidence_summary + coverage_matrix + conflict_notes` 为主输入。
- 将 `evidence_digest` 作为“证据附录”插入 Sources 之前，确保事实被使用。
- 引用闭环：Sources 列表自动补齐缺失来源（含内部来源标签）。

### 13.7 覆盖阈值与补充机制（覆盖强制）
- **覆盖阈值**：默认 0.8（80%），基于 evidence_clusters 统计“正文引用覆盖率”。
- **覆盖判定**：正文中出现 cluster 的 URL 或内部标签（如 `[财务数据库]`）即视为覆盖。
- **低于阈值处理**：在正文末尾追加“遗漏事实补充”小节，补入未覆盖簇的代表性事实，直到覆盖率达到阈值（或全部补完）。
- **备注**：剩余未展开事实仍保留在“证据附录”中。

### 13.8 规模化稳定性（10x 证据量）
- **Reduce 批处理**：按 `evidence_synthesis_reduce_facts_per_batch` 分批归纳，降低单次输入体量。
- **超时拆分**：批次超时则二分重试，避免整批失败。
- **摘要合并**：使用多轮合并提示词将批次摘要合并为总摘要。
- **覆盖矩阵分批**：按 `evidence_synthesis_coverage_clusters_per_batch` 分批映射章节。
- **冲突去重**：合并并去重 conflict_notes，避免重复噪音。

### 13.9 证据矩阵限长策略（防止正文输入爆炸）
- **章节 Top-K**：每个章节最多保留 `coverage_matrix_top_k_per_section` 个 cluster_id。
- **超长折叠**：当 coverage_matrix 预计 token 超过 `coverage_matrix_token_budget`，输出“摘要版矩阵”，仅保留前 K 个章节及其 Top-K cluster_id。
- **残留处理**：被截断的矩阵仅保留在日志或附件中，不进入 LLM 正文输入。

### 13.10 正文输入裁剪策略（Final Report 输入稳态）
- **裁剪优先级**：先裁剪 `findings`，再裁剪 `coverage_matrix`，最后裁剪 `conflict_notes` 与 `evidence_summary`。
- **裁剪方式**：
  1) `coverage_matrix` 超预算时替换为“章节 Top-K + 总数统计”摘要；
  2) `conflict_notes` 超预算时去重并保留前 N 条；
  3) `evidence_summary` 超预算时压缩为“关键结论 + 关键数字 + 引用”。
- **兜底策略**：若 base prompt 仍超限，输出“摘要输入块”，并将完整矩阵与冲突清单移至报告附录。

### 13.11 来源登记与引用修复（URL Inventory）
- **搜索结果登记**：`tavily_search` 输出追加 `URL INVENTORY` 与 `<SOURCE_REGISTRY>` JSON。
- **来源合并**：evidence_synthesis 解析 Source Registry，并与事实来源、历史 registry 合并。
- **抽取失败兜底**：若 `evidence_facts` 为空，仍携带 `source_registry` 进入最终报告。
- **URL 规范化**：支持从 `[Title](URL)`、`URL: ...`、裸 URL 中提取并校验，避免错误链接。

### 13.12 截断保留 URL（URL-Preserving Truncation）
- **目标**：避免截断导致 URL 丢失，保障引用闭环。
- **策略**：截断时保留“主内容 + URL Block”，URL 预算独立控制。
- **应用点**：网页摘要截断、证据分块、压缩事实清单截断。
