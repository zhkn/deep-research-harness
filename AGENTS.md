<!-- OPENSPEC:START -->
# OpenSpec Instructions

These instructions are for AI assistants working in this project.

Always open `@/openspec/AGENTS.md` when the request:
- Mentions planning or proposals (words like proposal, spec, change, plan)
- Introduces new capabilities, breaking changes, architecture shifts, or big performance/security work
- Sounds ambiguous and you need the authoritative spec before coding

Use `@/openspec/AGENTS.md` to learn:
- How to create and apply change proposals
- Spec format and conventions
- Project structure and guidelines

Keep this managed block so 'openspec update' can refresh the instructions.

<!-- OPENSPEC:END -->

# Deep Research Agent 工程指南

**更新时间**: 2026-02-03
**定位**: LangGraph 驱动的多代理研究服务，FastAPI 提供无状态 API。

## 1. 接口清单（FastAPI）

| 接口 | 方法 | 说明 |
| --- | --- | --- |
| `/api/v1/research` | POST | 提交研究任务（异步执行，返回 task_id） |
| `/health` | GET | 健康检查 |
| `/` | GET | 服务信息与端点索引 |

### POST `/api/v1/research`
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

### Webhook 回调（预期）
回调负载结构定义在 `WebhookPayload`：
- `task_id`, `topic`, `report`, `status`, `completed_at`。
> 说明：`webhook_url` 已注入配置，但当前回调发送逻辑需在工作流内显式实现。

### AutoBots 报告上传（财报场景）
- 位置：`main_fastapi.run_research_task`。
- 条件：`scene=financial` 且 `customer_name/credit_code` 存在。

## 2. 核心流程（LangGraph）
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
财报场景下监督器会确保至少 1 个 `quantitative` 角色。

## 3. 模块地图
| 模块 | 位置 | 说明 |
| --- | --- | --- |
| API 入口 | `main_fastapi.py` | FastAPI、请求模型、后台任务 | 
| 图构建 | `core/graph.py` | LangGraph 节点编排 | 
| 主流程 | `deep_researcher.py` | 澄清、简报、报告生成节点 | 
| 监督器 | `modules/supervisor_module.py` | 任务拆分与并发执行 | 
| 研究员 | `modules/researcher_module.py` | 工具调用与质量审查 | 
| 证据综合 | `modules/evidence_module.py` | 事实抽取、覆盖矩阵、冲突检测 | 
| 配置 | `core/configuration.py` | 运行时配置与 UI 元数据 | 
| 状态 | `core/state.py` | AgentState / ResearcherState | 
| 工具 | `core/utils.py` | 搜索、财务工具、MCP | 

## 4. 状态与配置速览
- **状态**：`AgentState` 聚合 `notes/raw_notes/evidence_*`；`SupervisorState` 跟踪迭代；`ResearcherState` 记录角色、工具调用次数。
- **配置类别**：模型选择、搜索 API、超时重试、证据综合参数、输出目录、财务缓存、MCP 配置。

## 5. 开发规范与约束
### LangGraph 规范
- 节点必须为 `async`，返回 `Command` 路由。
- 使用 `override_reducer` 做状态覆盖式写入。

### 代码风格
- 必须类型标注；中英文双语 docstring。
- 导入顺序：stdlib → third-party → local。

### Anti-Patterns
- ❌ **禁止**伪造内部财务来源 URL（使用 `[Internal Financial Data]`）。
- ❌ **禁止**给定量角色使用 `tavily_search`。
- ❌ **禁止**给定性角色使用 `financial_calculator_tool`。
- ❌ **禁止**硬编码 API Key。
- ❌ **禁止**吞异常不记录日志。

## 6. 运行与调试
```bash
python main_fastapi.py
HOST=0.0.0.0 PORT=5000 python main_fastapi.py
pip install -r requirements.txt
```

## 7. 日志与输出
- 运行日志：`logs/deep_research_service.log`。
- 调试日志：`logs/deep_research_debug.log`。
- 报告输出：默认 `./research_outputs`（可由 `output_directory` 配置）。

## 8. 测试
- `tests/test_financial_optimizations.py`
- `tests/test_map_reduce_compression.py`

## 9. 已知注意事项
- webhook 回调尚未在 API 层显式发送。
- AutoBots 上传逻辑目前被短路，需要确认是否开启。
