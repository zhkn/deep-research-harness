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

**Response JSON**
- `task_id`: 任务 ID。
- `status`: `accepted`。
- `message`: 排队提示。

### Webhook 回调（预期）
回调负载结构定义在 `WebhookPayload`：
- `task_id`, `topic`, `report`, `status`, `completed_at`。
> 说明：`webhook_url` 已注入配置，后台任务完成后会发送回调。

## 2. 核心流程（LangGraph）
```
clarify_with_user (可选澄清)
  ↓
write_research_brief (生成研究简报)
  ↓
build_research_plan (结构化研究计划)
  ↓
research_supervisor (监督器派发研究员)
  ↓
evidence_synthesis (证据抽取/聚类/覆盖矩阵)
  ↓
source_quality_scoring (来源质量评分)
  ↓
conflict_resolution (冲突消解)
  ↓
structured_findings_generation (结构化发现)
  ↓
delivery_decision (交付模式决策)
  ↓
final_report_generation (生成报告 + 保存到文件)
  ↓
claim_grounding_check (结论证据锚定校验)
```

## 3. 模块地图
| 模块 | 位置 | 说明 |
| --- | --- | --- |
| API 入口 | `main_fastapi.py` | FastAPI、请求模型、后台任务 | 
| 图构建 | `core/graph.py` | LangGraph 节点编排 | 
| 主流程 | `pipeline/` | 澄清、简报、结构化发现、交付决策、报告生成节点 | 
| 监督器 | `modules/supervisor_module.py` | 任务拆分与并发执行 | 
| 研究员 | `modules/researcher_module.py` | 工具调用与质量审查 | 
| 证据综合 | `modules/evidence_module.py` | 事实抽取、覆盖矩阵、冲突检测 | 
| 研究计划 | `modules/research_plan_module.py` | 固化意图、子问题、来源要求、停止条件 |
| 来源评分 | `modules/source_quality_module.py` | authority/freshness/relevance/independence/bias risk |
| 冲突消解 | `modules/conflict_resolution_module.py` | 结构化冲突、preferred source、不确定性 |
| 锚定校验 | `modules/claim_grounding_module.py` | 报告 claim 与 evidence table 对齐 |
| Harness | `harness/` | run 管理、trace、eval、审批、安全进化、预算 |
| 配置 | `core/configuration.py` | 运行时配置与 UI 元数据 | 
| 状态 | `core/state.py` | AgentState / ResearcherState | 
| 工具 | `core/utils.py` | 搜索、MCP | 

## 4. 状态与配置速览
- **状态**：`AgentState` 聚合 `notes/raw_notes/evidence_*`；`SupervisorState` 跟踪迭代；`ResearcherState` 记录角色、工具调用次数。
- **配置类别**：模型选择、搜索 API、超时重试、证据综合参数、输出目录、MCP 配置。

## 5. 开发规范与约束
### LangGraph 规范
- 节点必须为 `async`，返回 `Command` 路由。
- 使用 `override_reducer` 做状态覆盖式写入。

### 代码风格
- 必须类型标注；中英文双语 docstring。
- 导入顺序：stdlib → third-party → local。

### Anti-Patterns
- ❌ **禁止**为内部来源伪造 URL（使用 `[Internal Data]`）。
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
- `tests/test_harness_stage1.py`
- `tests/test_harness_stage2_stage3.py`
- `tests/test_map_reduce_compression.py`

## 9. 已知注意事项
- Harness 第一版默认使用历史 fixture 低成本生成 baseline；真实在线批量研究可在 run_manager 后续扩展。
