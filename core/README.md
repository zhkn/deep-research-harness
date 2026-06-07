# core

`core/` 放后端运行所需的共享基础设施。这里不应该写具体业务流程节点，业务节点优先放在 `pipeline/` 或 `modules/`。

## 文件职责

| 文件 | 职责 |
| --- | --- |
| `graph.py` | 编译当前真实 LangGraph 主图 |
| `state.py` | Agent / Supervisor / Researcher 共享状态和结构化模型 |
| `configuration.py` | 运行配置、模型配置、搜索配置、证据和报告阈值 |
| `utils.py` | 旧兼容入口，保留历史 helper re-export |
| `tool_registry.py` | 研究员工具聚合入口，装配 ResearchComplete、think_tool、search 和 MCP 工具 |
| `context_manager.py` | 上下文窗口和消息预算管理 |
| `task_artifacts.py` | API 任务产物和 registry 读写 |
| `local_runtime_defaults.py` | 本地启动默认环境变量 |
| `model_clients.py` | 模型调用、模型元数据和 API key 选择实现 |
| `search_clients.py` | Tavily/JDCloud 搜索、URL 校验、网页摘要、search tool 选择实现 |
| `mcp_clients.py` | MCP token exchange、认证包装和工具加载实现 |
| `tool_protocol.py` | 工具调用文本解析、参数修复、think_tool、native websearch 标记判断 |
| `token_utils.py` | token 计数、截断和分块实现 |
| `shared_utils.py` | 小型通用 helper 实现 |

## 阅读顺序

1. `graph.py`
2. `state.py`
3. `configuration.py`
4. `task_artifacts.py`
5. `tool_registry.py`
6. `utils.py`

`utils.py` 当前是兼容聚合层。`token_utils.py`、`shared_utils.py`、`model_clients.py`、`search_clients.py`、`mcp_clients.py`、`tool_protocol.py`、`tool_registry.py` 和 `evidence/extraction_guards.py` 已承载真实实现。
