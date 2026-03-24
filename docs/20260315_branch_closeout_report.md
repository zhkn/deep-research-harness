# 20260315 分支结束报告（稳定性 + 报告质量 + 时长）

更新时间：2026-03-15  
范围：以 `main_fastapi.py` 发起的端到端研究流程（LangGraph 多代理 + evidence_synthesis + final_report_generation）

## 1. 这次分支开发的目的

近期端到端跑任务时暴露出三类问题：

1. 稳定性问题：日志中反复出现“局部证据抽取回退解析失败 / 批次超时无法继续拆分 / Context Optimization 报错 / supervisor/researcher tool_calls 缺失”等错误与失败分支，导致流程不顺畅、结果不稳定。
2. 时长问题：单次研究任务常见 40-60 分钟，重试链路过重，超时后继续多轮重试显著拉长尾延迟。
3. 报告质量问题：最终报告章节内容偏短（整体常在 1 万字符级），章节论证不够展开；Reference 章节可能重复；来源集合中出现明显不相关来源（例如 NASA 链接），降低可信度。

本分支的目标是：

- 让研究流程在“能跑完、少卡死、少无效重试”的前提下稳定交付；
- 将失败处理改为“轻量降级”而非“无限/重度重试”以控制总时长；
- 增加可用证据密度与报告正文长度，使每章更像“可交付的咨询式分析”，并约束引用与来源质量。

## 2. 端到端流程回顾（现状）

入口：`main_fastapi.py -> run_research_task -> research_app.ainvoke(...)`  
图：`clarify_with_user -> write_research_brief -> supervisor/researchers -> evidence_synthesis -> structured_findings_generation -> final_report_generation`

产物：

- 日志：`logs/*.log`（运行/调试）
- 报告：`research_outputs/*.txt`

## 3. 已定位的问题与根因（按影响面排序）

### 3.1 Context Optimization 报错：`'dict' object has no attribute 'research_topic'`

现象：日志大量出现

`[Context Optimization] Failed to optimize researcher context... 'dict' object has no attribute 'research_topic'`

影响：研究员上下文裁剪失效，导致 prompt 体积失控，进一步触发截断、超时和输出质量下降。

根因：context pruning 逻辑假设 state 为对象，但实际为 dict；属性访问导致异常，进而走 fallback “未优化上下文”分支。

处理：修复为兼容 dict state 的字段读取方式（避免属性访问），恢复 context pruning 工作。

### 3.2 报告重复生成（0314-3 的“两份报告”）

现象：同一次任务末尾生成两份报告文件，日志显示 final_report_generation 节点被执行两次。

影响：重复消耗 LLM 时间与费用；任务完成时间延长；最终产出混乱。

根因：LangGraph 路由配置有误，证据综合后的 goto 指向不稳定，导致回路再次进入 final_report_generation。

处理：修正 `evidence_synthesis` 的 routing，使其稳定流向 `structured_findings_generation -> final_report_generation`，避免二次触发。

### 3.3 证据归纳“批次超时且无法继续拆分”

现象：`ERROR - 证据归纳批次超时且无法继续拆分` 等。

影响：证据综合中断或退化，最终报告只能基于零散 notes 生成，缺少结构化事实支撑。

根因：reduce / 合并阶段在大输入下超时；拆分策略到达上限或拆分无效。

处理：引入更“快失败”的策略和代表性采样，避免深度递归拆分与长时间阻塞；对超时类失败倾向跳过或降级到更小输入。

### 3.4 报告过短（<= 10k 字符）且扩写不稳定

现象：`final_report_min_chars=22000` 已启用，但产出仍在 1 万字符左右；日志显示“正文偏短，启用扩写”，扩写后依旧偏短。

影响：交付内容不够细，章节信息密度偏低。

根因（叠加）：

- **证据“燃料”不足**：在 `0315-1` 中 evidence_synthesis 最终只保留 11 条 facts（全高置信），structured_findings 长度约 2966 字符，writer 缺少足够事实与段落素材。
- **扩写方式为“整篇重写”**：单次扩写依赖模型一次性输出更长正文，遇到模型输出上限或偏好时，扩写不一定达标。
- **References 分段识别不足**：当模型输出 `## References / 参考资料` 时，分段函数仅识别 `###` 版本，导致引用段重复附加，干扰“正文长度”判断与扩写输入质量。

处理：

- 已增加“最短正文长度 + 扩写轮次”的机制（触发扩写）；
- 已修复 References 分段识别：`split_sources_section()` 兼容 `## References / 参考资料` 与 `## References` 等变体，避免重复参考资料段落（对后续任务生效）。

### 3.5 搜索结果噪声大导致来源污染（NASA/无关 PubMed 等）

现象：`0315-1` 中对 “Solid Power 10 GWh ...” 的 JDCloud Baidu 搜索返回 NASA “Table of Contents / JPL Mobile Apps / Moon map”等明显不相关结果，但 URL 验证通过后被保留并进入 References。

影响：报告 References 出现离题来源，可信度显著下降；也会稀释 evidence_synthesis 的事实抽取质量。

根因：当前搜索结果处理只做了“URL 可访问性验证”，缺少“与 query/topic 的相关性过滤”。

处理：待实现（见第 5 节）。

## 4. `0315-1` 最新一次端到端（可忽略网络问题后）的结论

日志：`logs/0315-1.log`（约 2073 行）  
报告：`research_outputs/调研一下固态电池..._20260315_010033.txt`（约 10927 字符）

仍存在的问题：

1. write_research_brief 阶段模型调用超时并回退。
2. supervisor/researcher 存在 tool_calls 缺失，从文本恢复；部分 researcher/审查模型超时后走回退。
3. evidence_synthesis 检测到已有 evidence_facts 后直接跳过抽取，导致事实集很薄（total=11）。
4. 搜索结果相关性过滤缺失，NASA 等不相关来源进入 References。
5. 最终报告扩写执行了 1 轮，但仍未达到最小正文长度目标；且 References 章节重复（该次运行发生在 `split_sources_section` 修复之前）。
6. OUTPUT_DIRECTORY 指向 `/export/Logs/research_outputs`，在当前环境下只读，触发回退写入本地（非功能性错误，但会产生噪声告警）。

## 5. 下一步改造计划（紧贴你的诉求：更短时长 + 更长报告 + 更干净证据）

本分支下一轮要落地的改动（均以“不增加重试、优先轻量降级”为原则）：

1. 搜索结果相关性过滤：在 URL 验证前根据 query 的关键词对 title/snippet/url 评分，过滤明显离题结果（如 NASA press kit、PubMed 便秘等），保留 top-k 高相关来源。
2. evidence_synthesis “Top-up” 抽取：当已有 evidence_facts 数量不足（例如 < 40）时不应跳过抽取；改为从 `notes` 做抽取并代表性采样，快速补齐事实密度（同时设置硬上限与快速超时）。
3. 报告扩写从“整篇重写”改为“增量扩写”：模型每轮只输出“各章节补充段落”，由程序插入到对应章节末尾，避免单次输出上限导致扩写失败；通过多轮小步扩写保证正文达到目标长度。
4. 参考资料段去重与来源约束：修复分段识别已完成；后续会约束扩写不得引入新 URL，仅能使用 Reference List 编号。
5. 输出目录噪声：启动时自动选择可写目录或在不可写时不再打印 WARNING（可选）。

## 6. 风险与取舍（明确约束）

- 为了将端到端时长压到 20 分钟，部分步骤需要从“强一致/强重试”改为“可用优先/降级继续”。
- 增量扩写会带来 1-3 次额外 LLM 调用，但比长超时重试更可控，且能绕开单次输出上限。
- 相关性过滤是启发式的，可能误杀少量“标题不含关键词但正文相关”的结果；因此需要保底策略（若过滤后为空，则回退保留少量原结果）。

## 7. 附：关键文件索引

- 入口：`main_fastapi.py`
- 最终报告生成：`deep_researcher.py`（`final_report_generation`、References 分段、扩写逻辑）
- 证据综合：`modules/evidence_module.py`（事实抽取、聚类、coverage、facts 过滤）
- 搜索：`core/utils.py`（`tavily_search` 统一入口）、`tools/search.py`（JDCloud provider）

