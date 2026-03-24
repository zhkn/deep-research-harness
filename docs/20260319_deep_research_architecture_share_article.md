# 从开放式提问到可交付研究报告：一个 Deep Research Agent 的架构设计、流程分层与工程化实践

更新时间：2026-03-19  
适用范围：当前分支 `/private/tmp/risk-research-chain`  
目标读者：Agent 平台研发、AI 产品经理、研究型应用开发者、需要做内部技术/产品分享的同事

## 摘要

这篇文章介绍的是一个面向通用开放式研究任务的 Deep Research 系统。它不是简单的“搜索 + 总结”，也不是单轮问答增强，而是一条从用户原始问题出发，经过研究简报生成、监督式任务分解、并行子研究、证据综合、结构化发现和最终报告生成的完整研究链路。

这个系统的核心目标不是“尽可能多调几次模型”，而是解决一个更产品化的问题：

**当用户抛出一个范围开放、结构复杂、证据要求高的问题时，系统能否在有限时间内稳定交付一份可信、可读、可复用的研究报告。**

为了达成这个目标，系统采用了几条非常明确的设计原则：

1. 研究阶段与报告阶段分离。
2. supervisor 负责研究推进，researcher 负责子问题执行。
3. supervisor 保持摘要级上下文洁净，下游报告链路单独保留原始证据。
4. 任何关键节点都必须可观测、可测试、可 benchmark。
5. 优先解决“能否稳定交付”，再逐步抬升“报告有多强”。

文章会按以下顺序展开：

1. 这个项目要解决什么产品问题。
2. 当前系统的整体架构与主流程是什么。
3. 每个流程节点到底做什么，状态如何变化。
4. 这个系统里的关键概念是什么。
5. 架构为什么这样设计，它相比简单方案优越在哪里。
6. benchmark 与测试框架如何成为这套系统的一部分，而不是事后补丁。
7. 当前边界和下一阶段演进方向是什么。

## 1. 原始需求：我们到底在做什么产品

先不从实现细节出发，先回到原始需求。

用户并不是想要一个“会搜网页的聊天机器人”，而是想要一个可以承担研究工作的系统。这里的“研究”通常有几个特征：

- 问题开放，不是单一事实问答。
- 问题跨度大，往往同时包含技术、市场、政策、竞争、时间线等多个维度。
- 用户往往关心报告的完整性、结构性和可引用性，而不是一句话答案。
- 用户不一定把问题拆得很清楚，系统需要自己做一定程度的任务整理与研究路径规划。

例如，一个真实研究请求可能会同时要求：

- 判断某个技术什么时候能量产；
- 比较多家公司的路线和进度；
- 拆解供应链与地缘政治风险；
- 给出法规、专利、论文和公司披露的来源；
- 最终形成一份可以直接阅读的长报告。

这类需求如果交给传统单轮问答模型，通常会遇到三类问题：

1. 模型容易只回答它最有把握的一部分。
2. 模型很难稳定组织成长篇结构化输出。
3. 模型缺乏显式的“研究过程”，所以用户也无法判断它的结论是怎么来的。

因此，这个项目的真正产品定位是：

**把一次开放式研究任务，拆成一条可执行、可验证、可追踪的研究生产线。**

## 2. 总体架构：主图、子图与交付链路

当前系统由 [main_fastapi.py](/private/tmp/risk-research-chain/main_fastapi.py) 提供无状态服务入口，请求进入后调用 [core/graph.py](/private/tmp/risk-research-chain/core/graph.py) 编译出的 LangGraph 主图。

当前主图节点如下：

- `clarify_with_user`
- `write_research_brief`
- `research_supervisor`
- `evidence_synthesis`
- `structured_findings_generation`
- `delivery_decision`
- `final_report_generation`

这意味着系统不是“边搜边写”，而是显式地把研究分成了 3 个层次：

1. **研究规划层**：澄清、写 brief、决定接下来研究什么。
2. **研究执行层**：并发 researcher 做子问题研究，产出证据和摘要。
3. **交付生成层**：综合证据、结构化发现、决定交付模式、生成报告。

### 2.1 高层架构图

```mermaid
flowchart TB
    U[用户请求] --> A[/POST /api/v1/research/]
    A --> B[main_fastapi.py]
    B --> C[run_research_task]
    C --> D[core.graph.compile_graph]

    subgraph G[主图]
        G1[clarify_with_user]
        G2[write_research_brief]
        G3[research_supervisor]
        G4[evidence_synthesis]
        G5[structured_findings_generation]
        G6[delivery_decision]
        G7[final_report_generation]
        G1 --> G2 --> G3 --> G4 --> G5 --> G6 --> G7
    end

    D --> G
    G7 --> O1[report.txt / research_outputs]
    G7 --> O2[task_runs/...]
    G7 --> O3[logs/...]
```

### 2.2 子图结构图

主图中的 `research_supervisor` 不是普通函数，而是一个 supervisor 子图；其内部又会并发调用 researcher 子图。

```mermaid
flowchart LR
    S1[supervisor] --> S2[supervisor_tools]
    S2 --> S1
    S2 --> E[END]

    S2 -. 并发委派 .-> R1
    S2 -. 并发委派 .-> R2
    S2 -. 并发委派 .-> Rn

    subgraph R[researcher 子图]
        RQ[researcher]
        RT[researcher_tools]
        RV[review_research]
        RC[compress_research]
        RQ --> RT
        RT --> RQ
        RT --> RV
        RV --> RQ
        RV --> RC
    end
```

这层设计非常关键，因为它决定了两个核心边界：

- `supervisor` 负责决定“研究往哪里走”。
- `researcher` 负责决定“某个子问题怎么查、查到什么、怎么压缩后交上去”。

## 3. 主流程逐节点解析

下面按真实主图顺序，介绍每个节点的职责、输入、输出和设计意图。

## 3.1 `clarify_with_user`：澄清门，而不是默认打断用户

这个节点的职责不是“强制追问用户”，而是做一个澄清门。

它要解决的问题是：用户问题有时候确实存在关键歧义，但很多时候又不值得为了一个开放式研究任务反复打断用户。

所以当前设计遵循一个产品原则：

- 如果存在关键歧义，且不同理解会导致明显不同研究路径，允许澄清。
- 否则直接进入研究简报生成，不为了“形式上的完整”增加交互成本。

这也是为什么系统既支持澄清，又允许在配置中直接关闭澄清功能。

## 3.2 `write_research_brief`：把用户问题整理成可执行任务

用户原始问题往往是长自然语言，而且可能混合：

- 研究对象
- 目标时间线
- 关注维度
- 来源约束
- 报告格式要求
- 不允许自行假设的边界条件

`write_research_brief` 的职责，就是把这些自然语言要求压缩成一份研究简报。

这份简报并不是“用户问题摘要”，而是整个后续研究链路的工作说明书。它会成为：

- supervisor 的任务锚点
- topic drift 守门的判断基准
- 后续 benchmark 中 `research_brief_excerpt` 的重要观测点

系统在这里还保留了一个很重要的工程保护：

- 如果结构化 brief 生成失败，可以回退到 heuristic brief

也就是说，它优先追求“有一份可用 brief”，而不是“一定要拿到完美结构化输出”。

## 3.3 `research_supervisor`：研究总控，而不是直接写报告

这是整个系统最像“研究经理”的节点。

它的职责包括：

- 理解当前 brief
- 识别还缺哪些研究维度
- 选择需要派出的 researcher 类型
- 决定是否继续研究，或者结束研究
- 在每轮研究后基于已回收摘要继续规划下一步

当前实现里，supervisor 的核心特征有三个：

### 1. 它是串行推进的

这不是性能缺陷，而是研究问题本身决定的。  
supervisor 每一轮都要结合历史研究结果和缺口来判断下一步。这个阶段不能简单改成全并行流水线，否则容易出现：

- 子任务重复
- 子任务彼此冲突
- 研究方向漂移
- 无法判断什么时候可以收口

### 2. 它吃的是“摘要”，不是 researcher 原始搜索堆

这是一个非常重要的架构边界。

当前实现中，supervisor 接收到的 researcher 产物主要是 `compressed_research` 形成的 `ToolMessage`。  
原始 `raw_notes`、搜索结果全文、URL 列表会保留给下游 evidence/report 阶段使用，但不会直接塞回 supervisor prompt。

这保证了 supervisor 上下文相对干净，不会因为原始检索堆积而迅速膨胀。

### 3. 它有明确的守门能力

当前 supervisor 子图已经具备：

- brief 基础消息重建
- topic drift guard
- `ConductResearch` 参数归一化
- 无 tool call 时的重试收口
- 低信号轮次下的提前终止

这意味着它不只是“会规划”，而是承担了研究阶段最重要的输入约束职责。

## 3.4 `researcher` 子图：执行子研究，但必须把结果压缩后交回

researcher 子图内部通常包含：

- `researcher`
- `researcher_tools`
- `review_research`
- `compress_research`

它的职责链条非常清晰：

1. 根据 supervisor 给的子问题决定这一轮该调用什么工具。
2. 执行搜索或思考工具。
3. 对阶段性研究结果做 review。
4. 最终压缩成 `compressed_research` 交回 supervisor。

### 3.4.1 为什么 researcher 不是“搜完直接把原文交给 supervisor”

因为 supervisor 的职责是规划，而不是消化海量原始检索文本。

如果让 supervisor 直接看 researcher 原始搜索堆，会立刻出现两个问题：

- prompt 上下文迅速爆炸
- 研究状态变得难以归纳和对比

所以系统刻意把 researcher 的输出拆成两路：

- 一路是 `compressed_research`，回灌给 supervisor
- 一路是 `raw_notes / evidence_facts`，留给下游 evidence/report

这就是当前系统“摘要通道 + 原始证据通道”的双通道设计。

### 3.4.2 researcher 的内部保护机制

当前 researcher 已经具备一套比较完整的研究循环保护：

- 工具调用次数上限
- planning-only 回复识别
- 低信号搜索识别
- review gate
- repair 模式
- 压缩阶段原始证据累计

这意味着 researcher 不是“无脑搜索”，而是一个带有局部质量门的执行体。

## 3.5 `evidence_synthesis`：把研究资产变成可以写报告的证据结构

researcher 回来的东西仍然比较松散：

- `notes`
- `raw_notes`
- `evidence_facts`
- 各 researcher 的局部摘要

`evidence_synthesis` 的职责，就是把这些松散研究资产转成更适合后续阶段消费的结构。

当前它会产出一些关键对象：

- `evidence_summary`
- `coverage_matrix`
- `conflict_notes`
- `evidence_clusters`
- `section_coverage_ratio`
- `fact_source_count`
- `citation_candidate_count`
- `source_registry`

其中最关键的两个概念是：

### `evidence_clusters`

把多个相关事实和来源整理成更高层次的证据簇。  
这使得后续系统不必只在“句子级事实”上运转，而可以以主题簇为单位理解证据空间。

### `coverage_matrix`

描述“哪些章节/主题被哪些 cluster 覆盖”。  
它为后续的：

- delivery 决策
- section evidence pack
- report grounding

提供了桥梁。

如果没有这一层，最终报告只能直接消费散碎 facts，无法做更稳定的章节级 grounding。

## 3.6 `structured_findings_generation`：全局发现层

这个节点的职责，不是再写一版报告，而是形成一份更抽象的研究发现结构。

可以把它理解成介于：

- evidence 层
- final report 层

之间的一个“全局护栏”。

它当前的价值主要体现在：

- 把局部证据提升为全局判断框架
- 明确哪些范围可报告、哪些范围不应硬写
- 给后续 final report 提供 guardrails

同时，这一层也保留了工程现实主义：

- 当 evidence 太薄时，可以短路走 heuristic findings
- 不强行要求每次都拿到昂贵、完美的结构化输出

这使得系统更偏向“稳定交付”，而不是“每层都必须重度调用 LLM”。

## 3.7 `delivery_decision`：决定现在该怎么交付

这是近期架构里一个非常关键的新增节点。

在很多 Agent 系统里，“是否应该继续研究”和“现在是否已经适合生成标准报告”常常是隐式逻辑，埋在写作节点内部。

我们把这件事独立成了显式节点，其作用是：

- 在真正进入 final report 前，先判断当前证据条件
- 决定当前应该走什么交付模式
- 形成 `delivery_mode` 与 `report_contract`

当前系统保留两种主要交付模式：

- `standard_report`
- `bounded_report`

这个节点的价值在于，它把“研究阶段”和“交付阶段”的边界明确了。  
也就是说，系统不再只是“研究完了就开始写”，而是会先判断“现在配不配写成标准报告”。

## 3.8 `final_report_generation`：从证据资产到用户可读报告

这是整个系统最复杂、也最靠近用户的一层。

它当前已经不再是“单 prompt 写一整篇”，而是一条内部多阶段链路，主要包括：

- report contract / report plan
- 分章并行写作
- section-level grounding
- reference finalization
- verifier
- 增量扩写 / 长度修复

### 3.8.1 为什么 final report 需要这么复杂

因为最终报告阶段要同时解决几个互相冲突的问题：

- 报告要长、要完整
- 证据要能进正文
- 引用要可用
- 章节不能明显重复
- 不能一味靠重试

如果只做“整篇一次性写完”，这些要求很难同时成立。

### 3.8.2 当前 final report 的关键能力

当前系统已经具备一些很重要的能力：

- `report_contract` 与章节目标字数
- `section_evidence_packs`
- 章节级 citation enrichment
- coverage grounding
- monolithic repair fallback
- final report verification
- evidence gap report
- 章节级预算修复

也就是说，它已经开始从“整稿一次生成”演进成“契约式分章 + 整稿校验”的模式。

## 4. 系统里的核心概念

为了理解这套系统，下面这些概念需要特别说明。

## 4.1 Research Brief

研究简报，是把用户问题转化成“可执行研究任务”的中间层。  
它不是报告提纲，也不是搜索 query，而是整个系统的研究锚点。

## 4.2 Supervisor

研究总控，负责判断：

- 现在还缺什么
- 应该派谁去研究
- 什么时候该停止继续挖

## 4.3 Researcher

子研究执行体，负责：

- 调工具
- 搜索
- 局部分析
- review
- 压缩输出

## 4.4 Notes / Raw Notes / Compressed Research

这三个概念的区别非常重要：

- `notes`：供主图后续节点消费的摘要性研究材料
- `raw_notes`：保留给 evidence/report 的原始证据材料
- `compressed_research`：专门用于回灌给 supervisor 的压缩研究摘要

这三者的存在，正是为了在“上下文洁净”和“证据保真”之间取得平衡。

## 4.5 Evidence Facts / Evidence Clusters

- `evidence_facts` 是事实粒度
- `evidence_clusters` 是主题簇粒度

前者更细，后者更适合做章节级引用与 coverage 分析。

## 4.6 Coverage Matrix

把证据簇和报告主题连接起来的矩阵。  
它不是用户可见概念，但对工程上保证“证据进入正文”非常关键。

## 4.7 Structured Findings

是 evidence 与 report 之间的全局发现护栏。  
它帮助系统避免从零散 facts 直接跳到长报告。

## 4.8 Delivery Mode

当前交付模式，决定最终报告到底该按什么强度写。  
这让“标准报告”和“受限证据报告”有了显式边界。

## 4.9 Report Contract

报告契约，定义：

- 标题
- 章节
- 每章目的
- 每章目标长度
- 每章证据 key
- 每章必须覆盖内容

它是分章写作能够成立的基础。

## 4.10 Benchmark

不是单纯的“打分器”，而是整个项目的质量坐标系。  
它定义了什么叫：

- 流程正确
- 研究有效
- 报告可靠
- 交付可用
- 稳定且可控

## 5. 设计理念：为什么不是更简单，也不是更复杂

这套架构的设计理念，可以概括成 4 句话。

## 5.1 不把所有问题都推给一个大模型调用

单次超大 prompt 看起来简单，但对开放式研究任务并不稳定。  
我们选择把它拆成：

- brief
- planning
- local research
- evidence synthesis
- findings
- report

这是为了让系统能够分层治理，而不是为了“架构看起来很漂亮”。

## 5.2 supervisor 和 researcher 必须分工

如果没有 supervisor，系统就会退化成“多个搜索 worker 的松散拼装”。  
如果没有 researcher，supervisor 就会被迫直接处理细碎工具调用和长文本。

这两层分工的价值在于：

- supervisor 负责方向
- researcher 负责执行

这是把“研究”从单轮回答转成流程系统的关键。

## 5.3 上下文洁净与证据保真不能二选一

这是很多系统容易踩的坑：

- 如果只保留摘要，后面写报告时容易缺证据
- 如果把所有原始文本都往上游塞，规划层会很快失控

当前系统采用双通道：

- supervisor 看摘要
- downstream 保留原始证据

这正是为了同时满足两边。

## 5.4 先保证交付闭环，再提高“智能感”

从工程优先级看，稳定完成研究并交付一份可用报告，比做出一个在单点场景下很聪明的 agent 更重要。

所以当前很多设计都偏向：

- 显式状态
- 显式节点
- 显式 verifier
- 显式 benchmark

这不是保守，而是工程化产品必须走的路。

## 6. 技术优越性：这套架构相比常见方案强在哪里

下面不空谈“先进性”，只说几个具体优势。

## 6.1 相比单轮长问答：它有真实的研究过程

不是一次回答，而是：

- 有任务整理
- 有研究规划
- 有并发子研究
- 有证据综合
- 有最终交付

这使得它更适合复杂研究任务，而不是单事实问答。

## 6.2 相比简单 RAG：它不是“检索后直接写”

传统 RAG 更像：

- 找若干片段
- 拼进 prompt
- 让模型总结

而这套系统是：

- 先规划研究问题
- 再分方向找证据
- 再做 facts / clusters / coverage
- 再进入报告生成

也就是说，它的核心不是“上下文增强”，而是“研究过程增强”。

## 6.3 相比全并行 agent：它保留了研究管理能力

很多多 agent 系统喜欢一开始就把所有任务并发开满，但开放式研究并不适合这么做。

当前架构的优势是：

- 研究阶段保持 supervisor 主导
- 并发发生在 researcher 层
- 交付阶段再做受控并行写作

这让系统在效率和方向控制之间取得了更合理的平衡。

## 6.4 相比只看最终报告的系统：它可调试、可 benchmark、可回归

这条优势对真正做工程的人最重要。

当前系统已经具备：

- traceable supervisor/researcher/tool-call 链路
- benchmark 评分器
- benchmark suite
- manifest / baseline
- task artifacts

这意味着每次优化不是“感觉这次好一点”，而是可以被持续验证。

## 6.5 相比纯 prompt 工程：它有状态合同

当前 state 不只是消息传递，还承载：

- `research_brief`
- `coverage_matrix`
- `evidence_clusters`
- `structured_findings_payload`
- `delivery_mode`
- `report_contract`
- `report_verification`
- `execution_summary`

这让系统可以围绕显式合同演化，而不是把所有约束都埋在 prompt 里。

## 7. Benchmark 与测试框架：为什么它们是架构的一部分

这套系统的一个核心观点是：

**benchmark 和测试框架不是外围工具，而是主架构的一部分。**

原因很简单。  
多阶段 Agent 的很多问题，不会直接表现成程序异常，而会表现成：

- 错题研究
- 无证据长文
- 主题漂移
- 引用稀薄
- 正文过短
- 长尾超时

这些问题如果没有 benchmark，很容易被“报告看起来还行”掩盖。

当前系统已经形成了一条比较完整的质量闭环：

```mermaid
flowchart LR
    A[真实任务产物: log + report] --> B[benchmark_evaluator.py]
    B --> C[结构化评分 / hard fail]
    C --> D[benchmark_suite.py]
    D --> E[manifest / baseline compare]
    E --> F[回归决策 / 改造优先级]
```

### 7.1 benchmark 看什么

当前 benchmark 主要看：

- 流程正确性
- 研究有效性
- 报告可靠性
- 可交付性
- 稳定性与时长

并且显式识别：

- `research_topic_drift`
- `conduct_research_schema_mismatch`
- `zero_coverage_without_gap_mode`
- `unsupported_deterministic_claims`

### 7.2 测试看什么

测试不是只测 helper function，而是逐渐覆盖：

- state contract
- config defaults
- supervisor guard
- researcher loop guard
- evidence pipeline guard
- report verifier
- report parallel generation
- benchmark evaluator / suite

这保证了系统不只是“能跑”，而是“每层逻辑都能被锁住”。

## 8. 当前边界：哪些是已验证能力，哪些还在演进

这部分必须说清楚，否则技术分享会显得像“系统已经全部完成”。

### 8.1 已确认的能力

以下内容可以视为当前代码已经具备的能力：

- 主图分层明确
- delivery decision 已进入主图
- supervisor / researcher 双通道边界成立
- evidence facts / clusters / coverage 已成型
- final report 已支持分章写作、grounding、verifier
- benchmark / suite / baseline 已可运行
- task artifact 归档已可运行

### 8.2 已知仍在演进中的问题

以下问题并没有被彻底解决：

- 20 分钟内完成的约束仍然没有被硬性收口
- 某些 run 中 supervisor 仍可能空转或 topic drift
- final report 的长度控制仍在持续优化
- section grounding、coverage 与 section budget 的耦合还在完善
- 搜索结果质量与来源排序仍有提升空间

所以更准确的说法是：

**这套架构已经从“能跑通”进入“可工程化治理”的阶段，但还没有达到“所有复杂任务都稳定高质量完成”的终态。**

## 9. 从产品视角再看：为什么这套系统有分享价值

如果只从代码角度看，这个项目像是一套比较复杂的 LangGraph + 多模块系统。  
但从产品角度看，它真正有价值的地方在于：

它把“研究”这件事，从一次模型响应，变成了一条有角色分工、有过程约束、有证据中间层、有交付模式判断、有质量评估闭环的生产线。

这意味着它可以被用来支撑的不只是“回答问题”，而是更接近知识工作中的这些任务：

- 研究报告
- 行业扫描
- 技术路线对比
- 风险梳理
- 决策前信息整合

对于很多想做 Agent 产品的人来说，最大的误区是先问“怎么让模型更聪明”。  
这个项目给出的另一种路径是：

先把：

- 角色
- 流程
- 状态
- 证据
- 交付
- 评估

这些工程骨架立起来，再让模型在骨架上发挥。

## 10. 结语

Deep Research 系统的难点，从来不只是“模型够不够强”，而是：

当问题开放、证据复杂、链路很长时，系统还能不能保持方向、保留证据、稳定收口，并最终把这些研究资产组织成一份用户真正愿意阅读的报告。

当前这个项目给出的答案不是某个单点技巧，而是一套分层架构：

- 用 `research_brief` 锁定任务边界
- 用 `supervisor` 管理研究进度
- 用 `researcher` 并发执行子问题
- 用 `evidence_synthesis` 把松散研究资产结构化
- 用 `structured_findings` 提供全局护栏
- 用 `delivery_decision` 显式判断交付模式
- 用 `final_report_generation` 组织最终可读报告
- 用 benchmark 和测试框架把这一切变成可持续演进的工程系统

如果要用一句话概括这套架构的核心价值，那么就是：

**它不是把“研究”伪装成一次回答，而是把“研究”真正做成了一条可被设计、可被验证、可被持续优化的系统流程。**

## 附录：文中涉及的关键代码入口

- 服务入口：[main_fastapi.py](/private/tmp/risk-research-chain/main_fastapi.py)
- 主图编排：[core/graph.py](/private/tmp/risk-research-chain/core/graph.py)
- 状态合同：[core/state.py](/private/tmp/risk-research-chain/core/state.py)
- supervisor 子图：[modules/supervisor_module.py](/private/tmp/risk-research-chain/modules/supervisor_module.py)
- researcher 子图：[modules/researcher_module.py](/private/tmp/risk-research-chain/modules/researcher_module.py)
- 主流程实现：[deep_researcher.py](/private/tmp/risk-research-chain/deep_researcher.py)
- 证据综合：[modules/evidence_module.py](/private/tmp/risk-research-chain/modules/evidence_module.py)
- 报告工具函数：[report_generation_utils.py](/private/tmp/risk-research-chain/report_generation_utils.py)
- benchmark 评分器：[benchmark_evaluator.py](/private/tmp/risk-research-chain/benchmark_evaluator.py)
- benchmark suite：[benchmark_suite.py](/private/tmp/risk-research-chain/benchmark_suite.py)
