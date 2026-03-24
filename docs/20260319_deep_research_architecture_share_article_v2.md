# 从一个开放问题到一份研究报告：Deep Research Agent 的架构、流程与一次真实任务拆解

更新时间：2026-03-19  
适用范围：当前分支 `/private/tmp/risk-research-chain`  
目标读者：Agent 平台研发、AI 产品经理、研究型应用开发者、对多阶段智能体系统感兴趣的工程师

## 摘要

很多人第一次接触 Deep Research 系统时，会把它理解成“会搜索的聊天机器人”。这个理解不算错，但远远不够。它真正要解决的，不是“查到几个网页并总结一下”，而是如何把一个开放式问题稳定地转成一条可执行、可验证、可追踪的研究流程，最后交付一份结构完整、证据可追溯、用户愿意读的研究报告。

这篇文章介绍的，就是这样一套系统。它当前运行在 [main_fastapi.py](/private/tmp/risk-research-chain/main_fastapi.py) 这个入口之上，以 LangGraph 为流程编排底座，把一次研究任务分成：

- 任务澄清
- 研究简报生成
- 研究规划与委派
- 并行子研究
- 证据综合
- 结构化发现
- 最终报告生成

这条链路的价值，不在于“节点很多”，而在于每一层都有明确职责，而且每一层都能被日志、测试和 benchmark 观察到。换句话说，这不是一个“看起来很聪明”的大 prompt，而是一条可以被工程化治理的研究生产线。

## 1. 产品问题：我们为什么需要这样一套系统

先不谈代码，先谈原始需求。

真实用户提出的研究问题，通常不像数据库查询那样规整。一个问题里往往会同时包含：

- 研究对象
- 时间线
- 对比维度
- 来源偏好
- 风险约束
- 报告格式要求

例如，用户可能会一次性要求系统：

- 判断某项技术什么时候接近量产；
- 比较多个国家和公司的进度；
- 给出扩产时间线、融资额、法规约束和供应链风险；
- 优先引用公司披露、论文 DOI 和政府公告；
- 最后输出一份中文长报告，但图表术语保持英文原词。

这样的任务，单轮问答模型通常会暴露三类问题：

1. 只回答最容易的一部分，无法稳定覆盖全部研究维度。
2. 缺乏显式研究过程，用户不知道结论是怎么来的。
3. 长文本输出容易出现“像报告，但证据链不够硬”的情况。

因此，这个系统要解决的产品问题不是“回答问题”，而是：

**把一次开放式研究任务，转成一个可执行、可收敛、可交付的研究流程。**

## 2. 总体架构：系统是怎样被分层的

当前系统的入口是 [main_fastapi.py](/private/tmp/risk-research-chain/main_fastapi.py)。服务收到请求后，会把用户的原始问题交给 [core/graph.py](/private/tmp/risk-research-chain/core/graph.py) 编译出的主图执行。

主图当前包含 7 个主节点：

- `clarify_with_user`
- `write_research_brief`
- `research_supervisor`
- `evidence_synthesis`
- `structured_findings_generation`
- `delivery_decision`
- `final_report_generation`

先解释两个后面会反复出现的词。

`supervisor` 可以理解成“研究总控”或“研究经理”。它不负责直接查资料，而是负责决定现在该研究什么、该派谁去研究、什么时候继续、什么时候收口。  
`researcher` 可以理解成“子研究员”或“执行型研究代理”。它负责真正调用搜索工具、阅读局部资料、形成阶段性结论，再把结果压缩后交回给 supervisor。

换句话说，这套系统天然是分层的：

- 上层负责规划
- 中层负责执行
- 下层负责综合和交付

如果再往上抽象一层，可以把它概括成一种“三层研究控制架构”。

最上层是 **研究控制层**。这一层由 supervisor 主导，负责理解研究目标、判断研究进度、识别缺口，并决定下一步该把注意力投向哪里。它不直接沉到原始证据细节里，而是尽量只处理压缩后的研究结果，因此更像一个控制面，而不是执行面。

中间层是 **研究执行层**。这一层由 researcher 组成，负责把 supervisor 的抽象研究意图翻译成可执行动作，例如调用搜索工具、切换查询策略、做局部 review、判断是否已经足够形成阶段性结论。它的特殊价值在于，researcher 不是简单的 worker，而是一个“语义变压器”：向上，它把原始研究过程压缩成 supervisor 能持续消费的摘要；向下，它又把搜索结果、局部判断和证据线索沉淀成 notes、raw notes、facts 等更结构化的研究资产。

最下层是 **证据与交付层**。这一层不再关心“接下来研究什么”，而是关心“已经得到的材料能否支撑最终报告”。这里会把散碎研究内容收敛成 facts、clusters、coverage、structured findings 和 report contract，再决定当前到底适合生成标准报告，还是更受边界约束的报告。

如果只看职责划分，这套架构很像一个自上而下的分层系统；但如果看信息流，它其实也是双向耦合的：上层给出研究意图，中层把意图变成动作，下层把动作结果沉淀成证据资产，再反过来为上层提供更干净的研究状态。researcher 之所以关键，就是因为它恰好站在“规划语言”和“证据语言”的中间，承担了上传下达的转换职责。

### 2.1 三层研究控制架构图

```mermaid
flowchart TB
    subgraph L1[研究控制层]
        S[Supervisor\n研究总控 / 控制面]
    end

    subgraph L2[研究执行层]
        R[Researcher\n执行体 / 语义变压器]
    end

    subgraph L3[证据与交付层]
        E1[Evidence Synthesis\nfacts / clusters / coverage]
        E2[Structured Findings]
        E3[Delivery Decision]
        E4[Final Report]
        E1 --> E2 --> E3 --> E4
    end

    S -->|下达研究意图 / 子问题 / 优先级| R
    R -->|上传压缩研究摘要\ncompressed_research| S
    R -->|下沉证据资产\nnotes / raw_notes / facts| E1
```

这张图想表达的不是“层级越多越高级”，而是三件事：

1. supervisor 负责控制研究方向，不直接处理原始证据细节；
2. researcher 不是单纯执行器，而是上层规划语言和下层证据语言之间的转换器；
3. evidence、findings、delivery、report 共同组成一个相对独立的交付底盘，让报告生成不必直接暴露在松散搜索结果之上。

### 2.2 高层流程图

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
    G7 --> O1[report.txt]
    G7 --> O2[task_runs/...]
    G7 --> O3[logs/...]
```

### 2.3 子图关系图

主图中的 `research_supervisor` 本身并不是一个简单函数，而是一个 supervisor 子图；这个子图在执行时，还会并发调起多个 researcher 子图。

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

从架构上看，这个设计有两个非常重要的好处：

第一，它把“研究方向控制”和“信息搜集执行”分开了。  
第二，它给了系统一个天然的压缩边界：researcher 不需要把所有原始搜索结果都交给 supervisor，而是可以先做局部压缩。

## 3. 一次任务是怎么跑完的：逐节点讲解

下面按主图顺序解释每个节点。为了让第一次接触这个领域的读者不被术语绊住，文中会在第一次出现概念时顺带解释它。

## 3.1 `clarify_with_user`：澄清门，而不是默认打断用户

这个节点的目标不是“尽量多问用户几句”，而是判断：当前任务是否存在关键歧义，以至于继续往下走会走错整条研究路径。

这背后的产品判断是：

- 如果问题确实模糊到会影响研究路线，就应该澄清。
- 如果问题已经足够明确，就不应该为了“流程完整”打断用户。

因此，这个节点更像一道澄清门，而不是一段默认交互。

## 3.2 `write_research_brief`：把原始问题整理成研究简报

`research_brief` 这个词在系统里非常关键。它不是普通摘要，而是整条研究链路的“任务说明书”。

研究简报会把用户原始问题中的这些内容尽量收敛成可执行表达：

- 研究对象是什么
- 目标时间窗口是什么
- 重点关心哪些维度
- 来源优先级是什么
- 哪些内容不能自行假设

为什么这个节点重要？因为后面很多关键守门都会依赖它，例如：

- supervisor 判断子任务有没有跑偏
- topic drift 检测
- benchmark 判断最终研究是否仍围绕原问题

当前系统在这里也保留了一个非常实用的工程保护：如果结构化 brief 生成失败，它会回退到 heuristic brief。  
这意味着系统更强调“先保证有一份可用的研究锚点”，而不是“必须拿到最完美的结构化输出”。

## 3.3 `research_supervisor`：研究总控，负责推进，不直接查资料

research supervisor 是整个系统里的研究总控。它有点像一个研究经理，不自己下场做所有资料检索，而是根据当前研究进展，决定下一步该让哪些 researcher 去补什么方向。

它做的典型决策包括：

- 现在还缺哪些研究维度
- 哪些问题可以并发拆出去
- 哪些子问题需要 quantitative researcher，哪些更适合 qualitative researcher，哪些需要 market researcher
- 是继续深挖，还是可以收口

这里又会出现几个重要概念。

`quantitative researcher` 指偏向数值、指标、量化数据的子研究员。  
`qualitative researcher` 指偏向政策、机制、论证结构的子研究员。  
`market researcher` 则更偏市场、竞争、商业化节奏或产业链研究。

### 为什么 supervisor 必须串行推进

很多人看到“多 agent”会自然想到全并行。但 supervisor 这层恰恰不能简单并行化。

因为 supervisor 每一轮都要基于“前一轮研究已经补到了哪里、还有哪些空白、哪些证据彼此冲突”来决定下一步。这种流程天然依赖历史上下文，所以它更像滚动研究计划，而不是批处理流水线。

### 为什么 supervisor 不直接吃 researcher 的原始搜索结果

这正是当前架构一个非常核心的设计点。

如果 supervisor 直接消费 researcher 的原始网页片段、长搜索结果和 URL 堆，会立刻出现两个问题：

- 上下文很快膨胀，规划层失去稳定性
- 研究进度难以被压缩成可比较的状态

因此当前系统设计成：

- supervisor 看 researcher 的压缩摘要
- 原始证据留给下游 evidence/report 阶段

也就是说，系统不是“只保留摘要”，而是做了双通道设计：

- **摘要通道**：给 supervisor 保持规划上下文洁净
- **证据通道**：给后续报告保留原始证据材料

## 3.4 `researcher` 子图：执行子问题研究，但必须交压缩结果

researcher 子图是系统真正“下场查资料”的地方。  
它通常包含四个子节点：

- `researcher`
- `researcher_tools`
- `review_research`
- `compress_research`

### 3.4.1 `researcher`

这个节点负责理解 supervisor 交下来的子任务，并决定这一轮要不要调用工具、调用什么工具。

### 3.4.2 `researcher_tools`

这里是真正执行工具调用的地方。  
当前最常见的是搜索工具，比如 `tavily_search`，也可能包括 `think_tool` 这样的思考型工具。

`think_tool` 可以理解成一个显式思考动作，它不直接产生外部资料，而是让 researcher 先整理当前已知情况、判断下一步要不要换一个搜索角度。

### 3.4.3 `review_research`

review 的目标不是“把 researcher 再总结一遍”，而是对局部研究质量做门控。例如：

- 当前结果是不是太空
- 有没有明显跑偏
- 是否已经足够进入压缩

### 3.4.4 `compress_research`

这是 researcher 子图里特别重要的一层。它会把当前子研究得到的局部材料压缩成 `compressed_research`，再交回 supervisor。

为什么这一步必须存在？因为 supervisor 不能反复消费大段原始搜索材料，否则很快就会变成一个上下文爆炸的大 prompt。

### researcher 输出里的几个关键对象

这里第一次出现 3 个很容易混淆的概念。

`compressed_research`：专门交给 supervisor 的压缩研究摘要。  
`notes`：供主图后续节点消费的摘要性研究材料。  
`raw_notes`：更接近原始证据的材料，保留给 evidence 综合和最终报告用。

这三者的并存，正是为了平衡两件彼此冲突的事：

- supervisor 的上下文要干净
- 下游报告又不能丢证据

## 3.5 `evidence_synthesis`：把松散研究资产综合成证据结构

当多个 researcher 子图都返回结果之后，系统手里拿到的是一批比较松散的研究资产：

- 局部摘要
- 原始证据片段
- 局部事实

这时候如果直接去写报告，问题会很大，因为这些材料粒度不统一，也没有章节层面的组织结构。

所以系统会进入 `evidence_synthesis`。这个节点负责把松散材料整理成更适合写报告的证据结构。

它会产生几个关键对象。

### `evidence_facts`

`fact` 是“事实单元”。  
在这个系统里，fact 通常是一条可被独立引用的具体信息，比如：

- 某公司披露了什么指标
- 某篇论文报告了什么结果
- 某法规提出了什么阈值

可以把 fact 理解成“最小可用研究事实”。

### `evidence_clusters`

`cluster` 是“证据簇”。  
它不是一条事实，而是一组围绕同一主题的 facts 和来源的聚合。例如：

- 商业化时间判断相关的一组事实
- 某技术路线验证进展相关的一组事实
- 某地缘政治风险相关的一组事实

fact 更细，cluster 更适合后续做章节级论证。

### `coverage_matrix`

`coverage_matrix` 可以理解成“章节主题和证据簇之间的映射矩阵”。  
它回答的问题是：哪些章节应该由哪些 cluster 来支撑。

这个对象对后面的报告 grounding 非常关键。  
如果没有它，系统就只能把所有证据粗暴塞给写作模型，而不知道哪一章该吃哪一包证据。

### 其他关键输出

这个节点还会产出：

- `evidence_summary`
- `conflict_notes`
- `section_coverage_ratio`
- `fact_source_count`
- `citation_candidate_count`
- `source_registry`

其中 `source_registry` 可以理解成“来源注册表”，它是最终参考资料区的重要基础。

## 3.6 `structured_findings_generation`：在证据和报告之间加一层全局护栏

如果从 researcher 直接跳到 final report，系统很容易出现一种问题：

有很多局部事实，但缺少全局判断结构。最后写出来的内容可能很长，却像是把局部材料拼在一起，而不是一份真正的研究报告。

因此，系统在 evidence 之后又加入了一层 `structured_findings_generation`。

这里的 `structured_findings` 可以理解成“结构化发现”。它不是最终报告，也不是简单摘要，而是一个更高层次的发现层，用来告诉最终报告：

- 现在有哪些全局发现已经相对可靠
- 哪些范围可以写
- 哪些范围只能条件式表达
- 哪些范围属于明显的信息缺口

这层的价值在于，它给最终报告加了一层“全局护栏”，避免系统从散碎证据直接跨到长文。

## 3.7 `delivery_decision`：在写报告之前先决定“该怎么交付”

这是当前架构中比较关键的一个新增节点。

很多系统都有一个常见问题：研究一结束，就默认进入标准长报告生成。  
但实际上，并不是每一次 run 都已经具备写一份标准报告的条件。

因此，当前系统把“怎么交付”独立成了一个显式决策节点。

这里会出现一个非常重要的概念：`delivery_mode`。

`delivery_mode` 指当前任务最终应该采用哪种交付模式。当前系统主要保留两种：

- `standard_report`：证据条件足够，适合写标准报告
- `bounded_report`：证据边界明显，需要更克制、边界更清楚的报告

这个节点的价值在于，它把“研究阶段”和“交付阶段”的边界明确化了。  
系统不再只是“研究完就写”，而是先判断“现在配不配写成标准报告”。

## 3.8 `final_report_generation`：把研究资产变成用户能读的报告

这是整个系统里最复杂的一层，因为它要同时解决：

- 结构完整
- 长度足够
- 引用可用
- 证据进正文
- 不要胡编强断言
- 不要把补写写成补丁感很重的小节

当前这一层已经演化成一条内部多阶段链路，而不再是“一个 prompt 一次写完”。

它内部主要包含：

- report contract / report plan
- 分章并行写作
- 章节级 evidence pack
- 章节级 citation enrichment
- coverage grounding
- verifier
- 扩写与长度修复
- 章节级预算修复

这里再解释两个关键概念。

`report_contract` 是“报告契约”。它定义了标题、章节、每章目的、目标长度、证据 key 和必须覆盖内容。  
`section_evidence_pack` 是“章节证据包”。它会把某一章真正相关的 evidence clusters、facts 和引用编号整理出来，尽量让写作模型只吃与本章有关的证据，而不是吞下整份全局材料。

这两层一起决定了 final report 已经不再只是“整稿一次生成”，而是在逐步变成“契约式分章写作 + 整稿校验”。

## 4. 典型一次任务是怎么跑完的：一个真实案例拆解

为了避免这篇文章太抽象，下面直接用一次真实任务做案例拆解。  
这里选的是 [logs/0319/1.log](/private/tmp/risk-research-chain/logs/0319/1.log) 对应的一次运行，以及对应归档目录 [task_runs/20260318/007](/private/tmp/risk-research-chain/task_runs/20260318/007)。

先说明边界：这次 run 不是完美成功样本，后半段仍暴露了主题漂移、耗时过长和报告偏短的问题。但也正因为如此，它更能说明“这套系统真实是怎么工作的”。

### 4.1 用户问题进入系统

这次任务的核心要求包括：

- 判断到 2030、2035、2040 年固态电池三条路线的 readiness
- 比较中、日、韩、美、欧五方公司与国家
- 要扩产时间线、融资额、供应链风险
- 要十种关键元素的需求增量与集中度
- 要回收闭环成熟度和法规时间表

也就是说，这不是单一事实问题，而是一个跨技术、市场、供应链、政策和资源的开放式研究任务。

### 4.2 `write_research_brief` 把问题变成研究锚点

系统先把这段长用户输入整理成研究简报。  
后面的 benchmark 也能看到这份 brief 摘要，例如这次 run 的 `research_brief_excerpt` 就保留了完整研究目标。

它的意义很直接：后面不管 supervisor 派出多少 researcher，都应该围绕这份 brief。

### 4.3 `research_supervisor` 开始拆任务

接着，supervisor 会把大任务拆成多个子任务，例如：

- 技术路线 readiness
- 扩产时间线与融资额
- 十种关键元素需求增量
- 供应链中断概率
- 回收闭环与法规时间表

这一步的典型风险是 topic drift，也就是 supervisor 后面是否仍围绕原 brief 派任务。  
这次 run 的 benchmark 之所以最终打出 `research_topic_drift`，就是因为后续有一部分子任务已经开始明显收缩成“关键元素专题”，偏离了原始问题的完整范围。

### 4.4 researcher 并发启动，开始子研究

一旦 supervisor 派出任务，多个 researcher 就会并发执行。  
这次日志里可以清楚看到不同 researcher 的角色和轨迹，例如 quantitative researcher、qualitative researcher、market researcher 各自跑不同子题。

在 benchmark 里，这类运行会被重建成 researcher trace summary，例如：

- 哪个 researcher 调了多少次 `tavily_search`
- 哪个 researcher 调了多少次 `think_tool`
- 哪个 researcher 最终有没有完成

这一步的价值，是把“多个 researcher 混在一起的日志”重新拉回到一条条可读链路。

### 4.5 `evidence_synthesis` 收敛成证据资产

到了 evidence_synthesis 阶段，流程不再只是堆 researcher 摘要，而是开始做事实抽取、证据簇整理和 coverage 计算。

从这次日志看，证据收集其实并没有失败。相反，它已经收到了不少可用来源：

- `citation_candidates=35`
- `fact_sources=24`
- 前面的搜索 trace 也显示累计 URL 已经很多

这一步说明：后半段的问题，不是“没搜到东西”，而是“搜到的东西没有被完全正确组织进最终报告”。

### 4.6 `structured_findings_generation` 与 `delivery_decision`

这一步会先把 evidence 提升成更全局的 findings，再决定当前到底走什么交付模式。

从 [logs/0319/1.log](/private/tmp/risk-research-chain/logs/0319/1.log) 可以看到，这次已经进入了 `standard_report`，而不是 evidence gap：

- `mode=standard_report`
- `coverage_ratio=0.80`

这说明系统当时的判断是：“当前证据条件足够生成标准报告。”

### 4.7 `final_report_generation` 分章写作

接下来，系统进入了分章并行写作：

- `1. 执行摘要`
- `2. 现状与关键事实`
- `3. 商业化时间判断`
- `4. 领先参与者与竞争格局`
- `5. 风险与不确定性`
- `6. 结论与建议`

日志还显示，各章其实都拿到了本地引用包，而且大多数章节的 `local_refs/body_refs` 并不为 0。  
这意味着，这次报告偏短，并不是因为 final report 完全没吃到证据。

### 4.8 为什么最后报告还是短

真正的问题出现在后半段整稿校验。

日志显示：

- 分章稿写完以后，整稿 coverage grounding 仍然偏弱
- 系统因此切到了整稿修复
- 然后又做了两轮扩写
- 最后仍然只有不到 9000 字

也就是说，这次任务的问题并不是“没有分章写作”，而是：

1. 分章之后的整稿 grounding 仍然不够稳；
2. 主题漂移让一部分收集到的信息没有真正服务原始问题；
3. 当时版本里，章节预算还没有被真正当成章节级硬目标来兜底。

这也是我们后来继续补“章节级预算修复”的原因。

### 4.9 这个案例说明了什么

这个案例的最大价值，在于它清楚展示了：这套系统不是一个“要么成功、要么失败”的黑盒。

它会经历这些具体阶段：

- 先把问题整理成 brief
- 再由 supervisor 分解
- researcher 并发找证据
- evidence 层把材料结构化
- delivery 决定能不能写标准报告
- final report 分章写作、grounding、扩写、校验

而且每个阶段都可能成为性能瓶颈、质量瓶颈或稳定性瓶颈。  
这正是为什么我们必须用 benchmark 和测试框架来观察它，而不是只看最终那份报告。

## 5. 为什么这套架构比简单方案更有优势

这套系统不是为了“设计复杂而复杂”。它的优势主要体现在下面几个方面。

## 5.1 相比单轮长问答，它有真实研究过程

单轮长问答更像一次大回答。  
而当前系统把研究拆成：

- 任务整理
- 研究规划
- 子问题执行
- 证据综合
- 结构化发现
- 最终交付

这使得系统更适合复杂研究任务，而不是只适合回答单点问题。

## 5.2 相比简单 RAG，它不是“检索后直接写”

传统 RAG 通常是：

- 找到若干片段
- 拼进上下文
- 让模型总结

而当前系统强调的是“研究过程增强”：

- 先拆问题
- 再查资料
- 再抽事实
- 再聚成证据簇
- 再形成全局发现
- 最后再写报告

因此它更接近真实研究工作，而不是“检索增强回答”。

## 5.3 相比全并行多 agent，它保留了研究管理层

很多多 agent 系统喜欢一开始就把任务全拆开并行跑满。  
当前系统没有这么做，而是保留了一个串行推进的 supervisor 层。

好处是：

- 研究方向不会失控
- 子任务重复率更低
- 更容易判断什么时候该收口

这是一种更偏研究管理、而不是偏吞吐优先的架构选择。

## 5.4 相比只看最终文本的系统，它更可调试、可评估、可回归

这条优势对工程实践非常关键。

当前系统已经具备：

- task artifact 归档
- trace 日志
- benchmark evaluator
- benchmark suite
- manifest / baseline compare
- 定向测试

这意味着每次优化都可以被量化，而不是靠“感觉这次好像顺一点了”。

## 6. 为什么 benchmark 和测试框架不是附属品，而是架构的一部分

做多阶段 Agent 最危险的错觉之一是：只要最终报告看起来像回事，系统就算成功了。

但真实情况恰恰相反。  
很多最危险的问题，恰好会伪装成“看起来还挺像真的”：

- 研究主题已经漂移
- 引用很少，但正文很长
- evidence gap 却输出强断言长文
- 搜索其实拿到了证据，但证据没有进入正文

这些问题，如果没有 benchmark 和测试框架，很难被稳定发现。

当前这套系统已经把 benchmark 做成了主架构的一部分：

- [benchmark_evaluator.py](/private/tmp/risk-research-chain/benchmark_evaluator.py) 负责单任务评分
- [benchmark_suite.py](/private/tmp/risk-research-chain/benchmark_suite.py) 负责批量回归
- [benchmark_manifest.json](/private/tmp/risk-research-chain/benchmark_manifest.json) 定义样本集
- [benchmark_baseline_20260317.json](/private/tmp/risk-research-chain/benchmark_baseline_20260317.json) 负责基线对比

这套体系的意义在于，它让我们能明确回答：

- 这次是不是 topic drift
- 这次是不是 zero coverage
- 这次是不是 unsupported deterministic claims
- 这次是不是报告虽然成了，但根本不可靠

换句话说，benchmark 不是展示层，而是系统演进的约束层。

## 7. 当前边界：哪些能力已经成立，哪些仍在演进

为了让这篇文章保持诚实，这里必须明确区分两类内容。

### 7.1 当前代码已经成立的能力

从当前代码和测试可以确认，系统已经具备：

- 主图分层
- supervisor / researcher 双层研究结构
- 研究摘要通道与原始证据通道分离
- evidence facts / evidence clusters / coverage matrix
- delivery decision
- final report contract、分章写作、grounding、verifier
- benchmark / suite / baseline
- task artifact 自动归档

### 7.2 仍在持续优化的部分

以下部分并没有被完全解决：

- 20 分钟内完成的时长约束尚未被硬性收口
- 某些任务中 supervisor 仍可能空转或 topic drift
- final report 的长度与章节预算还在持续优化
- 搜索结果质量、来源排序与引用密度仍有提升空间
- 章节 coverage 和最终正文 grounding 的耦合还在收紧

所以更准确的描述不是“系统已经完全成熟”，而是：

**它已经从一个能跑通的原型，进入了一个可被工程化治理、可持续演进的阶段。**

## 8. 结语

Deep Research Agent 的难点，从来不只是模型够不够强，而是：

当问题开放、证据复杂、链路很长时，系统还能不能保持方向、保留证据、稳定收口，并最终把这些材料组织成一份用户真正愿意阅读的研究报告。

当前这个项目给出的答案，不是某个单点 prompt 技巧，而是一套分层架构：

- 用 `research_brief` 锁定问题边界
- 用 `supervisor` 管理研究进度
- 用 `researcher` 并发执行子问题
- 用 `evidence_synthesis` 组织证据
- 用 `structured_findings` 提供全局护栏
- 用 `delivery_decision` 决定交付模式
- 用 `final_report_generation` 组织最终可读报告
- 用 benchmark 和测试框架把整套系统纳入工程闭环

如果要用一句话概括这套系统的价值，那么就是：

**它不是把“研究”伪装成一次回答，而是把“研究”真正做成了一条可以被设计、被验证、被持续优化的系统流程。**

## 附录：文中涉及的关键代码入口

- 服务入口：[main_fastapi.py](/private/tmp/risk-research-chain/main_fastapi.py)
- 主图编排：[core/graph.py](/private/tmp/risk-research-chain/core/graph.py)
- 状态合同：[core/state.py](/private/tmp/risk-research-chain/core/state.py)
- 主流程实现：[deep_researcher.py](/private/tmp/risk-research-chain/deep_researcher.py)
- supervisor 子图：[modules/supervisor_module.py](/private/tmp/risk-research-chain/modules/supervisor_module.py)
- researcher 子图：[modules/researcher_module.py](/private/tmp/risk-research-chain/modules/researcher_module.py)
- 证据综合：[modules/evidence_module.py](/private/tmp/risk-research-chain/modules/evidence_module.py)
- 报告工具函数：[report_generation_utils.py](/private/tmp/risk-research-chain/report_generation_utils.py)
- benchmark 评分器：[benchmark_evaluator.py](/private/tmp/risk-research-chain/benchmark_evaluator.py)
- benchmark suite：[benchmark_suite.py](/private/tmp/risk-research-chain/benchmark_suite.py)
