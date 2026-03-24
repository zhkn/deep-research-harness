# 从“看日志修 Bug”到“用 Benchmark 驱动 Agent 迭代”

副标题：Deep Research Agent 的评测体系、测试框架与工程化演进实践

## 摘要

这篇文章总结了我们在 Deep Research Agent 项目上的一段非常典型、也非常具有代表性的工程演进过程：系统已经具备完整的 `planning -> tool use -> evidence synthesis -> final report` 链路，但每次真实任务运行后，团队仍然只能靠人工读日志、凭经验判断“这次是不是比上次好一点”。这种方式在单轮调试时勉强可用，但一旦问题开始跨阶段传播，就会迅速失控。

我们最终没有继续沿着“出现一个问题就修一个点”的路径往前走，而是先停下来，定义了一套可执行的 benchmark 与测试框架。它的核心不是追求一个看起来很聪明的“大一统评分器”，而是给整个 Agent 项目建立一套稳定的质量坐标系：什么叫流程正确，什么叫研究有效，什么叫报告可靠，什么叫故障可降级。只有在这套坐标系成立之后，后续所有重构、修复与优化才有共同的验收线。

文章会重点回答 6 个问题：

1. 为什么多阶段 Agent 项目不能只看最终文本。
2. 我们的项目架构是什么，故障为什么会在链路中被放大。
3. benchmark 的设计原则、评分模型和样本体系是如何落地的。
4. 评测器、批量跑分器、baseline 快照与 parser 修正是怎么实现的。
5. 测试框架为什么必须和 benchmark 一起设计，而不是事后补。
6. 这套方法对其他做 Agent 的团队有什么可复用价值。

如果要把这篇文章压成一句话，那么就是：

**Agent 项目真正稀缺的，不是“更强的模型评委”，而是一套能稳定约束迭代方向的工程化质量坐标系。**

## 1. 问题定义：为什么这个项目必须先做 Benchmark

这个项目的入口很简单：FastAPI 接收研究请求，LangGraph 驱动完整研究流程，最终输出一份长报告。问题在于，系统的复杂度并不在 API 层，而是在研究链路本身。

我们在真实运行中反复遇到过以下问题：

- `supervisor` 在失败后会改写研究目标，导致后续子任务围绕错误主题展开；
- `ConductResearch` 在不同轮次中出现 `topic` 和 `research_topic` 混用，造成 schema 不一致；
- `researcher` 已经识别出“搜索无有效结果，应该转为证据缺口说明”，但最终报告阶段并没有正确降级；
- 结构化发现、证据簇和最终长报告之间，存在“有文字、无证据锚定”的断层；
- 最终报告会在只有 0 到 1 条可用引用时，仍然输出大量年份、概率、成本、排名等确定性结论；
- 系统为了“稳”，一度倾向于增加重试和扩写，结果把端到端时长拉到 40 分钟甚至 1 小时。

这些问题的共同点在于：它们都不是单点 bug，而是跨阶段传播的结构性问题。

一个典型坏链路通常长这样：

1. `supervisor` 一次重试失去原始 brief 约束；
2. `researcher` 开始围绕错误子任务搜索；
3. evidence 层拿到的事实要么很稀薄，要么根本不对应原始问题；
4. final report 仍然会根据“有一点内容”继续写成长文；
5. 用户看到的是一份结构完整、语言正式、但研究主题已经错位或者证据链非常薄弱的报告。

这也是为什么只看最终文本会非常危险。因为在很多情况下，最终文本的“完成度”恰恰会掩盖上游流程已经坏掉的事实。

因此，我们把第一个工程目标从“继续修流程”改成了“先定义什么叫达标”。换句话说，我们先做 benchmark，而不是先做更多 patch。

## 2. 项目架构：系统是如何运行的，问题又是如何传播的

### 2.1 服务层与主图结构

当前系统由 [main_fastapi.py](/private/tmp/risk-research-chain/main_fastapi.py) 暴露无状态服务接口，请求进入后会构造配置，调用 [core/graph.py](/private/tmp/risk-research-chain/core/graph.py) 编译出的 LangGraph 主图。

主图节点顺序是稳定的：

- `clarify_with_user`
- `write_research_brief`
- `research_supervisor`
- `evidence_synthesis`
- `structured_findings_generation`
- `final_report_generation`

从系统设计上看，这是一条典型的“前段规划、中段研究、后段综合与写作”的分层链路。

### 2.2 我们项目的运行架构图

下面这张图画的是当前项目的高层运行架构，而不是 benchmark 架构。它回答的是“一个真实任务从入口到输出会经过哪些模块”。

```mermaid
flowchart TB
    U[Client / 调用方] --> A[/POST /api/v1/research/]
    A --> B[main_fastapi.py]
    B --> C[run_research_task]
    C --> D[core.graph.compile_graph]

    subgraph G[Deep Research 主图]
        G1[clarify_with_user]
        G2[write_research_brief]
        G3[research_supervisor]
        G4[evidence_synthesis]
        G5[structured_findings_generation]
        G6[final_report_generation]
        G1 --> G2 --> G3 --> G4 --> G5 --> G6
    end

    D --> G

    subgraph S[Supervisor 子图]
        S1[supervisor]
        S2[supervisor_tools]
        S1 --> S2 --> S1
    end

    subgraph R[Researcher 子图]
        R1[researcher]
        R2[researcher_tools]
        R3[review_research]
        R4[compress_research]
        R1 --> R2
        R2 --> R1
        R2 --> R3
        R3 --> R1
        R3 --> R4
    end

    G3 -.委派多个任务 .-> S
    S -.并发调用 .-> R

    G6 --> O1[research_outputs/...]
    G6 --> O2[logs/...]
    G6 --> O3[AutoBots 上传，可选]
```

这张图有两个设计特点。

第一，`research_supervisor` 和 `researcher` 都是子图，而不是简单函数节点。  
这意味着很多问题不是“一次调用失败”，而是“子图内部循环逻辑退化”。比如主题漂移、工具调用错配、重复搜索、ResearchComplete 吞正文，都会在子图内部发生。

第二，`final_report_generation` 离用户最近，但离根因最远。  
如果前面四层已经偏了，最后一层再怎么优化 prompt，也很难把系统拉回正确轨道。这也是我们后来坚持把 benchmark 输入设计成“日志 + 报告双输入”的原因。

### 2.3 子图分工：为什么这个项目天然需要分层评测

`supervisor` 子图的职责是规划和委派。它决定要不要继续研究、研究哪个子问题、并发开几个 researcher、何时停止。  
`researcher` 子图的职责是执行工具调用、做局部研究、审查质量、压缩成可被上游消费的研究资产。  
`evidence_synthesis` 负责把松散的 `notes/raw_notes/evidence_facts` 整理成事实簇、摘要、coverage 结构。  
`structured_findings_generation` 尝试生成更全局的发现结构。  
`final_report_generation` 则负责把研究资产变成用户可读的报告。

如果只看最终报告，就等于把上述 5 层全部压扁成一个黑盒。而我们过去的事故已经证明，这么做的代价很高。

### 2.4 故障传播路径与 Benchmark 采点：为什么一个小问题会在末端被放大

这个系统真正棘手的地方，不是“某个节点偶尔失败”，而是“失败会顺着链路继续传递，最后变成一份看似完整但其实不可信的报告”。因此，benchmark 不能只盯最终文本，必须沿着故障传播路径布点。

下面这张图把两件事画在一起：一是故障如何传播，二是 benchmark 在哪里采点。

```mermaid
flowchart LR
    A[research_brief] --> B[supervisor]
    B --> C[researcher / tools]
    C --> D[evidence_synthesis]
    D --> E[structured_findings]
    E --> F[final_report]

    B -.主题漂移 / tool call 异常.-> X1[错题研究]
    C -.空搜索 / schema 错误 / state 丢失.-> X2[研究资产变薄]
    D -.低 coverage / 弱事实簇.-> X3[证据锚定不足]
    E -.结构化发现超时 / 空结构.-> X4[全局护栏缺失]
    F -.继续扩写 / 未正确降级.-> X5[像真的，但证据链不硬]

    B --> T1[[Tap: topic / retries / tool_calls]]
    C --> T2[[Tap: search errors / fact sources / raw notes]]
    D --> T3[[Tap: coverage ratio / evidence clusters]]
    E --> T4[[Tap: structured findings status]]
    F --> T5[[Tap: title / section count / references / body refs]]

    T1 --> G[benchmark_evaluator.py]
    T2 --> G
    T3 --> G
    T4 --> G
    T5 --> G
    G --> H[hard fail / score / baseline compare]
```

最典型的三条传播链仍然是：

| 起点故障 | 中间放大机制 | 末端表现 |
| --- | --- | --- |
| `supervisor` 主题漂移 | researcher 围绕错误主题工作，evidence 仍被正常整理 | 最终报告结构完整，但研究的是错题 |
| 搜索全空 / 来源极薄 | evidence 层仍形成少量 notes，writer 被 prompt 驱动扩写 | 长报告像真的，但引用和 coverage 极低 |
| schema 错误 / state 丢字段 | 子图局部崩溃，后续节点仍尝试继续 | evidence-gap、长报告、失败文本混杂 |

也正是因为传播路径清晰，我们才把 benchmark 的 hard-fail 重点压在：

- `research_topic_drift`
- `conduct_research_schema_mismatch`
- `zero_coverage_without_gap_mode`
- `unsupported_deterministic_claims`

这些信号不是“报告小瑕疵”，而是系统性可靠性问题。

## 3. Benchmark 设计：不是给系统打一个总分，而是建立质量坐标系

### 3.1 设计原则

我们在设计 benchmark 时，刻意避免了两个方向。

第一，不把它做成“更复杂的人工 review”。  
如果每次还是要靠人解释一大段日志，那它就不是真正的回归系统。

第二，不把它做成“纯 LLM-as-a-judge”。  
LLM judge 在评文本语义时很有价值，但对当前这种结构性问题，规则与日志信号更稳定、更容易复现。

我们最终采用的是第三条路线：**真实样本 + 结构化规则 + baseline compare**。

### 3.2 评价目标

我们把目标正式化成 6 个一级目标：

- 流程正确性
- 研究有效性
- 报告可靠性
- 报告可交付性
- 时长可控
- 故障可降级

这 6 个目标并不是抽象口号，而是直接映射到了 [benchmark_evaluator.py](/private/tmp/risk-research-chain/benchmark_evaluator.py) 的评分逻辑里。

### 3.3 评分模型

当前评分器把结果拆成 5 个显式维度，并叠加 hard-fail 规则：

| 维度 | 分值 | 核心信号 |
| --- | ---: | --- |
| `process_correctness` | 20 | topic drift、schema mismatch、supervisor tool call 稳定性 |
| `research_effectiveness` | 20 | fact sources、搜索 schema 错误、研究资产扎实度 |
| `report_reliability` | 25 | citation candidates、coverage ratio、低证据断言率 |
| `deliverability` | 20 | 标题、章节、参考资料区、正文长度、内部口吻 |
| `stability_latency` | 15 | 端到端时长、超时、重复生成、evidence-gap 模式 |

这套设计背后的工程考虑是：Agent 项目里很多问题不能靠一个总分掩盖掉。  
例如一篇报告总分 80，但如果研究主题已经漂移，那它仍然应该是一票否决。

### 3.4 Hard Fail 机制

当前显式 hard-fail 原因包括：

- `research_topic_drift`
- `conduct_research_schema_mismatch`
- `insufficient_references`
- `zero_coverage_without_gap_mode`
- `unsupported_deterministic_claims`
- `missing_references_section`
- `empty_references`
- `internal_report_tone`

这套 hard-fail 机制有一个很现实的作用：它能把“格式还行但本质不对”的输出拦下来。

### 3.5 样本体系：为什么我们先用真实坏样本

理论上，benchmark 应该覆盖 A/B/C/D 四类任务。但在当前阶段，我们优先固化的是已经发生过的真实事故样本，因为它们最能代表系统真实弱点。

当前样本矩阵如下：

| task_id | 类别 | 角色 | 当前分数 | 当前状态 | 代表性问题 |
| --- | --- | --- | ---: | --- | --- |
| `0316-1` | B | 近似合格基线 | 86 | 非 hard fail | coverage 偏低、时长偏长 |
| `0316-2` | B | 近似合格基线 | 90 | 非 hard fail | coverage 仍低于理想线 |
| `0316-5` | C | 信息缺口降级失败反例 | 51 | hard fail | 应该 evidence-gap，却生成高断言长文 |
| `0317-1` | D | 主题漂移 + 零来源长文 | 43 | hard fail | 主题漂移、无引用却强写 |
| `0317-2` | D | 稀薄引用 + 错误主题报告 | 43 | hard fail | 引用稀薄、内部口吻、主题错误 |
| `0317-3` | D | ConductResearch schema 错误 | 44 | hard fail | schema 错误、research topic missing |

这个矩阵的真正价值，不在于“样本数多”，而在于它区分了三种不同层级的问题：

- B 类样本回答“系统有没有明显退化”；
- C 类样本回答“失败时能不能正确降级”；
- D 类样本回答“流程前段是不是已经坏掉了”。

### 3.6 当前 baseline 快照

当前 [benchmark_baseline_20260317.json](/private/tmp/risk-research-chain/benchmark_baseline_20260317.json) 中记录的 suite 结果是：

- `task_count=6`
- `hard_fail_count=4`
- `average_total_score=59.5`

按 topic group 聚合如下：

| topic_group | task_ids | avg_score | hard_fail_count | 解释 |
| --- | --- | ---: | ---: | --- |
| `solid_state_battery_20260316` | `0316-1, 0316-2` | 88.0 | 0 | 近似合格基线组，用于观察是否明显退化 |
| `solid_state_battery_20260316_gap_mode` | `0316-5` | 51.0 | 1 | 降级失败组，用于推动 evidence-gap 修复 |
| `solid_state_battery_20260317` | `0317-1, 0317-2, 0317-3` | 43.33 | 3 | 流程硬失败组，用于守住主题漂移与 schema 底线 |

如果只看一个总平均分，这个框架其实并不好用。真正有意义的是看组间差异，因为不同组代表的是不同层级的能力边界。

## 4. 实现：评测器、批量跑分器、样本清单与 baseline 如何协同工作

### 4.1 总体实现闭环

benchmark 不是一个独立脚本，而是一组互相协作的组件。它们的关系如下：

```mermaid
flowchart LR
    A[真实运行任务] --> B[logs/...]
    A --> C[research_outputs/...]
    B --> D[benchmark_evaluator.py]
    C --> D
    D --> E[单任务结构化结果]
    E --> F[benchmark_suite.py]
    G[benchmark_manifest.json] --> F
    F --> H[summary / json / markdown]
    H --> I[benchmark_baseline_20260317.json]
    I --> J[compare-markdown]
    J --> K[重构优先级 / 版本回归 / 技术复盘]
```

这个设计的关键点是：benchmark 不直接“评模型”，而是评真实运行留下来的真实产物。

### 4.2 `benchmark_evaluator.py`：为什么必须同时解析日志与报告

单任务评测器做了两件事：

1. 从日志中提取流程信号；
2. 从报告中提取交付信号。

前者包括：

- `citation_candidates`
- `fact_sources`
- `coverage_ratio`
- `supervisor_no_toolcall_retries`
- `research_topic_missing_count`
- `evidence_gap_mode`
- `duplicate_report_flag`
- `drift_topics`

后者包括：

- `title`
- `section_count`
- `reference_count`
- `body_reference_count`
- `has_references_section`
- `contains_internal_marker`
- `main_body_chars`

这也是为什么我们没有采用“只看最终文本”的评测方式。  
例如 `0317-3` 的错误，本质是 `ConductResearch` schema 和研究流程前段的问题；如果只看报告文本，很难准确定位根因。

### 4.3 `benchmark_suite.py`、baseline 与 parser 校正：为什么 compare 比 summary 更重要

批量跑分器的表面职责是汇总 manifest，但真正改变开发方式的是 compare。

在没有 compare 的时候，团队讨论通常是：

> 我觉得这次加了一个 guard，应该好了。

而在 baseline compare 存在之后，讨论会被迫变成：

> 我预期 `0316-5` 会从 `zero_coverage_without_gap_mode` 转成 evidence-gap 输出，而且 `0316-1/0316-2` 不应该被误伤。

前者是感觉，后者是可验证假设。  
[benchmark_manifest.json](/private/tmp/risk-research-chain/benchmark_manifest.json) 负责定义“评哪些样本”，[benchmark_baseline_20260317.json](/private/tmp/risk-research-chain/benchmark_baseline_20260317.json) 负责冻结“和哪个版本比”，两者一起构成了整个框架的稳定锚点。

框架落地后，我们很快又遇到第二个现实问题：如果 parser 本身不稳，团队会被“伪退化”带偏。最典型的两次修正如下：

| 样本 | 修正前 | 修正后 | 修正原因 |
| --- | --- | --- | --- |
| `0316-1` | `82` 分，`hard_fail=True` | `86` 分，`hard_fail=False` | 漏识别 `### 参考资料`，误判 `missing_references_section` |
| `0316-2` | `85` 分 | `90` 分 | 标题和章节被 anchor 与单行压缩格式污染，交付性评分被低估 |

这组数据说明了一个很容易被忽视的事实：**评测器稳定性本身也是工程质量的一部分。**

同样地，主题漂移检测也没有被做成一个“聪明但不可复现”的黑盒。我们采用的是一层轻量语义规则：从日志中提取 `research_brief_excerpt` 与 `ConductResearch` 的 `research_topic/topic`，再做 token overlap，把低重叠任务收进 `drift_topics`。这套规则已经能稳定抓住当前最危险的两类坏样本：

- 固态电池任务被改写成“数据可追溯性六条铁律”；
- 固态电池任务被改写成“startup ecosystem trends”。

它不是强语义模型，但在当前工程阶段更稳、更容易解释，也更适合做回归门禁。

## 5. 测试框架：为什么 benchmark 工具也必须被 benchmark

### 5.1 测试不是补充品，而是质量坐标系的一部分

如果 benchmark 工具本身会误判，那它就会把团队带偏。  
因此我们没有把测试只放在主流程代码上，而是把 benchmark 工具链本身也纳入正式回归。

当前测试框架分成三层：

```mermaid
flowchart TD
    A[纯函数 / 解析层测试] --> B[评测器与 suite 逻辑测试]
    B --> C[与主流程 guard 相连的回归测试]

    A1[标题 / 章节 / 引用解析]
    A2[topic drift 信号抽取]
    A3[evidence-gap 判定]
    B1[evaluate_files]
    B2[run_suite]
    B3[baseline compare]
    C1[report parallel guards]
    C2[evidence-gap entry]
    C3[monolithic repair 条件]

    A --> A1
    A --> A2
    A --> A3
    B --> B1
    B --> B2
    B --> B3
    C --> C1
    C --> C2
    C --> C3
```

这种分层带来的直接收益是：一旦某条测试失败，我们能大致知道问题在 parser、suite 聚合逻辑，还是在主流程 guard。

### 5.2 当前测试覆盖规模

当前和 benchmark 直接相关的测试规模如下：

| 测试集合 | 数量 | 作用 |
| --- | ---: | --- |
| `tests/test_benchmark_evaluator.py` | 9 | 约束 evaluator 的日志/报告解析与评分 |
| `tests/test_benchmark_suite.py` | 10 | 约束 manifest、suite、compare、临时样本路径 |
| `tests/test_report_parallel_generation.py` | 26 | 约束最终报告 guard，与 benchmark 发现的问题联动 |
| 合计 | 45 | 覆盖 benchmark 及其关键连接带 |

这 45 条测试并不意味着“已经覆盖所有 Agent 行为”，但它们足以保证三件关键事情：

- benchmark 工具不会因常见格式噪声而频繁误判；
- baseline compare 可以稳定工作；
- `0316-5` 这类 benchmark 暴露出的结构问题，已经被反向绑定到主流程 guard。

### 5.3 运行开销：为什么这套框架适合高频回归

很多团队担心 benchmark 会拖慢开发反馈，但当前这套框架的成本非常低，因为它主要处理本地文件，不依赖联网和外部模型调用。

当前测得的本地数据如下：

| 项目 | 当前值 | 说明 |
| --- | ---: | --- |
| suite 样本数 | 6 | 当前 manifest 中的真实历史样本数 |
| 相关回归测试数 | 45 | benchmark + suite + report guard |
| `benchmark_suite.py` 平均运行时间 | `91.10 ms` | 连续 5 次本地测得平均值 |
| baseline compare 输出时间级别 | `< 1 s` | 对当前规模几乎可忽略 |

这意味着它非常适合嵌入日常开发节奏：

- 改一处规则；
- 立即跑 suite；
- 立即看 compare；
- 再决定是否继续改。

它不是一个“夜里跑一小时的大回归”，而是一个高频、小步、快速反馈的开发辅助系统。

## 6. 结果、经验与下一步：这套方法真正改变了什么

### 6.1 它改变的不是几条规则，而是整个讨论方式

这套框架落地后，团队讨论质量问题的方式发生了明显变化。

以前我们会问：

- 这次是不是看起来好多了？
- 为什么报告又短了？
- 为什么这次没崩但感觉不太对？

现在我们直接看：

- 有没有 hard fail；
- 是哪类 hard fail；
- 哪个 topic group 退化了；
- 哪些样本 expectation met；
- baseline compare 的 delta 是多少。

“感觉”被替换成了“结构化判断”，这本身就是一个工程层面的进步。更重要的是，它还能减少错误优化方向。没有 benchmark 的时候，团队很容易因为“报告太短”就继续扩写，因为“超时”就继续加重试，因为“引用少”就机械地插更多 `[1][2][3]`。这些动作看起来都合理，但实际上经常会把系统带向更长、更慢、更难解释的方向。

benchmark 的价值恰恰在于，它强迫团队先回答“问题属于哪一层”。`0316-5` 告诉我们，问题不是“报告不够长”，而是“该降级却没降级”；`0317-2` 告诉我们，问题不是“章节还不够细”，而是“研究主题已经漂移，后面写得再完整也没有意义”。

### 6.2 如果你要在别的 Agent 项目里复刻这套框架

如果你也在做带有 planning、tool use、evidence synthesis、final answer 这类多阶段链路的 Agent，我建议按下面顺序搭建，而不是一开始就做大而全的平台：

1. 先挑 3 条最典型的真实坏样本。
2. 先写单任务 evaluator，而不是先写大平台。
3. 一旦能稳定打分，就立刻冻结 baseline。
4. 用 benchmark 样本而不是主观印象来排序重构优先级。
5. 把 benchmark 本身也纳入测试。

这套顺序的核心，不是追求“工具完整”，而是尽快建立一条稳定的质量闭环。很多团队失败，不是因为他们不懂评测，而是因为他们过早引入平台、数据库、可视化和 LLM judge，反而把最关键的质量坐标系推迟了。

### 6.3 当前边界、下一步与几个常见反模式

这套框架已经可以阶段性收口，但边界仍然很明确：

- 当前还缺一个真正“信息缺口被正确降级且可交付”的 C 类正向样本；
- topic drift 检测仍是轻量启发式规则，不是强语义对齐模型；
- `coverage_ratio`、正文长度下限、章节数下限等阈值，后续还需要结合更多样本继续校准。

如果继续往前做，我会优先推进三件事：

1. 引入 C 类正向样本，补齐样本结构。
2. 引入更强的 topic alignment 检测，增强 brief 与子任务的一致性判断。
3. 把 benchmark 结果接入更正式的开发门禁，而不只是本地回归工具。

对应地，也有几条应该刻意避开的反模式：

- 不要把 benchmark 做成“更复杂的人工 review”。
- 不要在第一版里把所有问题都交给 LLM-as-a-judge。
- 不要只保留失败样本，不保留近似正常样本。
- 不要还没把 evaluator/suite 跑通，就急着上 CI、数据库和可视化平台。

这些反模式的共同点是：它们都会在系统还没有稳定质量坐标系之前，提前引入额外复杂度。

## 结语

这次 benchmark 与测试框架建设，真正改变的不是“多了几个 JSON 和 pytest”，而是整个项目的迭代方式。

我们从一种典型的 Agent 调试模式：

- 看日志；
- 猜问题；
- 修一处；
- 再跑一次；
- 再看日志；

转向了一种更稳定的工程模式：

- 先定义质量目标；
- 用真实历史样本固化 benchmark；
- 用 baseline 冻结当前水平；
- 每次改动都对 benchmark 与测试框架负责；
- 用结果而不是感觉来驱动下一轮重构。

如果要把一句话送给所有正在做 Agent 的工程师，我会选这句：

**Agent 项目最怕的不是 bug 多，而是没有统一的质量坐标系。**

一旦 benchmark 和测试框架落地，很多原本混乱的问题，就会开始自动排队。

## 附：当前落地文件

- 评测标准文档：[docs/20260317_benchmark_and_evaluation_framework.md](/private/tmp/risk-research-chain/docs/20260317_benchmark_and_evaluation_framework.md)
- 优先级文档：[docs/20260317_benchmark_driven_refactor_priorities.md](/private/tmp/risk-research-chain/docs/20260317_benchmark_driven_refactor_priorities.md)
- 技术文章（本文）：[docs/20260317_agent_benchmark_and_test_framework_article.md](/private/tmp/risk-research-chain/docs/20260317_agent_benchmark_and_test_framework_article.md)
- 单任务评测器：[benchmark_evaluator.py](/private/tmp/risk-research-chain/benchmark_evaluator.py)
- 批量跑分器：[benchmark_suite.py](/private/tmp/risk-research-chain/benchmark_suite.py)
- 样本清单：[benchmark_manifest.json](/private/tmp/risk-research-chain/benchmark_manifest.json)
- baseline 快照：[benchmark_baseline_20260317.json](/private/tmp/risk-research-chain/benchmark_baseline_20260317.json)
- benchmark 测试：[tests/test_benchmark_evaluator.py](/private/tmp/risk-research-chain/tests/test_benchmark_evaluator.py)
- suite 测试：[tests/test_benchmark_suite.py](/private/tmp/risk-research-chain/tests/test_benchmark_suite.py)
- 报告 guard 测试：[tests/test_report_parallel_generation.py](/private/tmp/risk-research-chain/tests/test_report_parallel_generation.py)
