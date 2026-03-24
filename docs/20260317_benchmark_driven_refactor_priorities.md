# Benchmark-Driven Refactor Priorities

## 背景

当前 benchmark 已形成三层样本结构：

- `B` 类近似合格基线：`0316-1`、`0316-2`
- `C` 类信息缺口降级失败反例：`0316-5`
- `D` 类流程硬失败反例：`0317-1`、`0317-2`、`0317-3`

这些样本足以反推当前分支的代码改造优先级，不再需要靠零散日志阅读来决定先修哪里。

## P0：信息缺口任务必须正确降级

### 对应 benchmark

- `0316-5`

### 失败画像

- researcher/supervisor 已明确识别“公开搜索无有效结果，应停止空转并输出证据缺口/线索说明”
- 最终报告阶段仍未进入 `evidence_gap` 模式
- 结果是 `0 refs / 1 fact source / coverage_ratio=0.00` 的情况下仍输出高断言长文

### 对应代码位置

- [report_generation_utils.py](/private/tmp/risk-research-chain/report_generation_utils.py)
- [deep_researcher.py](/private/tmp/risk-research-chain/deep_researcher.py)

### 改造目标

- `0 refs + 极少 fact sources + 明确搜索失败痕迹` 时，必须直接进入 evidence-gap mode
- 不允许把“原始上下文里出现过 URL”误当作“存在可交付证据”

### 完成标准

- `0316-5` 未来应从 `zero_coverage_without_gap_mode` 失败，转为正确 evidence-gap 输出
- 允许分数不高，但不应再生成“像真的但无证据”的确定性长文

## P1：流程正确性守门，防止主题漂移

### 对应 benchmark

- `0317-1`
- `0317-2`
- `0317-3`

### 失败画像

- supervisor 在失败/重试后丢失原始 brief
- 子任务被改写为无关主题或错误 schema
- 最终报告围绕错误主题展开，即使文笔完整也不可交付

### 对应代码位置

- [modules/supervisor_module.py](/private/tmp/risk-research-chain/modules/supervisor_module.py)
- [modules/researcher_module.py](/private/tmp/risk-research-chain/modules/researcher_module.py)
- [core/state.py](/private/tmp/risk-research-chain/core/state.py)

### 改造目标

- supervisor 重试时保留原始 research brief 与上下文约束
- ConductResearch 参数必须在发起前通过统一 schema 归一化
- 若子任务与 brief 语义明显失配，应在进入 researcher 前被拦截

## P2：证据锚定不足时的修复路径要可信

### 对应 benchmark

- `0316-9`（已知历史坏样本，未纳入当前 baseline）
- `0317-2`

### 失败画像

- source registry 里已有 citation candidates / fact sources
- 章节局部锚定失败或 coverage 过低
- 系统继续输出正文，或者只做表面修补，最终引用极稀薄

### 对应代码位置

- [deep_researcher.py](/private/tmp/risk-research-chain/deep_researcher.py)
- [modules/evidence_module.py](/private/tmp/risk-research-chain/modules/evidence_module.py)

### 改造目标

- `section evidence pack` 与 `coverage grounding` 要优先解决“有证据但没映射上”
- 只有在真正无可用来源时才走 evidence-gap；有来源时应先走“整稿修复/章节重写”

## P3：近似合格样本的质量抬升

### 对应 benchmark

- `0316-1`
- `0316-2`

### 当前状态

- 非硬失败
- 但覆盖率分别只有 `0.11`、`0.27`
- 时长仍接近或略超目标上限

### 对应代码位置

- [deep_researcher.py](/private/tmp/risk-research-chain/deep_researcher.py)
- [report_generation_utils.py](/private/tmp/risk-research-chain/report_generation_utils.py)

### 改造目标

- 在不牺牲稳定性的前提下，提高 coverage 与正文引用密度
- 降低无意义扩写与过长链路带来的总时长

## 当前执行顺序

1. 先修 `P0`，让 `0316-5` 类任务正确降级
2. 再修 `P1`，把主题漂移与 schema 错误拦在流程前段
3. 再做 `P2`，解决 evidence-rich run 的章节锚定与整稿修复
4. 最后优化 `P3`，提升近似合格样本的覆盖率与时长
