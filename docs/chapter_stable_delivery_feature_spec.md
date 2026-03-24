# Feature Spec: Chapter-First Stable Delivery Pipeline

## 1. Background and Goal

当前 `final_report_generation` 已具备并行分章、整稿回退、章节扩写、整稿长度修复等能力，但在证据稀薄或模型不稳定时，仍可能出现：

1. 重试层级混杂（章节失败直接触发整稿回退）。
2. 章节错误判定偏隐式（靠若干分散 if 条件）。
3. 降级提示词缺少统一结构化模板。
4. 整稿级重写触发过重，影响稳定时延目标（20–40 分钟）。

本 feature 的目标是把最终报告写作稳定性升级为：

- **章节优先调度**：先保证每章可交付，再拼接整稿。
- **章节规则化判错**：统一、可测试、可观测。
- **章节级降级模板**：失败时按层级降级，不立即整稿回退。
- **最小化重试逻辑**：限制尝试次数，优先局部修复，整稿重写仅末级兜底。

并兼容现有 benchmark 与 test 框架。

---

## 2. Non-Goals

1. 不改变 research/evidence 上游流程。
2. 不重写现有 `delivery_decision` 判定标准。
3. 不引入新的外部依赖。

---

## 3. Design Overview

### 3.1 Chapter Scheduling Strategy

在现有 `generate_parallel_report` 基础上强化章节调度：

1. 继续沿用 `Report Contract`（summary + middle parallel + conclusion）。
2. 每个章节采用统一 attempt 计划：
   - Attempt-1: `normal`
   - Attempt-2: `compact`
   - Attempt-3: `simplified`
3. 章节 attempt 完全耗尽后，才允许章节级 deterministic fallback；
   仅在“关键章节失败+fallback 也失败”时才触发整稿路径回退。

### 3.2 Chapter Error Rules (统一判定)

定义 `evaluate_section_quality`：

输入：
- section body
- write mode (`summary|parallel|conclusion`)
- minimum chars
- minimum citations
- local evidence reference count

输出：
- `passes: bool`
- `reasons: list[str]`
- `metrics`

核心规则：
1. `section_body_too_short`: 正文长度不足。
2. `section_missing_required_citations`: 有本地证据时，引用数低于阈值。
3. `section_contains_url`: 章节仍出现 URL。
4. `section_process_tone_detected`: 出现“补充分析/以下继续/附加说明”等过程化口吻。

### 3.3 Degradation Prompt Template

增加统一降级模板生成器 `build_section_degradation_prompt_block(level, language_is_chinese)`，用于拼接到 section prompt 末尾。

降级层级：
- `normal`: 现有规则，不附加降级块。
- `compact`: 缩减叙述跨度，优先事实链和边界。
- `simplified`: 明确只保留“事实-机制-边界-结论”四段框架。

模板要求：
1. 保留章节标题边界。
2. 禁止 URL。
3. 引用仅数字编号。
4. 禁止过程话语。
5. 证据不足时直接写“公开来源不足/暂无公开数据”。

### 3.4 Minimal Retry Redesign

新增配置（默认偏稳态）：

1. `final_report_section_max_attempts=3`
2. `final_report_section_min_chars=900`
3. `final_report_allow_global_length_rewrite=false`

策略：
1. 每章最多 3 次（normal/compact/simplified）。
2. 每章失败后先做章节级 fallback，不触发整稿重写。
3. 整稿长度修复（full rewrite）仅在配置打开时执行。

---

## 4. Implementation Plan

### 4.1 Configuration

文件：`core/configuration.py`

新增字段：
- `final_report_section_max_attempts: int = 3`
- `final_report_section_min_chars: int = 900`
- `final_report_allow_global_length_rewrite: bool = False`

### 4.2 Report Utility Layer

文件：`report_generation_utils.py`

新增：
1. `build_section_degradation_prompt_block(...)`
2. `evaluate_section_quality(...)`

### 4.3 Final Report Generation Flow

文件：`deep_researcher.py`

改造点：
1. `generate_section_body` 支持 `degrade_level` 参数并拼接降级提示块。
2. 新增 `generate_section_body_with_attempts`：
   - 按 degrade level 重试
   - 每轮执行统一质量判定
   - 输出日志：章节 attempt / 失败原因 / 采用层级
3. `generate_middle_section` 和 terminal section 统一调用该函数。
4. 整稿长度修复分支受 `final_report_allow_global_length_rewrite` 控制。

### 4.4 Benchmark Integration

文件：`benchmark_evaluator.py`

新增日志指标解析：
- `section_retry_count`
- `section_simplified_degrade_count`
- `section_quality_fail_count`

用于评估“是否在章节级稳定收敛，而非整稿反复回退”。

### 4.5 Tests

新增/更新测试：

1. `tests/test_configuration_defaults.py`
   - 验证新配置默认值和 runnable config 覆盖。

2. `tests/test_report_parallel_generation.py`
   - `evaluate_section_quality` 判错规则。
   - 降级 prompt block 内容契约。

3. `tests/test_benchmark_evaluator.py`
   - 新日志指标解析覆盖。

---

## 5. Rollout & Risk

### 5.1 Rollout

- 默认启用章节级重试上限与降级层级。
- 默认关闭整稿长度重写（可配置开启）。

### 5.2 Risks

1. 章节最小字数过高可能导致局部失败率上升。
2. 降级过强可能损失文采。

缓解：
- 通过配置可调 `final_report_section_min_chars`。
- 仅在失败后进入 compact/simplified，首轮保持 normal。

---

## 6. Acceptance Criteria

1. 分章路径下，单章失败不直接触发整稿重写。
2. 每章 attempt 次数可控（<= `final_report_section_max_attempts`）。
3. 章节质量判定规则有单测覆盖。
4. benchmark 可观测章节级重试与降级次数。
5. 默认配置下仍可通过现有主要测试，并新增测试通过。
