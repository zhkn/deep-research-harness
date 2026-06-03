# harness

`harness/` 是 Deep Research 自进化闭环的运行和评测层。它负责批量执行研究任务、采集 trace、运行 eval、诊断问题、生成 proposal，并在人工审批后才允许 patch 进入后续流程。

## 文件职责

| 文件 | 职责 |
| --- | --- |
| `schemas.py` | Harness 标准数据模型 |
| `run_manager.py` | 加载 dataset、运行 graph、写 run artifacts |
| `trace_collector.py` | 将 `TRACE_*` 日志转成标准 `trace.jsonl` |
| `eval_runner.py` | 复用 `benchmark_evaluator.py` 输出 eval JSON 和 summary |
| `evolution_loop.py` | CLI 入口：`uv run python -m harness.evolution_loop run-once` |
| `judge_runner.py` | 根因诊断结构和规则化 judge 初版 |
| `improvement_planner.py` | 从诊断生成小范围 proposal |
| `approval_gate.py` | proposal approve/reject |
| `code_evolver.py` | patch 生成、安全规则、验证命令和保留/回滚决策 |
| `cost_meter.py` | 成本记录 |
| `budget_controller.py` | 预算控制 |

## 标准单轮命令

```bash
uv run python -m harness.evolution_loop run-once \
  --dataset evals/datasets/smoke_5.jsonl \
  --config configs/baseline.yaml
```

## 主要产物

| 产物 | 位置 |
| --- | --- |
| run trace | `traces/runs/{run_id}/trace.jsonl` |
| final report | `traces/runs/{run_id}/final_report.md` |
| final state | `traces/runs/{run_id}/final_state.json` |
| execution summary | `traces/runs/{run_id}/execution_summary.json` |
| eval JSON | `evals/reports/{run_id}.eval.json` |
| eval summary | `evals/reports/{run_id}.summary.md` |
| judge result | `evals/reports/{run_id}.eval.judge.json` |

## 安全边界

1. 不自动 merge 主分支。
2. 未审批不得 apply patch。
3. patch 安全规则禁止改 secrets、环境变量、测试绕过逻辑。
4. pytest 和 regression eval 未通过，不得保留 patch。
