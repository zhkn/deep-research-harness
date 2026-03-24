# Benchmark 与测试自动运行说明

## 1. 目的

当前仓库已经补充统一入口脚本：

- `scripts/quality_runner.py`

它的目标不是替代底层工具，而是把常用质量检查动作收敛成可直接执行的入口，避免每次都手工拼接 `pytest`、`benchmark_evaluator.py`、`benchmark_suite.py` 命令。

另外，`main_fastapi.py` 现在也会在每次任务结束后自动归档任务产物，不再需要手工整理“这次运行对应哪份日志、哪份报告、哪份 benchmark 结果”。

---

## 2. 一键入口

在仓库根目录执行：

```bash
python3 scripts/quality_runner.py --help
```

可见 4 类子命令：

- `tests`
- `suite`
- `single`
- `e2e`
- `all`

---

## 3. 常用命令

## 3.1 跑回归测试

默认会运行 benchmark / trace / 搜索过滤相关的核心测试：

```bash
python3 scripts/quality_runner.py tests
```

如果只想跑指定测试文件：

```bash
python3 scripts/quality_runner.py tests tests/test_benchmark_evaluator.py tests/test_utils_helpers.py
```

## 3.2 跑整套 benchmark manifest

```bash
python3 scripts/quality_runner.py suite
```

默认等价于：

```bash
python3 benchmark_suite.py --manifest benchmark_manifest.json --format summary
```

如果要和 baseline 对比：

```bash
python3 scripts/quality_runner.py suite \
  --format compare-markdown \
  --baseline benchmark_baseline_20260317.json
```

如果要把结果写入文件：

```bash
python3 scripts/quality_runner.py suite \
  --format markdown \
  --output /tmp/benchmark_suite.md
```

## 3.3 评估单条日志 + 报告

适合你刚跑完一次任务后，立刻对新产物打分。

```bash
python3 scripts/quality_runner.py single \
  --log logs/0318/1.log \
  --report research_outputs/0318/1.txt \
  --task-id 0318-1 \
  --task-class D \
  --format summary
```

如果日志是共享日志，想按 runtime `task_id` 过滤 trace：

```bash
python3 scripts/quality_runner.py single \
  --log logs/deep_research_debug.log \
  --report research_outputs/0318/1.txt \
  --task-id 0318-1 \
  --task-class D \
  --trace-task-id a8aa2191-7a1b-400b-8683-7a7d1f22de25 \
  --format json
```

## 3.4 一键跑“测试 + benchmark suite”

```bash
python3 scripts/quality_runner.py all
```

默认顺序：

1. 先跑核心回归测试
2. 测试通过后再跑 benchmark suite

默认 suite 输出格式是：

```text
compare-markdown
```

默认 baseline 是：

```text
benchmark_baseline_20260317.json
```

## 3.5 一键跑端到端并等归档结果

如果服务已经启动：

```bash
python3 scripts/quality_runner.py e2e \
  --topic "调研一下固态电池量产时间与主要玩家。" \
  --erp zhaokainan1
```

如果希望脚本自动起服务再发请求：

```bash
python3 scripts/quality_runner.py e2e \
  --start-service \
  --topic "调研一下固态电池量产时间与主要玩家。" \
  --erp zhaokainan1
```

---

## 4. 当前自动化边界

## 4.1 已经自动化的部分

当前已经可以自动化运行：

- 核心测试
- benchmark 单样本评估
- benchmark 整套 manifest 评估
- baseline 对比
- 每次任务结束后的自动归档
- 每次任务结束后的单任务 benchmark
- 每次任务结束后的默认回归测试

这意味着：

- 不需要手工拼 `pytest`
- 不需要手工拼 `benchmark_suite.py`
- 不需要手工拼 `benchmark_evaluator.py`
- 不需要手工按日期整理每次任务的日志与报告
- 不需要手工再跑一次“这次任务自己的 benchmark + test”

## 4.2 还没有完全自动化的部分

当前已经补了最小的端到端 CLI：

- `scripts/e2e_runner.py`

它负责：

1. 可选自动起服务
2. 提交任务
3. 等待 `task_runs/registry.jsonl` 中出现对应 `task_id`
4. 读取 `task.json`
5. 打印这次任务的归档目录与质量摘要

这意味着“提交任务后主动轮询等待完成并汇总展示”的链路已经闭合。

## 4.3 自动归档目录结构

每次任务结束后，默认会生成：

```text
task_runs/YYYYMMDD/NNN/
  task.json
  task.log
  service.log
  debug.log
  report.txt
  benchmark.json
  benchmark.summary.txt
  tests.txt
```

同时写入：

```text
task_runs/registry.jsonl
```

其中：

- `task.json`：该次任务的元数据、状态、benchmark/test 执行结果
- `task.log`：用于单任务 benchmark 的合并日志
- `service.log`：按任务时间窗切出来的 service 日志
- `debug.log`：只保留显式带 `task_id` 的 trace 日志
- `report.txt`：本次任务的最终报告内容
- `benchmark.json` / `benchmark.summary.txt`：单任务 benchmark 结果
- `tests.txt`：任务结束后自动执行的默认回归测试输出

---

## 5. 推荐使用方式

## 日常开发

```bash
python3 scripts/quality_runner.py tests
```

## 每轮改动后

```bash
python3 scripts/quality_runner.py all
```

## 你刚跑完一条新任务后

```bash
python3 scripts/quality_runner.py single --log <log> --report <report> --task-id <id> --task-class <class>
```

## 你想查看服务自动归档的最新任务

```bash
tail -n 1 task_runs/registry.jsonl
```

然后再打开对应目录下的：

- `task.json`
- `benchmark.summary.txt`
- `tests.txt`

## 直接一键跑一次端到端并等结果

如果服务已经启动：

```bash
python3 scripts/e2e_runner.py \
  --topic "调研一下固态电池量产时间与主要玩家。" \
  --erp zhaokainan1
```

如果希望脚本自动起服务再发请求：

```bash
python3 scripts/e2e_runner.py \
  --start-service \
  --topic "调研一下固态电池量产时间与主要玩家。" \
  --erp zhaokainan1
```

默认会打印：

- `task_id`
- `status`
- `run_directory`
- `report_path`
- `merged_log_path`
- `benchmark` 摘要
- `tests` 执行结果

---

## 6. 后续建议

当前如果要继续增强，建议下一步补：

1. 可选的任务状态查询接口
2. `e2e_runner.py` 的批量主题输入与结果汇总

这样可以从“单任务一键闭环”扩到“批量回归任务一键闭环”：

```bash
python3 scripts/e2e_runner.py --topic "...研究主题..."
```

当前仓库已经具备：

1. 任务结束后自动归档
2. 自动单任务 benchmark
3. 自动默认测试
4. `e2e_runner.py` 的提交后等待与结果展示
