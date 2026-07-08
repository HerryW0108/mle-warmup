# 项目二计划：随机 DAG 生成器 + EDF 调度器

## Summary

- 先确认项目一 PR 已 merge，然后本地切回 `main`、`git pull --ff-only origin main`，再新建 `p2-scheduler` 分支。
- 只实现手册第 3 部分项目二：`python -m p2_scheduler gen` 生成随机 DAG JSON，`python -m p2_scheduler run --policy edf` 运行单 worker greedy EDF 调度器。
- 完成后按 `3.3 Definition of Done` 全部验收，开项目二 PR，不直接 push 到 `main`。

## Key Changes

- 在 `p2_scheduler` 中实现 package 入口和 CLI，沿用项目一 CLI 规范：`argparse`、stdout 只输出一行 JSON、人类日志走 stderr、成功 exit 0、失败非 0、支持 `--help`。
- `gen` 命令：
  - 接口：`python -m p2_scheduler gen --n-nodes 50 --avg-out-degree 1.8 --tightness 1.5 --seed 7 --output graphs/g1.json`
  - 使用 `random.Random(seed)`，确保同 seed 生成完全相同 JSON。
  - 节点 ID 固定为 `n000`, `n001`, ...；每个节点包含 `duration_hours` 和 `deadline_hours`。
  - 先生成一个 deterministic random topological order，只允许 order 靠前节点连向靠后节点；边概率按目标 `avg_out_degree` 计算并限制在 `[0, 1]`。
  - 写盘前用 NetworkX 验证 `is_directed_acyclic_graph`。
  - JSON schema 严格匹配手册：`meta`、`nodes`、`edges`。
- `run` 命令：
  - 接口：`python -m p2_scheduler run --graph graphs/g1.json --policy edf --output runs/g1_edf.json`
  - 只支持 `--policy edf`；其它 policy 返回非 0。
  - 读取 graph JSON，校验节点、边、duration/deadline 和 DAG。
  - 单 worker 串行、任务不可中断；每一步从 ready 集合中选 `deadline_hours` 最小的节点，平局用 node id 保证确定性。
  - 输出 JSON 包含每个节点的 `id`, `start_hours`, `finish_hours`，以及 `metrics`。
  - stdout 一行 JSON 指标摘要：`makespan`、`total_tardiness`、`deadline_hit_rate`。

## Documentation And PR

- 更新根 `README.md`，写清项目二怎么生成图、怎么运行 EDF、输出文件和测试命令。
- 可补充 `Docs/p2_scheduler.md`，记录 DAG 生成策略、EDF 策略、指标定义和手动验收命令。
- 可新增 `Docs/项目二plan.md` 保存本计划。
- PR description 四段齐全：
  - 做了什么
  - 怎么实现的
  - 怎么测试的
  - 哪里不确定

## Test Plan

- 使用 `.venv/bin/python -m pytest`。
- 覆盖手册 `3.3` 要求：
  - `gen` 生成图 100% 无环：对多个 seed / 参数组合调用生成逻辑，用 NetworkX 验证 DAG。
  - 同 seed 确定性：相同参数和 seed 生成的 JSON 完全一致。
  - EDF 能跑：对小图运行，输出每个节点 start/finish 和三个指标。
  - 指标计算：用一个手算过的 5 节点 DAG 验证 `makespan`、`total_tardiness`、`deadline_hit_rate`。
  - 依赖约束：验证任意边 `u -> v` 都满足 `start[v] >= finish[u]`。
  - CLI 规范：`gen --help`、`run --help` 可运行；成功 stdout 是单行 JSON；非法 policy 或非法图返回非 0。
- 手动验收命令：
  - `python -m p2_scheduler gen --n-nodes 50 --avg-out-degree 1.8 --tightness 1.5 --seed 7 --output graphs/g1.json`
  - `python -m p2_scheduler run --graph graphs/g1.json --policy edf --output runs/g1_edf.json`
  - `.venv/bin/python -m pytest`

## Definition Of Done

- `gen` 生成的图 100% 无环，同 seed 结果完全一致，并有确定性测试证明。
- EDF 调度器能跑，输出每个节点的 start/finish 和三个指标。
- 指标计算有单元测试，用手算 5 节点小图验证数值。
- 调度结果满足依赖约束，并有测试验证。
- CLI 规范与项目一相同：JSON stdout / exit code / `--help`。
- PR description 四段齐全。
- 全部检查通过后，回到 `MLE_入职热身手册_5天.md` 的 `3.3 Definition of Done`，把对应 checklist 从 `[ ]` 改成 `[x]`。
- 最后回看 `MLE_入职热身手册_5天.md` 中所有项目通用/general 要求，确认项目二也满足：feature branch、不要直接 push main、CLI 规范、PR 四段描述、AI 辅助代码可解释、卡壳记录方式、以及日终进度格式。
