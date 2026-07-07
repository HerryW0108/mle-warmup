# 项目一计划：用户行为日志数据管道

## Summary

- 从最新 `main` 新建 `p1-pipeline` 分支，只实现手册第 2 部分要求的项目一内容。
- 目标是把 `users.csv`、`tasks.csv`、`events.jsonl` 清洗、join、聚合成一张每个任务一行的 trajectory table，并导出 parquet。
- 项目完成标准严格对齐手册 `2.4 Definition of Done`，完成后开项目一 PR，不直接 push 到 `main`。

## Key Changes

- 添加 `p1_pipeline/gen_raw_data.py`：按手册附录 A 原样保存，作为原始数据生成脚本，不修改数据源逻辑。
- 实现 `p1_pipeline` CLI，包含两个子命令：
  - `python -m p1_pipeline build --input-dir data/raw --output data/processed/trajectories.parquet`
  - `python -m p1_pipeline validate --input data/processed/trajectories.parquet --raw-dir data/raw`
- `build` 输出字段严格为手册 schema：
  - `task_id`
  - `user_id`
  - `plan_tier`
  - `priority`
  - `estimated_hours`
  - `n_events`
  - `n_reschedules`
  - `first_event_ts`
  - `last_event_ts`
  - `outcome`
  - `completed_late`
  - `delay_hours`
- 清洗逻辑严格围绕手册 invariants：
  - `event_id` 全局唯一，重复事件去重并统计
  - 剔除找不到 task 的 orphan events
  - 剔除 user_id 找不到用户的 task
  - 每个任务事件按 `ts` 升序处理
  - 清洗后每个保留任务的第一个事件必须是 `task_created`
  - `outcome` 只允许 `completed` / `abandoned` / `ongoing`
- `due_at` 缺失策略：
  - 保留缺失 `due_at` 的任务
  - 若任务未完成或无 `due_at`，`completed_late` 和 `delay_hours` 为 null
  - 策略写入 README
- CLI 规范严格按手册：
  - 使用 `argparse`
  - stdout 只输出一行 JSON
  - 人类可读日志走 stderr
  - 成功 exit code 0，失败非 0
  - 支持 `--help`

## Documentation And PR

- 根 `README.md` 写清手册要求的四项：
  - 怎么跑
  - 发现了哪些脏数据
  - 分别怎么处理
  - `due_at` 缺失策略
- 可把更详细的项目说明同步放到 `Docs/p1_pipeline.md`，但 README 必须包含验收所需内容。
- PR description 按 Day 0 要求写四段：
  - 做了什么
  - 怎么实现的
  - 怎么测试的
  - 哪里不确定

## Test Plan

- 使用 pytest，至少覆盖手册要求三类：
  - 正常小样本走通全管道：build 成功、parquet schema 正确、validate 通过
  - 脏数据被正确处理：例如 orphan events 被剔除、重复事件被去重、非法 task/user 关系不进入输出
  - validate 能在故意构造的坏数据上报错，并返回非 0 exit code
- 额外检查 CLI 行为：
  - `build --help` 可运行
  - `validate --help` 可运行
  - stdout 是单行 JSON
- 手动验收命令：
  - `python p1_pipeline/gen_raw_data.py --out data/raw --seed 42`
  - `python -m p1_pipeline build --input-dir data/raw --output data/processed/trajectories.parquet`
  - `python -m p1_pipeline validate --input data/processed/trajectories.parquet --raw-dir data/raw`
  - `.venv/bin/python -m pytest`

## Definition Of Done

- `build` 和 `validate` 两个子命令都能按手册规范运行。
- 输出 parquet 的 schema 与手册规格表完全一致。
- `validate` 报告全部不变式通过。
- pytest 全绿，并覆盖正常样本、脏数据处理、坏数据 validate 失败三类测试。
- README 写清怎么跑、脏数据发现了哪些、分别怎么处理、`due_at` 缺失策略。
- PR description 四段齐全。
- 上面全部检查通过后，回到 `MLE_入职热身手册_5天.md` 的 `2.4 Definition of Done`，把对应 checklist 从 `[ ]` 改成 `[x]`。
