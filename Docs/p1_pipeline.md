# Project 1: User Behavior Log Data Pipeline

## Goal

Build a reproducible data pipeline that converts raw user/task/event logs into a machine-learning-ready trajectory table. The output has one row per cleaned task and is written as parquet.

## Commands

Generate raw input data:

```bash
python p1_pipeline/gen_raw_data.py --out data/raw --seed 42
```

Build the dataset:

```bash
python -m p1_pipeline build --input-dir data/raw --output data/processed/trajectories.parquet
```

Validate the dataset:

```bash
python -m p1_pipeline validate --input data/processed/trajectories.parquet --raw-dir data/raw
```

Run tests:

```bash
python -m pytest
```

## Output Schema

The parquet output columns are fixed and ordered:

1. `task_id`
2. `user_id`
3. `plan_tier`
4. `priority`
5. `estimated_hours`
6. `n_events`
7. `n_reschedules`
8. `first_event_ts`
9. `last_event_ts`
10. `outcome`
11. `completed_late`
12. `delay_hours`

`outcome` is one of `completed`, `abandoned`, or `ongoing`.

## Cleaning Policy

- Duplicate task rows are dropped after keeping the first row for each `task_id`.
- Duplicate event rows are dropped after keeping the first row for each `event_id`.
- Events with a `task_id` that does not exist in the cleaned task table are dropped.
- Tasks whose `user_id` cannot be joined to `users.csv` are dropped.
- Tasks with no events are dropped because the required trajectory invariants cannot be checked.
- Tasks whose first event after timestamp sorting is not `task_created` are dropped.
- Events are sorted by `ts` within each task before trajectory fields are computed.

## Missing `due_at` Policy

Tasks with missing `due_at` are retained. For those tasks, `completed_late` and `delay_hours` are null because there is no due date to compare against.

When a task has valid `task_rescheduled` events with `payload.new_due_at`, the latest valid rescheduled due date is used as the effective due date for `completed_late` and `delay_hours`.

## Validation

`validate` rebuilds the cleaned trajectory table from the raw inputs and checks the supplied parquet against it. It verifies the schema, primary key, legal outcome values, event uniqueness, known task/user relationships, event ordering, and row count against cleaned tasks.

