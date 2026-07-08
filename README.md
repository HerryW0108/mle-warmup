# MLE Warmup

This repository contains the 5-day MLE onboarding warmup projects.

## Structure

- `p1_pipeline/` - user behavior log data pipeline
- `p2_scheduler/` - random DAG generator and EDF scheduler
- `p3_benchmark/` - GNN scheduling benchmark

## Project 1: User Behavior Log Data Pipeline

Detailed notes: [Docs/p1_pipeline.md](Docs/p1_pipeline.md)

### How to Run

Create raw input data:

```bash
python p1_pipeline/gen_raw_data.py --out data/raw --seed 42
```

Build the trajectory table:

```bash
python -m p1_pipeline build --input-dir data/raw --output data/processed/trajectories.parquet
```

Validate the trajectory table:

```bash
python -m p1_pipeline validate --input data/processed/trajectories.parquet --raw-dir data/raw
```

Run tests:

```bash
python -m pytest
```

Both CLI commands print exactly one JSON object to stdout. Human-readable errors go to stderr, and failed validation exits non-zero.

### Dirty Data Found and Handling

- Duplicate task rows: keep the first row for each `task_id` and report the dropped duplicate count.
- Duplicate event rows: keep the first row for each `event_id` so cleaned events have globally unique IDs.
- Orphan events: drop events whose `task_id` is not in the cleaned task table.
- Tasks with unknown users: drop tasks whose `user_id` is not present in `users.csv`.
- Tasks without usable event history: drop tasks with no events or whose earliest event is not `task_created`.
- Unordered events: sort each task's events by timestamp before computing trajectory fields.

### Missing `due_at` Policy

Tasks with missing `due_at` are kept. If a task has no usable due date, `completed_late` and `delay_hours` are null. For tasks with valid reschedule payloads, the latest `payload.new_due_at` is used as the effective due date for lateness calculation.

## Project 2: Random DAG Generator and EDF Scheduler

Detailed notes: [Docs/p2_scheduler.md](Docs/p2_scheduler.md)

Generate a random DAG:

```bash
python -m p2_scheduler gen --n-nodes 50 --avg-out-degree 1.8 --tightness 1.5 --seed 7 --output graphs/g1.json
```

Run greedy EDF scheduling:

```bash
python -m p2_scheduler run --graph graphs/g1.json --policy edf --output runs/g1_edf.json
```

Run tests:

```bash
python -m pytest
```

The generator writes graph JSON with `meta`, `nodes`, and `edges`. The scheduler writes each node's `start_hours` and `finish_hours` plus `makespan`, `total_tardiness`, and `deadline_hit_rate`. Both CLI commands follow the shared JSON stdout, stderr logging, exit-code, and `--help` conventions.
