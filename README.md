# MLE Warmup

This repository contains three completed projects from a 5-day MLE onboarding
warmup:

1. **User behavior log data pipeline** — Built a reproducible CLI pipeline that
   cleans deliberately dirty CSV/JSONL data, joins users, tasks, and events, and
   exports a validated, ML-ready task trajectory table in Parquet.
2. **Random DAG generator and EDF scheduler** — Built a deterministic,
   seed-driven DAG generator and a single-worker Earliest Deadline First
   scheduler that respects task dependencies and reports makespan, total
   tardiness, and deadline hit rate.
3. **GNN deadline-miss classifier** — Reused the DAG generator and scheduler to
   create labeled graph data, trained a two-layer GraphSAGE model to predict
   late tasks, compared it with logistic regression across multiple seeds, and
   ran both parallel multi-GPU experiments and DDP training.

Together, the projects cover the path from raw-data engineering, through graph
algorithms and scheduling, to a reproducible graph-machine-learning benchmark.

## Structure

- `p1_pipeline/` - user behavior log data pipeline
- `p2_scheduler/` - random DAG generator and EDF scheduler
- `p3_gnn/` - GNN deadline-miss classifier
- `p3_benchmark/` - original project three placeholder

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

## Project 3: GNN Deadline-Miss Classifier

Detailed notes: [Docs/p3_gnn.md](Docs/p3_gnn.md)

Prepare the graph dataset:

```bash
python -m p3_gnn prepare --n-graphs 300 --output data/gnn/
```

Train on CPU:

```bash
python -m p3_gnn train --data data/gnn/ --epochs 50 --seed 0 --device cpu --output runs/gnn/seed0
```

Evaluate a trained model:

```bash
python -m p3_gnn eval --data data/gnn/ --model runs/gnn/seed0/model.pt --device cpu
```

Summarize two seed runs:

```bash
python -m p3_gnn summarize --runs runs/gnn/seed0 runs/gnn/seed1 --output runs/gnn/summary.json
```

Project three uses six pre-schedule node features: duration, deadline, in-degree, out-degree, predecessor-chain depth, and downstream node count. EDF `start_hours` and `finish_hours` are used only to create labels, never as model inputs, so the features do not leak the answer.
