# MLE Warmup

This repository contains three completed MLE warmup projects:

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

Project one turns deliberately dirty product-usage logs into a reproducible,
ML-ready trajectory table. The CLI reads separate user, task, and event files;
cleans and joins them; aggregates each task's history into one row; writes the
result as Parquet; and independently validates the output against the raw data.

Detailed documentation:

- [Pipeline specification and cleaning policy](Docs/p1_pipeline.md)
- [Implementation plan](Docs/项目一plan.md)

### Pipeline Workflow

```bash
# Generate deterministic synthetic users, tasks, and events.
python p1_pipeline/gen_raw_data.py --out data/raw --seed 42

# Clean, join, aggregate, and write the trajectory table.
python -m p1_pipeline build \
  --input-dir data/raw \
  --output data/processed/trajectories.parquet

# Rebuild the expected result and verify every invariant.
python -m p1_pipeline validate \
  --input data/processed/trajectories.parquet \
  --raw-dir data/raw

python -m pytest
```

Both CLI commands use `argparse`, support `--help`, print exactly one JSON
object to stdout, and send human-readable errors to stderr. A failed build or
validation exits non-zero, making the pipeline suitable for automated jobs.

### Observed Dirty Data and Cleaning Results

The accepted seed-42 run produced the following measured cleaning decisions:

| Raw-data issue | Observed | Handling |
|---|---:|---|
| Duplicate task rows | 8 | Kept the first row for each `task_id` |
| Duplicate event rows | 6 | Kept the first row for each `event_id` |
| Events referencing unknown tasks | 12 | Dropped as orphan events |
| Tasks with no event history | 35 | Dropped because no trajectory can be built |
| Tasks with missing `due_at` | 16 | Kept with nullable lateness fields |
| Shuffled event order | Present | Sorted by task, timestamp, and event ID |

The implementation also rejects malformed rows, tasks whose `user_id` cannot
be joined to the user table, and tasks whose first event after sorting is not
`task_created`. These are defensive data-quality rules; the accepted seed-42
input did not contain unknown-user tasks or bad first events.

### Missing `due_at` Policy

Tasks with missing `due_at` are retained. If a task has no usable due date,
`completed_late` and `delay_hours` are null. When valid `task_rescheduled`
events contain `payload.new_due_at`, the latest valid value becomes the
effective due date for lateness calculations.

### Output and Acceptance

The final run transformed 40 users, 608 raw task rows, and 1,729 raw events
into 565 task trajectories backed by 1,711 cleaned events. Each output row
contains task/user attributes, event counts and timestamps, outcome, and
lateness fields using the fixed 12-column schema.

The validator rebuilt the expected table from the raw files and passed all
checks: exact schema and values, unique non-null task IDs, legal outcomes,
ordered timestamps, unique event IDs, valid task/user relationships,
`task_created` as the first event, and a 565/565 row-count match. Targeted
tests covered a normal end-to-end build, dirty-data removal, invalid-output
rejection, and CLI behavior.

Project evidence:

- [Detailed output schema and validation rules](Docs/p1_pipeline.md)
- [Project 1 implementation and review](https://github.com/HerryW0108/mle-warmup/pull/2)

## Project 2: Random DAG Generator and EDF Scheduler

Project two implements the graph and scheduling layer used by the later GNN
benchmark. It generates reproducible task-dependency DAGs, runs a single-worker
non-preemptive Earliest Deadline First scheduler, records every task's
start/finish time, and computes three scheduling metrics.

Detailed documentation:

- [Graph format, EDF policy, and metrics](Docs/p2_scheduler.md)
- [Implementation plan](Docs/项目二plan.md)

### Generator and Scheduler Design

- A dedicated `random.Random(seed)` instance makes graph generation
  reproducible.
- Nodes receive deterministic IDs plus sampled durations and absolute
  deadlines.
- The generator shuffles a topological order and only permits edges from
  earlier nodes to later nodes, preventing cycles by construction.
- NetworkX performs a second acyclicity check before any graph is written.
- `avg_out_degree` controls the expected edge density; the realized edge count
  is deterministic for a given seed but is not forced to equal the requested
  average exactly.
- EDF repeatedly builds the ready set, selects its earliest-deadline node, and
  uses node ID as a deterministic tie-breaker.
- A task starts only after all predecessors finish, so every emitted schedule
  respects the DAG dependencies.

### Reproduce the Accepted Example

```bash
python -m p2_scheduler gen \
  --n-nodes 50 \
  --avg-out-degree 1.8 \
  --tightness 1.5 \
  --seed 7 \
  --output graphs/g1.json

python -m p2_scheduler run \
  --graph graphs/g1.json \
  --policy edf \
  --output runs/g1_edf.json

python -m pytest
```

The generator writes `meta`, `nodes`, and `edges`. The scheduler writes a full
schedule plus:

- `makespan`: the final task's completion time;
- `total_tardiness`: the sum of `max(0, finish - deadline)`;
- `deadline_hit_rate`: the fraction of tasks completed by their deadlines.

Both commands follow the shared JSON-stdout, stderr-logging, exit-code, and
`--help` conventions.

### Results and Validation

The committed seed-7 example contains 50 nodes and 99 edges. Its EDF result is:

| Metric | Result |
|---|---:|
| Makespan | 418.0 hours |
| Total tardiness | 3749.4 hours |
| Deadline hit rate | 0.52 |

Validation covered more than the example run:

- repeated generation with the same seed produced identical graph objects;
- graphs generated with seeds 0–9 were all valid DAGs;
- a hand-calculated five-node graph produced makespan `12.0`, total tardiness
  `4.0`, and deadline hit rate `0.8`;
- every generated dependency satisfied
  `start[successor] >= finish[predecessor]`;
- CLI success, `--help`, and invalid-policy failure behavior were tested.

The generator and `run_edf` implementation were then reused directly by
project three to create 300 labeled graphs, making this project both a
standalone scheduling exercise and the data-generation foundation for the GNN.

Project evidence:

- [Accepted 50-node DAG](graphs/g1.json)
- [Accepted EDF schedule and metrics](runs/g1_edf.json)
- [Project 2 implementation and review](https://github.com/HerryW0108/mle-warmup/pull/3)

## Project 3: GNN Deadline-Miss Classifier

Project three trains a node classifier to predict whether each task will miss
its deadline under the EDF schedule from project two. It combines graph-ML
modeling with a complete local-to-cloud training workflow: the pipeline was
first verified on a local CPU, then the final experiments were run on a
RunPod dual-GPU pod.

Detailed documentation:

- [Model and dataset](Docs/p3_gnn.md)
- [Local pre-RunPod plan](Docs/项目三pre-RunPod.md)
- [RunPod execution runbook](Docs/项目三onRunPod.md)

### Dataset, Model, and Leakage Control

- Generated 300 deterministic DAGs with 40–80 nodes by reusing the project two
  graph generator.
- Ran EDF on every graph and labeled a node `1` only when
  `finish_hours > deadline_hours`.
- Split whole graphs into train/validation/test sets at 70/15/15, so nodes from
  the same graph never cross data splits.
- Trained a two-layer GraphSAGE model with a linear classification head.
- Compared it with logistic regression using the exact same node features.

The six model features are duration, deadline, in-degree, out-degree,
predecessor-chain depth, and downstream-node count. All are available before
scheduling. EDF `start_hours` and `finish_hours` are used only to construct the
labels and never enter the model, so the feature set does not leak the answer.

### Experiment Workflow

#### 1. Local CPU Preflight

Before renting GPU time, the full `prepare → train → eval → summarize` workflow
and test suite were run locally on CPU. This was a GPU-free preflight of the
same training pipeline: it caught implementation errors, verified the data and
model, and established that the experiment was ready to move to RunPod.

```bash
python -m p3_gnn prepare --n-graphs 300 --output data/gnn/

python -m p3_gnn train \
  --data data/gnn/ --epochs 50 --seed 0 --device cpu \
  --output runs/gnn/seed0

python -m p3_gnn train \
  --data data/gnn/ --epochs 50 --seed 1 --device cpu \
  --output runs/gnn/seed1

python -m p3_gnn eval \
  --data data/gnn/ --model runs/gnn/seed0/model.pt --device cpu

python -m p3_gnn summarize \
  --runs runs/gnn/seed0 runs/gnn/seed1 \
  --output runs/gnn/summary.json

python -m pytest
```

#### 2. RunPod Dual-GPU Training

The final infrastructure stage ran on a RunPod pod with two NVIDIA RTX PRO
4000 Blackwell GPUs. Code and data entered through Git, and all models,
metrics, curves, and logs were committed back to this repository.

Two independent experiments ran concurrently, one per GPU:

```bash
CUDA_VISIBLE_DEVICES=0 python -m p3_gnn train \
  --data data/gnn/ --epochs 50 --seed 0 --device auto \
  --output runs/gnn_gpu/seed0 &

CUDA_VISIBLE_DEVICES=1 python -m p3_gnn train \
  --data data/gnn/ --epochs 50 --seed 1 --device auto \
  --output runs/gnn_gpu/seed1 &

wait
```

A separate seed then exercised single-experiment, two-process Distributed Data
Parallel training:

```bash
torchrun --nproc_per_node=2 -m p3_gnn train \
  --data data/gnn/ --epochs 50 --seed 2 --device cuda --ddp \
  --output runs/gnn_gpu/ddp
```

The model is intentionally small and does not require GPU scale for accuracy.
The RunPod stage demonstrates the engineering workflow required for remote GPU
execution, parallel experiment sweeps, device isolation, artifact recovery,
and DDP.

### RunPod Results

| Run | Test Accuracy | Test F1 |
|---|---:|---:|
| GraphSAGE, seed 0 on GPU 0 | 0.922862 | 0.868060 |
| GraphSAGE, seed 1 on GPU 1 | 0.929494 | 0.875921 |
| **GraphSAGE, two-seed mean** | **0.926178** | **0.871991** |
| Logistic regression baseline | 0.883072 | 0.799040 |
| GraphSAGE, seed 2 with two-process DDP | 0.917277 | 0.856970 |

Across the two independent GPU runs, GraphSAGE improved test accuracy by 4.31
percentage points and test F1 by 7.30 points over logistic regression. The DDP
run landed in the same performance range, confirming that the distributed
training path was consistent with the independent runs.

### GPU Artifacts and Acceptance Evidence

- [Two-seed GPU summary](runs/gnn_gpu/summary.md)
- [Seed 0 metrics](runs/gnn_gpu/seed0/metrics.json) and
  [training curve](runs/gnn_gpu/seed0/training_curve.png)
- [Seed 1 metrics](runs/gnn_gpu/seed1/metrics.json) and
  [training curve](runs/gnn_gpu/seed1/training_curve.png)
- [DDP metrics](runs/gnn_gpu/ddp/metrics.json) and
  [training curve](runs/gnn_gpu/ddp/training_curve.png)
- [Dual-GPU `nvidia-smi` evidence](runs/gnn_gpu/nvidia-smi-dual-training-polled.txt)
- [Project 3 PR and final review evidence](https://github.com/HerryW0108/mle-warmup/pull/4)

Both parallel GPU processes completed successfully, the two-process DDP run
completed, and 14 tests passed on RunPod. The pod was shut down after the
artifacts were recovered through Git; the final RunPod charge recorded in the
PR was $1.138, below the $5 project limit.
