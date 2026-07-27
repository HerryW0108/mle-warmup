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
   late tasks, compared it with logistic regression, and completed two distinct
   RunPod workflows: two independent experiments running concurrently, one per
   GPU, and one DDP experiment jointly trained across both GPUs.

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

Project three had two complementary objectives:

1. **Machine-learning objective:** train a GNN to predict whether each task
   node will miss its deadline under the EDF schedule, and compare it fairly
   with a non-graph baseline.
2. **MLE systems objective:** take a locally verified training pipeline to a
   rented RunPod environment and complete both required forms of multi-GPU
   work:
   - two independent experiments running concurrently, one per GPU;
   - one distributed experiment in which both GPUs jointly train one model
     through Distributed Data Parallel (DDP).

The model is intentionally small and does not need GPU scale to reach its
accuracy. The GPU stage was an infrastructure exercise in remote execution,
experiment orchestration, device isolation, distributed training, artifact
recovery, and cost control.

Detailed documentation:

- [Model and dataset](Docs/p3_gnn.md)
- [Local pre-RunPod plan](Docs/项目三pre-RunPod.md)
- [RunPod execution runbook](Docs/项目三onRunPod.md)

### Dataset and Prediction Task

| Item | Implementation |
|---|---|
| Source | Reused the project two DAG generator and EDF scheduler |
| Dataset | 300 deterministic DAGs, each containing 40–80 task nodes |
| Total nodes | 17,924 |
| Label | `1` when EDF `finish_hours > deadline_hours`, otherwise `0` |
| Split | Whole graphs split 70/15/15: 210 train, 45 validation, 45 test |
| GNN | Two-layer GraphSAGE with a linear two-class head |
| Baseline | Logistic regression using the same six node features |
| Metrics | Test accuracy and F1, with deadline miss as the positive class |

The six features are duration, deadline, in-degree, out-degree,
predecessor-chain depth, and downstream-node count. All are known before EDF
runs. EDF `start_hours` and `finish_hours` are used only to create labels and
never enter either model. The split is performed by graph rather than by node,
so no individual graph or any of its nodes is shared across train, validation,
and test sets.

### End-to-End Experiment Flow

| Stage | Hardware | Purpose | Completed result |
|---|---|---|---|
| 1. Local preflight | Local CPU | Verify the full pipeline before paying for GPU time | Dataset, two seeds, evaluation, summary, and tests passed |
| 2. RunPod setup | 2× NVIDIA RTX PRO 4000 Blackwell | Recreate the clean environment and dataset from Git | CUDA and both devices verified; 14 tests passed |
| 3. GPU Mode A | Two GPUs, one independent job per GPU | Practice concurrent seed/hyperparameter sweeps | Seed 0 and seed 1 completed simultaneously |
| 4. GPU Mode B | Two GPUs, one DDP job | Practice splitting one training run across devices | Seed 2 completed with two synchronized processes |
| 5. Handoff | Git and RunPod | Recover artifacts and stop paid compute | Artifacts committed, pod stopped, final cost $1.138 |

### Stage 1 — Local CPU Preflight

The project handbook required the entire pipeline to work locally before a pod
could be rented. The CPU stage executed the same data preparation, model,
baseline, evaluation, and artifact-writing paths without CUDA. Its purpose was
to catch implementation errors before paid compute was running; it did not
simulate multi-GPU communication.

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

The CPU preflight produced a two-seed GraphSAGE mean of `0.926701` accuracy and
`0.872802` F1, while the logistic regression baseline reached `0.883072`
accuracy and `0.799040` F1. With the full pipeline and tests passing, the same
workflow was ready for RunPod.

### Stage 2 — RunPod Setup

The GPU stage used a pod with two NVIDIA RTX PRO 4000 Blackwell GPUs. The
repository was cloned onto the pod, dependencies were installed, both CUDA
devices were verified, all 14 tests were rerun, and the 300-graph dataset was
recreated. Code and data entered through Git; models, metrics, histories,
curves, and logs returned through Git.

```bash
python -m pytest
python -m p3_gnn prepare --n-graphs 300 --output data/gnn/
```

### GPU Mode A — Two GPUs, Two Independent Experiments

```text
GPU 0 -> seed 0 -> independent model, optimizer, metrics, and artifacts
GPU 1 -> seed 1 -> independent model, optimizer, metrics, and artifacts
```

**Purpose:** increase experiment throughput by running separate seeds or
hyperparameters at the same time. This is experiment-level concurrency, the
pattern commonly used for sweeps.

Each command saw only one GPU through `CUDA_VISIBLE_DEVICES`. The two jobs did
not share data batches, model parameters, or gradients; they simply ran at the
same time on different cards.

```bash
mkdir -p runs/gnn_gpu

CUDA_VISIBLE_DEVICES=0 python -m p3_gnn train \
  --data data/gnn/ --epochs 50 --seed 0 --device auto \
  --output runs/gnn_gpu/seed0 \
  > runs/gnn_gpu/seed0.stdout.json \
  2> runs/gnn_gpu/seed0.stderr.log &
PID0=$!

CUDA_VISIBLE_DEVICES=1 python -m p3_gnn train \
  --data data/gnn/ --epochs 50 --seed 1 --device auto \
  --output runs/gnn_gpu/seed1 \
  > runs/gnn_gpu/seed1.stdout.json \
  2> runs/gnn_gpu/seed1.stderr.log &
PID1=$!

nvidia-smi
wait "$PID0"
wait "$PID1"
```

Both jobs exited with status `0`. The committed `nvidia-smi` record shows a
Python process on GPU 0 and another Python process on GPU 1 at the same time.
The two completed runs supply the required multi-seed mean.

### GPU Mode B — Two GPUs, One Distributed Experiment

```text
GPU 0 / DDP rank 0 --\
                      -> one logical seed-2 training run -> one model
GPU 1 / DDP rank 1 --/
```

**Purpose:** practice scaling one training job across multiple devices. This is
training-level data parallelism, not a second experiment sweep.

`torchrun` launched two processes for the same seed-2 run. The implementation
read each process's `LOCAL_RANK`, bound rank 0 and rank 1 to different GPUs,
partitioned the training graphs with `DistributedSampler`, and wrapped the
model in `DistributedDataParallel`. Each process handled different batches;
DDP synchronized their gradients so they trained one logical model.

```bash
torchrun --nproc_per_node=2 -m p3_gnn train \
  --data data/gnn/ --epochs 50 --seed 2 --device cuda --ddp \
  --output runs/gnn_gpu/ddp \
  > runs/gnn_gpu/ddp.stdout.json \
  2> runs/gnn_gpu/ddp.stderr.log
```

Only rank 0 evaluated the final model and wrote shared artifacts, which is why
the result records `device: cuda:0`. That field identifies the writer; it does
not mean the training used only GPU 0.

### Final Results

| Workflow | Logical run | Compute arrangement | Test Accuracy | Test F1 |
|---|---|---|---:|---:|
| Local preflight | GraphSAGE, two-seed mean | CPU only | 0.926701 | 0.872802 |
| GPU Mode A | GraphSAGE, seed 0 | GPU 0 only | 0.922862 | 0.868060 |
| GPU Mode A | GraphSAGE, seed 1 | GPU 1 only | 0.929494 | 0.875921 |
| **GPU Mode A** | **GraphSAGE, two-seed mean** | **One independent run per GPU** | **0.926178** | **0.871991** |
| Reference | Logistic regression baseline | CPU; same features, no message passing | 0.883072 | 0.799040 |
| GPU Mode B | GraphSAGE, seed 2 DDP | Both GPUs jointly train one run | 0.917277 | 0.856970 |

Across the two independent GPU runs, GraphSAGE improved test accuracy by 4.31
percentage points and test F1 by 7.30 points over logistic regression. The DDP
run finished within 0.89 accuracy percentage points and 1.50 F1 percentage
points of the independent GPU mean, satisfying the requirement that
distributed and single-GPU results remain in the same range.

### Artifacts

- Dataset: [300-graph dataset](data/gnn/dataset.json)
- CPU preflight: [two-seed summary](runs/gnn/summary.md)
- GPU Mode A summary: [two-seed GPU summary](runs/gnn_gpu/summary.md)
- GPU Mode A, seed 0:
  [metrics](runs/gnn_gpu/seed0/metrics.json) and
  [training curve](runs/gnn_gpu/seed0/training_curve.png)
- GPU Mode A, seed 1:
  [metrics](runs/gnn_gpu/seed1/metrics.json) and
  [training curve](runs/gnn_gpu/seed1/training_curve.png)
- GPU Mode A execution:
  [process exit statuses](runs/gnn_gpu/parallel_status.txt) and
  [simultaneous GPU-process evidence](runs/gnn_gpu/nvidia-smi-dual-training-polled.txt)
- GPU Mode B:
  [DDP metrics](runs/gnn_gpu/ddp/metrics.json),
  [DDP stdout](runs/gnn_gpu/ddp.stdout.json), and
  [training curve](runs/gnn_gpu/ddp/training_curve.png)
- Review: [Project 3 PR and final acceptance evidence](https://github.com/HerryW0108/mle-warmup/pull/4)

### Acceptance

All project-three requirements were completed and reviewed:

- reproducible dataset generation and EDF-derived labels;
- non-leaking features and graph-level train/validation/test splits;
- GraphSAGE and same-feature logistic regression comparison across two seeds;
- label-correctness, reproducibility, model-shape, device, and CLI tests;
- complete local CPU workflow before any paid GPU execution;
- GPU Mode A with two simultaneous independent jobs, one on each card;
- GPU Mode B with one two-process DDP job spanning both cards;
- models, metrics, histories, curves, and logs recovered through Git;
- 14 tests passed on RunPod;
- pod shut down and billing evidence recorded at `$1.138`, below the `$5`
  limit;
- Project 3 PR #4 reviewed and merged, with every handbook DoD item checked.
