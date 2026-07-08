# Project 3: GNN Deadline-Miss Classifier

## Goal

Train a small graph neural network to predict whether each task node will miss its deadline under the project two EDF scheduler.

## Dataset

`prepare` builds 300 synthetic DAGs with 40-80 nodes each. For every graph it:

- reuses `p2_scheduler.generate_graph`;
- runs EDF with `p2_scheduler.run_edf`;
- labels each node as `1` if `finish_hours > deadline_hours`, otherwise `0`;
- splits data by graph into train/val/test = 70/15/15.

Node features are:

1. `duration_hours`
2. `deadline_hours`
3. `in_degree`
4. `out_degree`
5. `depth`
6. `downstream_count`

These features do not leak the answer because they are known before EDF runs. EDF outputs such as `start_hours` and `finish_hours` are used only to create labels, never as model inputs.

## Commands

Prepare data:

```bash
python -m p3_gnn prepare --n-graphs 300 --output data/gnn/
```

Train one seed on CPU:

```bash
python -m p3_gnn train --data data/gnn/ --epochs 50 --seed 0 --device cpu --output runs/gnn/seed0
```

Evaluate a trained model:

```bash
python -m p3_gnn eval --data data/gnn/ --model runs/gnn/seed0/model.pt --device cpu
```

Summarize multiple seed runs:

```bash
python -m p3_gnn summarize --runs runs/gnn/seed0 runs/gnn/seed1 --output runs/gnn/summary.json
```

## Model And Baseline

- GNN: 2-layer GraphSAGE plus a linear classification head.
- Baseline: sklearn logistic regression using the exact same node features.
- Metrics: test accuracy and F1, with the deadline-miss class as the positive class.

`train` writes `model.pt`, `baseline.pkl`, `metrics.json`, `history.json`, `comparison.md`, and `training_curve.png` into the run directory.

