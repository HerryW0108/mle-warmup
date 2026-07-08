# Project 2: Random DAG Generator and EDF Scheduler

## Commands

Generate a graph:

```bash
python -m p2_scheduler gen --n-nodes 50 --avg-out-degree 1.8 --tightness 1.5 --seed 7 --output graphs/g1.json
```

Run EDF:

```bash
python -m p2_scheduler run --graph graphs/g1.json --policy edf --output runs/g1_edf.json
```

Run tests:

```bash
python -m pytest
```

## Graph Format

The graph JSON has the schema required by the warmup handbook:

```json
{
  "meta": {"seed": 7, "n_nodes": 50, "avg_out_degree": 1.8, "tightness": 1.5},
  "nodes": [{"id": "n000", "duration_hours": 3.5, "deadline_hours": 40.0}],
  "edges": [{"src": "n000", "dst": "n007"}]
}
```

Node IDs are deterministic (`n000`, `n001`, ...). The generator uses a seeded random topological order and only creates edges from earlier nodes to later nodes in that order. NetworkX validates that the generated graph is acyclic before the file is written.

## EDF Policy

The scheduler uses a single-worker, non-preemptive greedy EDF policy. At each step, it finds the ready nodes whose predecessors are all completed, selects the one with the earliest `deadline_hours`, and uses node ID as a deterministic tie-breaker.

The run output includes:

- `schedule`: one item per node with `id`, `start_hours`, and `finish_hours`
- `metrics`: `makespan`, `total_tardiness`, and `deadline_hit_rate`

## Metrics

- `makespan`: final completion time.
- `total_tardiness`: sum of `max(0, finish_hours - deadline_hours)` across all nodes.
- `deadline_hit_rate`: fraction of nodes with `finish_hours <= deadline_hours`.

## CLI Contract

Both `gen` and `run` use `argparse`, support `--help`, print exactly one JSON object to stdout on success or failure, and return non-zero on invalid inputs.
