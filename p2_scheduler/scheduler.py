from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import networkx as nx


class SchedulerError(Exception):
    """Raised for user-facing scheduler failures."""


def generate_graph(
    n_nodes: int,
    avg_out_degree: float,
    tightness: float,
    seed: int,
) -> dict[str, Any]:
    if n_nodes <= 0:
        raise SchedulerError("--n-nodes must be positive")
    if avg_out_degree < 0:
        raise SchedulerError("--avg-out-degree must be non-negative")
    if tightness <= 0:
        raise SchedulerError("--tightness must be positive")

    rng = random.Random(seed)
    node_ids = [f"n{i:03d}" for i in range(n_nodes)]
    topo_order = node_ids[:]
    rng.shuffle(topo_order)

    durations = {node_id: round(rng.uniform(0.5, 16.0), 1) for node_id in node_ids}
    total_work = sum(durations.values())
    max_deadline = max(1.0, total_work * tightness)
    deadlines = {
        node_id: round(rng.uniform(durations[node_id], max_deadline), 1)
        for node_id in node_ids
    }

    if n_nodes == 1:
        edge_probability = 0.0
    else:
        edge_probability = min(1.0, avg_out_degree / ((n_nodes - 1) / 2))

    edges: list[dict[str, str]] = []
    for src_index, src in enumerate(topo_order):
        for dst in topo_order[src_index + 1 :]:
            if rng.random() < edge_probability:
                edges.append({"src": src, "dst": dst})

    graph = {
        "meta": {
            "seed": seed,
            "n_nodes": n_nodes,
            "avg_out_degree": avg_out_degree,
            "tightness": tightness,
        },
        "nodes": [
            {
                "id": node_id,
                "duration_hours": durations[node_id],
                "deadline_hours": deadlines[node_id],
            }
            for node_id in node_ids
        ],
        "edges": sorted(edges, key=lambda edge: (edge["src"], edge["dst"])),
    }
    validate_graph(graph)
    return graph


def load_graph(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise SchedulerError(f"graph file not found: {path}")
    try:
        with path.open() as f:
            graph = json.load(f)
    except json.JSONDecodeError as exc:
        raise SchedulerError(f"invalid graph JSON: {exc}") from exc
    validate_graph(graph)
    return graph


def write_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")


def run_edf(graph: dict[str, Any]) -> dict[str, Any]:
    dag = to_networkx(graph)
    node_attrs = {node["id"]: node for node in graph["nodes"]}
    completed: set[str] = set()
    unscheduled = set(node_attrs)
    schedule: list[dict[str, float | str]] = []
    current_time = 0.0

    while unscheduled:
        ready = sorted(
            [
                node_id
                for node_id in unscheduled
                if set(dag.predecessors(node_id)).issubset(completed)
            ],
            key=lambda node_id: (node_attrs[node_id]["deadline_hours"], node_id),
        )
        if not ready:
            raise SchedulerError("graph has no ready node; expected a DAG")

        node_id = ready[0]
        duration = float(node_attrs[node_id]["duration_hours"])
        start = current_time
        finish = start + duration
        schedule.append(
            {
                "id": node_id,
                "start_hours": round(start, 10),
                "finish_hours": round(finish, 10),
            }
        )
        current_time = finish
        completed.add(node_id)
        unscheduled.remove(node_id)

    metrics = compute_metrics(graph, schedule)
    return {"schedule": schedule, "metrics": metrics}


def compute_metrics(graph: dict[str, Any], schedule: list[dict[str, Any]]) -> dict[str, float]:
    node_attrs = {node["id"]: node for node in graph["nodes"]}
    if not schedule:
        return {"makespan": 0.0, "total_tardiness": 0.0, "deadline_hit_rate": 0.0}

    total_tardiness = 0.0
    hits = 0
    makespan = 0.0
    for item in schedule:
        node_id = str(item["id"])
        finish = float(item["finish_hours"])
        deadline = float(node_attrs[node_id]["deadline_hours"])
        makespan = max(makespan, finish)
        tardiness = max(0.0, finish - deadline)
        total_tardiness += tardiness
        if finish <= deadline:
            hits += 1

    return {
        "makespan": round(makespan, 10),
        "total_tardiness": round(total_tardiness, 10),
        "deadline_hit_rate": round(hits / len(schedule), 10),
    }


def validate_graph(graph: dict[str, Any]) -> None:
    if not isinstance(graph, dict):
        raise SchedulerError("graph must be a JSON object")
    if not isinstance(graph.get("meta"), dict):
        raise SchedulerError("graph missing meta object")
    if not isinstance(graph.get("nodes"), list):
        raise SchedulerError("graph missing nodes list")
    if not isinstance(graph.get("edges"), list):
        raise SchedulerError("graph missing edges list")

    seen_nodes: set[str] = set()
    for node in graph["nodes"]:
        if not isinstance(node, dict):
            raise SchedulerError("each node must be an object")
        node_id = node.get("id")
        if not isinstance(node_id, str) or not node_id:
            raise SchedulerError("each node must have a non-empty id")
        if node_id in seen_nodes:
            raise SchedulerError(f"duplicate node id: {node_id}")
        seen_nodes.add(node_id)
        _positive_number(node.get("duration_hours"), f"duration_hours for {node_id}")
        _positive_number(node.get("deadline_hours"), f"deadline_hours for {node_id}")

    for edge in graph["edges"]:
        if not isinstance(edge, dict):
            raise SchedulerError("each edge must be an object")
        src = edge.get("src")
        dst = edge.get("dst")
        if src not in seen_nodes or dst not in seen_nodes:
            raise SchedulerError(f"edge references unknown node: {edge}")
        if src == dst:
            raise SchedulerError(f"self edge is not allowed: {edge}")

    dag = to_networkx(graph)
    if not nx.is_directed_acyclic_graph(dag):
        raise SchedulerError("graph must be acyclic")


def to_networkx(graph: dict[str, Any]) -> nx.DiGraph:
    dag = nx.DiGraph()
    for node in graph["nodes"]:
        dag.add_node(node["id"])
    for edge in graph["edges"]:
        dag.add_edge(edge["src"], edge["dst"])
    return dag


def _positive_number(value: Any, label: str) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
        raise SchedulerError(f"{label} must be a positive number")

