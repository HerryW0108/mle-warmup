from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import torch
from torch_geometric.data import Data

from p2_scheduler.scheduler import generate_graph, run_edf, to_networkx


FEATURE_NAMES = [
    "duration_hours",
    "deadline_hours",
    "in_degree",
    "out_degree",
    "depth",
    "downstream_count",
]


class GNNError(Exception):
    """Raised for user-facing project three failures."""


def prepare_dataset(
    n_graphs: int,
    output: Path,
    seed: int = 0,
    min_nodes: int = 40,
    max_nodes: int = 80,
    avg_out_degree: float = 1.8,
    tightness: float = 1.5,
) -> dict[str, Any]:
    if n_graphs <= 0:
        raise GNNError("--n-graphs must be positive")
    if min_nodes <= 0 or max_nodes <= 0:
        raise GNNError("--min-nodes and --max-nodes must be positive")
    if min_nodes > max_nodes:
        raise GNNError("--min-nodes must be <= --max-nodes")

    rng = random.Random(seed)
    split_by_index = assign_splits(n_graphs, seed)
    records = []

    for graph_index in range(n_graphs):
        graph_seed = seed + graph_index
        n_nodes = rng.randint(min_nodes, max_nodes)
        graph = generate_graph(
            n_nodes=n_nodes,
            avg_out_degree=avg_out_degree,
            tightness=tightness,
            seed=graph_seed,
        )
        records.append(
            graph_to_record(
                graph=graph,
                graph_id=f"g{graph_index:04d}",
                split=split_by_index[graph_index],
            )
        )

    dataset = {
        "meta": {
            "seed": seed,
            "n_graphs": n_graphs,
            "min_nodes": min_nodes,
            "max_nodes": max_nodes,
            "avg_out_degree": avg_out_degree,
            "tightness": tightness,
            "split": split_counts(records),
            "feature_names": FEATURE_NAMES,
            "label": "1 if EDF finish_hours > deadline_hours else 0",
        },
        "graphs": records,
    }
    write_dataset(dataset, output)
    return dataset["meta"]


def assign_splits(n_graphs: int, seed: int) -> dict[int, str]:
    indices = list(range(n_graphs))
    rng = random.Random(seed + 100_003)
    rng.shuffle(indices)

    if n_graphs >= 3:
        val_count = max(1, round(n_graphs * 0.15))
        test_count = max(1, round(n_graphs * 0.15))
        train_count = max(1, n_graphs - val_count - test_count)
    else:
        train_count = n_graphs
        val_count = 0
        test_count = 0

    split_by_index: dict[int, str] = {}
    for index in indices[:train_count]:
        split_by_index[index] = "train"
    for index in indices[train_count : train_count + val_count]:
        split_by_index[index] = "val"
    for index in indices[train_count + val_count : train_count + val_count + test_count]:
        split_by_index[index] = "test"
    return split_by_index


def graph_to_record(graph: dict[str, Any], graph_id: str, split: str) -> dict[str, Any]:
    dag = to_networkx(graph)
    schedule = run_edf(graph)["schedule"]
    finish_by_id = {item["id"]: float(item["finish_hours"]) for item in schedule}
    node_attrs = {node["id"]: node for node in graph["nodes"]}
    depth_by_id = longest_predecessor_depth(dag)
    downstream_by_id = {node_id: len(nx.descendants(dag, node_id)) for node_id in dag.nodes}

    nodes = []
    for node in graph["nodes"]:
        node_id = node["id"]
        deadline = float(node_attrs[node_id]["deadline_hours"])
        features = [
            float(node_attrs[node_id]["duration_hours"]),
            deadline,
            float(dag.in_degree(node_id)),
            float(dag.out_degree(node_id)),
            float(depth_by_id[node_id]),
            float(downstream_by_id[node_id]),
        ]
        nodes.append(
            {
                "id": node_id,
                "features": features,
                "label": int(finish_by_id[node_id] > deadline),
            }
        )

    return {
        "graph_id": graph_id,
        "split": split,
        "source_meta": graph["meta"],
        "nodes": nodes,
        "edges": graph["edges"],
    }


def longest_predecessor_depth(dag: nx.DiGraph) -> dict[str, int]:
    depth = {node_id: 0 for node_id in dag.nodes}
    for node_id in nx.topological_sort(dag):
        predecessor_depths = [depth[pred] + 1 for pred in dag.predecessors(node_id)]
        if predecessor_depths:
            depth[node_id] = max(predecessor_depths)
    return depth


def write_dataset(dataset: dict[str, Any], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    path = output / "dataset.json"
    with path.open("w") as f:
        json.dump(dataset, f, indent=2, sort_keys=True)
        f.write("\n")


def load_dataset(data_dir: Path) -> dict[str, Any]:
    path = data_dir / "dataset.json"
    if not path.exists():
        raise GNNError(f"dataset not found: {path}")
    try:
        with path.open() as f:
            dataset = json.load(f)
    except json.JSONDecodeError as exc:
        raise GNNError(f"invalid dataset JSON: {exc}") from exc
    if not isinstance(dataset.get("graphs"), list):
        raise GNNError("dataset missing graphs list")
    return dataset


def records_for_split(dataset: dict[str, Any], split: str) -> list[dict[str, Any]]:
    return [record for record in dataset["graphs"] if record["split"] == split]


def split_counts(records: list[dict[str, Any]]) -> dict[str, int]:
    counts = {"train": 0, "val": 0, "test": 0}
    for record in records:
        counts[record["split"]] += 1
    return counts


def compute_feature_stats(records: list[dict[str, Any]]) -> dict[str, list[float]]:
    x, _ = feature_matrix_and_labels(records)
    if x.size == 0:
        raise GNNError("cannot compute feature stats from an empty split")
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return {"mean": mean.tolist(), "std": std.tolist()}


def normalize_features(x: np.ndarray, stats: dict[str, list[float]] | None) -> np.ndarray:
    if stats is None:
        return x
    mean = np.asarray(stats["mean"], dtype=np.float32)
    std = np.asarray(stats["std"], dtype=np.float32)
    return (x - mean) / std


def feature_matrix_and_labels(
    records: list[dict[str, Any]],
    stats: dict[str, list[float]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    features: list[list[float]] = []
    labels: list[int] = []
    for record in records:
        for node in record["nodes"]:
            features.append(node["features"])
            labels.append(int(node["label"]))
    x = np.asarray(features, dtype=np.float32)
    if x.size:
        x = normalize_features(x, stats)
    y = np.asarray(labels, dtype=np.int64)
    return x, y


def records_to_pyg(
    records: list[dict[str, Any]],
    stats: dict[str, list[float]] | None = None,
) -> list[Data]:
    data_list = []
    for record in records:
        x_np, y_np = feature_matrix_and_labels([record], stats=stats)
        node_ids = [node["id"] for node in record["nodes"]]
        node_index = {node_id: index for index, node_id in enumerate(node_ids)}
        edges = []
        for edge in record["edges"]:
            src = node_index[edge["src"]]
            dst = node_index[edge["dst"]]
            edges.append((src, dst))
            edges.append((dst, src))
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        if edge_index.numel() == 0:
            edge_index = torch.empty((2, 0), dtype=torch.long)
        data_list.append(
            Data(
                x=torch.tensor(x_np, dtype=torch.float32),
                edge_index=edge_index,
                y=torch.tensor(y_np, dtype=torch.long),
            )
        )
    return data_list

