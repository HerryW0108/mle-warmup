import json
import subprocess
import sys
from pathlib import Path

import torch

from p2_scheduler.scheduler import run_edf
from p3_gnn.data import (
    FEATURE_NAMES,
    graph_to_record,
    prepare_dataset,
    records_to_pyg,
)
from p3_gnn.model import GraphSageClassifier
from p3_gnn.training import resolve_device


ROOT = Path(__file__).resolve().parents[1]


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "p3_gnn", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def parse_json_stdout(stdout: str) -> dict:
    lines = stdout.strip().splitlines()
    assert len(lines) == 1
    return json.loads(lines[0])


def manual_graph() -> dict:
    return {
        "meta": {"name": "manual-label-graph"},
        "nodes": [
            {"id": "n000", "duration_hours": 2.0, "deadline_hours": 3.0},
            {"id": "n001", "duration_hours": 3.0, "deadline_hours": 4.0},
            {"id": "n002", "duration_hours": 1.0, "deadline_hours": 10.0},
        ],
        "edges": [
            {"src": "n000", "dst": "n002"},
            {"src": "n001", "dst": "n002"},
        ],
    }


def test_labels_match_edf_finish_vs_deadline() -> None:
    graph = manual_graph()
    record = graph_to_record(graph, graph_id="manual", split="train")
    schedule = run_edf(graph)["schedule"]
    finish_by_id = {item["id"]: item["finish_hours"] for item in schedule}
    deadline_by_id = {node["id"]: node["deadline_hours"] for node in graph["nodes"]}

    labels_by_id = {node["id"]: node["label"] for node in record["nodes"]}
    expected = {
        node_id: int(finish_by_id[node_id] > deadline_by_id[node_id])
        for node_id in finish_by_id
    }
    assert labels_by_id == expected


def test_prepare_is_reproducible_and_splits_by_graph(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    prepare_dataset(
        n_graphs=10,
        output=first,
        seed=3,
        min_nodes=4,
        max_nodes=6,
        avg_out_degree=1.2,
        tightness=1.4,
    )
    prepare_dataset(
        n_graphs=10,
        output=second,
        seed=3,
        min_nodes=4,
        max_nodes=6,
        avg_out_degree=1.2,
        tightness=1.4,
    )

    assert (first / "dataset.json").read_text() == (second / "dataset.json").read_text()
    dataset = json.loads((first / "dataset.json").read_text())
    graph_splits = {record["graph_id"]: record["split"] for record in dataset["graphs"]}
    assert len(graph_splits) == 10
    assert set(graph_splits.values()) == {"train", "val", "test"}


def test_model_forward_shape() -> None:
    record = graph_to_record(manual_graph(), graph_id="manual", split="train")
    data = records_to_pyg([record])[0]
    model = GraphSageClassifier(in_channels=len(FEATURE_NAMES), hidden_channels=8)
    logits = model(data.x, data.edge_index)
    assert logits.shape == (data.num_nodes, 2)


def test_device_resolution_cpu_and_auto() -> None:
    assert resolve_device("cpu").type == "cpu"
    if not torch.cuda.is_available():
        assert resolve_device("auto").type == "cpu"


def test_cli_prepare_and_help(tmp_path: Path) -> None:
    for args in [("prepare", "--help"), ("train", "--help"), ("eval", "--help")]:
        result = run_cli(*args)
        assert result.returncode == 0
        assert "usage:" in result.stdout

    output = tmp_path / "data"
    result = run_cli(
        "prepare",
        "--n-graphs",
        "6",
        "--seed",
        "5",
        "--min-nodes",
        "4",
        "--max-nodes",
        "5",
        "--output",
        str(output),
    )
    assert result.returncode == 0, result.stderr
    summary = parse_json_stdout(result.stdout)
    assert summary["ok"] is True
    assert summary["n_graphs"] == 6
    assert (output / "dataset.json").exists()

