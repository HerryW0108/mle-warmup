import json
import subprocess
import sys
from pathlib import Path

import networkx as nx

from p2_scheduler.scheduler import generate_graph, run_edf, to_networkx, write_json


ROOT = Path(__file__).resolve().parents[1]


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "p2_scheduler", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def parse_json_stdout(stdout: str) -> dict:
    lines = stdout.strip().splitlines()
    assert len(lines) == 1
    return json.loads(lines[0])


def five_node_graph() -> dict:
    return {
        "meta": {"name": "manual-five-node"},
        "nodes": [
            {"id": "n000", "duration_hours": 2.0, "deadline_hours": 2.0},
            {"id": "n001", "duration_hours": 3.0, "deadline_hours": 10.0},
            {"id": "n002", "duration_hours": 1.0, "deadline_hours": 4.0},
            {"id": "n003", "duration_hours": 4.0, "deadline_hours": 8.0},
            {"id": "n004", "duration_hours": 2.0, "deadline_hours": 7.0},
        ],
        "edges": [
            {"src": "n000", "dst": "n003"},
            {"src": "n001", "dst": "n003"},
            {"src": "n002", "dst": "n004"},
        ],
    }


def test_generator_is_deterministic_and_acyclic() -> None:
    first = generate_graph(n_nodes=25, avg_out_degree=1.8, tightness=1.5, seed=7)
    second = generate_graph(n_nodes=25, avg_out_degree=1.8, tightness=1.5, seed=7)
    assert first == second
    assert nx.is_directed_acyclic_graph(to_networkx(first))

    for seed in range(10):
        graph = generate_graph(n_nodes=30, avg_out_degree=2.2, tightness=1.3, seed=seed)
        assert nx.is_directed_acyclic_graph(to_networkx(graph))


def test_edf_metrics_on_hand_calculated_five_node_graph() -> None:
    result = run_edf(five_node_graph())
    assert result["schedule"] == [
        {"id": "n000", "start_hours": 0.0, "finish_hours": 2.0},
        {"id": "n002", "start_hours": 2.0, "finish_hours": 3.0},
        {"id": "n004", "start_hours": 3.0, "finish_hours": 5.0},
        {"id": "n001", "start_hours": 5.0, "finish_hours": 8.0},
        {"id": "n003", "start_hours": 8.0, "finish_hours": 12.0},
    ]
    assert result["metrics"] == {
        "makespan": 12.0,
        "total_tardiness": 4.0,
        "deadline_hit_rate": 0.8,
    }


def test_schedule_satisfies_dependency_constraints() -> None:
    graph = generate_graph(n_nodes=40, avg_out_degree=2.0, tightness=1.4, seed=11)
    result = run_edf(graph)
    schedule_by_id = {item["id"]: item for item in result["schedule"]}

    for edge in graph["edges"]:
        src_finish = schedule_by_id[edge["src"]]["finish_hours"]
        dst_start = schedule_by_id[edge["dst"]]["start_hours"]
        assert dst_start >= src_finish


def test_cli_gen_and_run(tmp_path: Path) -> None:
    graph_path = tmp_path / "graphs" / "g1.json"
    run_path = tmp_path / "runs" / "g1_edf.json"

    gen = run_cli(
        "gen",
        "--n-nodes",
        "12",
        "--avg-out-degree",
        "1.8",
        "--tightness",
        "1.5",
        "--seed",
        "7",
        "--output",
        str(graph_path),
    )
    assert gen.returncode == 0, gen.stderr
    gen_summary = parse_json_stdout(gen.stdout)
    assert gen_summary["ok"] is True
    assert gen_summary["n_nodes"] == 12
    assert graph_path.exists()

    run = run_cli(
        "run",
        "--graph",
        str(graph_path),
        "--policy",
        "edf",
        "--output",
        str(run_path),
    )
    assert run.returncode == 0, run.stderr
    metrics = parse_json_stdout(run.stdout)
    assert set(metrics) == {"makespan", "total_tardiness", "deadline_hit_rate"}
    assert run_path.exists()
    written = json.loads(run_path.read_text())
    assert len(written["schedule"]) == 12
    assert written["metrics"] == metrics


def test_cli_help_and_failure_modes(tmp_path: Path) -> None:
    for args in [("gen", "--help"), ("run", "--help")]:
        result = run_cli(*args)
        assert result.returncode == 0
        assert "usage:" in result.stdout

    graph_path = tmp_path / "graph.json"
    write_json(five_node_graph(), graph_path)
    bad_policy = run_cli(
        "run",
        "--graph",
        str(graph_path),
        "--policy",
        "fifo",
        "--output",
        str(tmp_path / "run.json"),
    )
    assert bad_policy.returncode != 0
    report = parse_json_stdout(bad_policy.stdout)
    assert report["ok"] is False

