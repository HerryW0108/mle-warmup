import argparse
import json
import sys
from pathlib import Path

from .scheduler import SchedulerError, generate_graph, load_graph, run_edf, write_json


def _print_json(payload: dict) -> None:
    print(json.dumps(payload, sort_keys=True))


def _gen(args: argparse.Namespace) -> int:
    try:
        graph = generate_graph(
            n_nodes=args.n_nodes,
            avg_out_degree=args.avg_out_degree,
            tightness=args.tightness,
            seed=args.seed,
        )
        write_json(graph, Path(args.output))
    except SchedulerError as exc:
        print(str(exc), file=sys.stderr)
        _print_json({"ok": False, "errors": [str(exc)]})
        return 1
    _print_json(
        {
            "ok": True,
            "output": args.output,
            "n_nodes": len(graph["nodes"]),
            "n_edges": len(graph["edges"]),
            "seed": args.seed,
        }
    )
    return 0


def _run(args: argparse.Namespace) -> int:
    if args.policy != "edf":
        message = f"unsupported policy: {args.policy}"
        print(message, file=sys.stderr)
        _print_json({"ok": False, "errors": [message]})
        return 1
    try:
        graph = load_graph(Path(args.graph))
        result = run_edf(graph)
        write_json(result, Path(args.output))
    except SchedulerError as exc:
        print(str(exc), file=sys.stderr)
        _print_json({"ok": False, "errors": [str(exc)]})
        return 1
    _print_json(result["metrics"])
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m p2_scheduler",
        description="Generate random DAGs and run the EDF scheduler.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    gen = subparsers.add_parser("gen", help="generate a random DAG JSON file")
    gen.add_argument("--n-nodes", type=int, required=True, help="number of DAG nodes")
    gen.add_argument(
        "--avg-out-degree",
        type=float,
        required=True,
        help="target average outgoing degree",
    )
    gen.add_argument(
        "--tightness",
        type=float,
        required=True,
        help="deadline tightness; smaller values create tighter deadlines",
    )
    gen.add_argument("--seed", type=int, required=True, help="random seed")
    gen.add_argument("--output", required=True, help="output graph JSON path")
    gen.set_defaults(func=_gen)

    run = subparsers.add_parser("run", help="run a scheduling policy on a graph")
    run.add_argument("--graph", required=True, help="input graph JSON path")
    run.add_argument("--policy", required=True, help="scheduling policy, currently edf")
    run.add_argument("--output", required=True, help="output run JSON path")
    run.set_defaults(func=_run)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)

