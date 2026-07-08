from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .data import GNNError, prepare_dataset
from .training import evaluate, summarize_runs, train


def _print_json(payload: dict) -> None:
    print(json.dumps(payload, sort_keys=True))


def _prepare(args: argparse.Namespace) -> int:
    try:
        meta = prepare_dataset(
            n_graphs=args.n_graphs,
            output=Path(args.output),
            seed=args.seed,
            min_nodes=args.min_nodes,
            max_nodes=args.max_nodes,
            avg_out_degree=args.avg_out_degree,
            tightness=args.tightness,
        )
    except GNNError as exc:
        print(str(exc), file=sys.stderr)
        _print_json({"ok": False, "errors": [str(exc)]})
        return 1
    _print_json({"ok": True, "output": args.output, **meta})
    return 0


def _train(args: argparse.Namespace) -> int:
    try:
        result = train(
            data_dir=Path(args.data),
            epochs=args.epochs,
            seed=args.seed,
            output=Path(args.output),
            device_mode=args.device,
            hidden_channels=args.hidden_channels,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            ddp=args.ddp,
        )
    except GNNError as exc:
        print(str(exc), file=sys.stderr)
        _print_json({"ok": False, "errors": [str(exc)]})
        return 1
    if result:
        _print_json(result)
    return 0


def _eval(args: argparse.Namespace) -> int:
    try:
        result = evaluate(
            data_dir=Path(args.data),
            model_path=Path(args.model),
            device_mode=args.device,
            batch_size=args.batch_size,
        )
    except GNNError as exc:
        print(str(exc), file=sys.stderr)
        _print_json({"ok": False, "errors": [str(exc)]})
        return 1
    _print_json(result)
    return 0


def _summarize(args: argparse.Namespace) -> int:
    try:
        result = summarize_runs(
            run_dirs=[Path(path) for path in args.runs],
            output=Path(args.output),
        )
    except GNNError as exc:
        print(str(exc), file=sys.stderr)
        _print_json({"ok": False, "errors": [str(exc)]})
        return 1
    _print_json(result)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m p3_gnn",
        description="Prepare DAG scheduling data and train a GNN deadline-miss classifier.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare", help="build the GNN scheduling dataset")
    prepare.add_argument("--n-graphs", type=int, required=True, help="number of graphs")
    prepare.add_argument("--output", required=True, help="output dataset directory")
    prepare.add_argument("--seed", type=int, default=0, help="dataset seed")
    prepare.add_argument("--min-nodes", type=int, default=40, help="minimum graph nodes")
    prepare.add_argument("--max-nodes", type=int, default=80, help="maximum graph nodes")
    prepare.add_argument(
        "--avg-out-degree",
        type=float,
        default=1.8,
        help="target average outgoing degree",
    )
    prepare.add_argument(
        "--tightness",
        type=float,
        default=1.5,
        help="deadline tightness passed to the project two generator",
    )
    prepare.set_defaults(func=_prepare)

    train_parser = subparsers.add_parser("train", help="train GNN and baseline models")
    train_parser.add_argument("--data", required=True, help="dataset directory")
    train_parser.add_argument("--epochs", type=int, required=True, help="training epochs")
    train_parser.add_argument("--seed", type=int, required=True, help="random seed")
    train_parser.add_argument("--output", required=True, help="run output directory")
    train_parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="device selection",
    )
    train_parser.add_argument(
        "--hidden-channels",
        type=int,
        default=32,
        help="GraphSAGE hidden dimension",
    )
    train_parser.add_argument("--batch-size", type=int, default=32, help="batch size")
    train_parser.add_argument("--lr", type=float, default=0.01, help="learning rate")
    train_parser.add_argument("--ddp", action="store_true", help="run under torchrun DDP")
    train_parser.set_defaults(func=_train)

    eval_parser = subparsers.add_parser("eval", help="evaluate a trained GNN model")
    eval_parser.add_argument("--data", required=True, help="dataset directory")
    eval_parser.add_argument("--model", required=True, help="model.pt path")
    eval_parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="device selection",
    )
    eval_parser.add_argument("--batch-size", type=int, default=32, help="batch size")
    eval_parser.set_defaults(func=_eval)

    summarize = subparsers.add_parser("summarize", help="summarize multiple seed runs")
    summarize.add_argument("--runs", nargs="+", required=True, help="run directories")
    summarize.add_argument("--output", required=True, help="summary JSON path")
    summarize.set_defaults(func=_summarize)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)

