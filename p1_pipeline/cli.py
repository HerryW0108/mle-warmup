import argparse
import json
import sys
from pathlib import Path

from .pipeline import PipelineError, build_dataset, validate_dataset


def _print_json(payload: dict) -> None:
    print(json.dumps(payload, sort_keys=True, default=str))


def _build(args: argparse.Namespace) -> int:
    try:
        summary = build_dataset(Path(args.input_dir), Path(args.output))
    except PipelineError as exc:
        print(str(exc), file=sys.stderr)
        _print_json({"ok": False, "errors": [str(exc)]})
        return 1
    _print_json(summary)
    return 0


def _validate(args: argparse.Namespace) -> int:
    try:
        report = validate_dataset(Path(args.input), Path(args.raw_dir))
    except PipelineError as exc:
        print(str(exc), file=sys.stderr)
        _print_json({"ok": False, "errors": [str(exc)]})
        return 1
    _print_json(report)
    return 0 if report["ok"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m p1_pipeline",
        description="Build and validate the project-one trajectory table.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser(
        "build",
        help="read raw logs and write the trajectory table parquet",
    )
    build.add_argument(
        "--input-dir",
        required=True,
        help="directory containing users.csv, tasks.csv, and events.jsonl",
    )
    build.add_argument(
        "--output",
        required=True,
        help="output parquet path, e.g. data/processed/trajectories.parquet",
    )
    build.set_defaults(func=_build)

    validate = subparsers.add_parser(
        "validate",
        help="validate a trajectory parquet against the raw input directory",
    )
    validate.add_argument(
        "--input",
        required=True,
        help="trajectory parquet path produced by the build command",
    )
    validate.add_argument(
        "--raw-dir",
        required=True,
        help="directory containing the raw users.csv, tasks.csv, and events.jsonl",
    )
    validate.set_defaults(func=_validate)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)

