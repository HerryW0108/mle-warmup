import csv
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_COLUMNS = [
    "task_id",
    "user_id",
    "plan_tier",
    "priority",
    "estimated_hours",
    "n_events",
    "n_reschedules",
    "first_event_ts",
    "last_event_ts",
    "outcome",
    "completed_late",
    "delay_hours",
]


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "p1_pipeline", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def parse_json_stdout(stdout: str) -> dict:
    lines = stdout.strip().splitlines()
    assert len(lines) == 1
    return json.loads(lines[0])


def write_raw_data(raw_dir: Path, users: list[dict], tasks: list[dict], events: list[dict]) -> None:
    raw_dir.mkdir(parents=True)
    with (raw_dir / "users.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["user_id", "signup_date", "plan_tier"])
        writer.writeheader()
        writer.writerows(users)
    with (raw_dir / "tasks.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "task_id",
                "user_id",
                "created_at",
                "due_at",
                "estimated_hours",
                "priority",
            ],
        )
        writer.writeheader()
        writer.writerows(tasks)
    with (raw_dir / "events.jsonl").open("w") as f:
        for event in events:
            f.write(json.dumps(event) + "\n")


def base_users() -> list[dict]:
    return [
        {"user_id": "u1", "signup_date": "2026-02-01", "plan_tier": "free"},
        {"user_id": "u2", "signup_date": "2026-02-02", "plan_tier": "pro"},
    ]


def test_build_and_validate_normal_sample(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    output = tmp_path / "processed" / "trajectories.parquet"
    write_raw_data(
        raw_dir,
        base_users(),
        [
            {
                "task_id": "t1",
                "user_id": "u1",
                "created_at": "2026-03-01T00:00:00",
                "due_at": "2026-03-01T04:00:00",
                "estimated_hours": "2.5",
                "priority": "high",
            },
            {
                "task_id": "t2",
                "user_id": "u2",
                "created_at": "2026-03-02T00:00:00",
                "due_at": "",
                "estimated_hours": "1.0",
                "priority": "med",
            },
        ],
        [
            {
                "event_id": "e2",
                "task_id": "t1",
                "user_id": "u1",
                "event_type": "task_completed",
                "ts": "2026-03-01T05:00:00",
                "payload": {},
            },
            {
                "event_id": "e1",
                "task_id": "t1",
                "user_id": "u1",
                "event_type": "task_created",
                "ts": "2026-03-01T00:00:00",
                "payload": {},
            },
            {
                "event_id": "e3",
                "task_id": "t2",
                "user_id": "u2",
                "event_type": "task_created",
                "ts": "2026-03-02T00:00:00",
                "payload": {},
            },
            {
                "event_id": "e4",
                "task_id": "t2",
                "user_id": "u2",
                "event_type": "task_started",
                "ts": "2026-03-02T01:00:00",
                "payload": {},
            },
        ],
    )

    build = run_cli("build", "--input-dir", str(raw_dir), "--output", str(output))
    assert build.returncode == 0, build.stderr
    build_summary = parse_json_stdout(build.stdout)
    assert build_summary["rows_out"] == 2

    df = pd.read_parquet(output)
    assert list(df.columns) == OUTPUT_COLUMNS
    assert set(df["task_id"]) == {"t1", "t2"}

    t1 = df.set_index("task_id").loc["t1"]
    assert t1["outcome"] == "completed"
    assert bool(t1["completed_late"]) is True
    assert t1["delay_hours"] == 1.0

    t2 = df.set_index("task_id").loc["t2"]
    assert t2["outcome"] == "ongoing"
    assert pd.isna(t2["completed_late"])
    assert pd.isna(t2["delay_hours"])

    validate = run_cli("validate", "--input", str(output), "--raw-dir", str(raw_dir))
    assert validate.returncode == 0, validate.stderr
    report = parse_json_stdout(validate.stdout)
    assert report["ok"] is True
    assert report["schema_matches"] is True
    assert report["event_sequences_start_with_task_created"] is True


def test_dirty_data_is_cleaned(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    output = tmp_path / "processed" / "trajectories.parquet"
    write_raw_data(
        raw_dir,
        [{"user_id": "u1", "signup_date": "2026-02-01", "plan_tier": "team"}],
        [
            {
                "task_id": "t1",
                "user_id": "u1",
                "created_at": "2026-03-01T00:00:00",
                "due_at": "2026-03-01T08:00:00",
                "estimated_hours": "2.0",
                "priority": "high",
            },
            {
                "task_id": "t_bad_user",
                "user_id": "u404",
                "created_at": "2026-03-01T00:00:00",
                "due_at": "2026-03-01T08:00:00",
                "estimated_hours": "2.0",
                "priority": "low",
            },
            {
                "task_id": "t_no_created",
                "user_id": "u1",
                "created_at": "2026-03-01T00:00:00",
                "due_at": "2026-03-01T08:00:00",
                "estimated_hours": "2.0",
                "priority": "med",
            },
        ],
        [
            {
                "event_id": "e1",
                "task_id": "t1",
                "user_id": "u1",
                "event_type": "task_created",
                "ts": "2026-03-01T00:00:00",
                "payload": {},
            },
            {
                "event_id": "e2",
                "task_id": "t1",
                "user_id": "u1",
                "event_type": "task_completed",
                "ts": "2026-03-01T01:00:00",
                "payload": {},
            },
            {
                "event_id": "e2",
                "task_id": "t1",
                "user_id": "u1",
                "event_type": "task_completed",
                "ts": "2026-03-01T01:00:00",
                "payload": {},
            },
            {
                "event_id": "e3",
                "task_id": "t999",
                "user_id": "u1",
                "event_type": "task_started",
                "ts": "2026-03-01T02:00:00",
                "payload": {},
            },
            {
                "event_id": "e4",
                "task_id": "t_bad_user",
                "user_id": "u404",
                "event_type": "task_created",
                "ts": "2026-03-01T00:00:00",
                "payload": {},
            },
            {
                "event_id": "e5",
                "task_id": "t_no_created",
                "user_id": "u1",
                "event_type": "task_started",
                "ts": "2026-03-01T00:30:00",
                "payload": {},
            },
        ],
    )

    build = run_cli("build", "--input-dir", str(raw_dir), "--output", str(output))
    assert build.returncode == 0, build.stderr
    summary = parse_json_stdout(build.stdout)
    assert summary["dropped_duplicate_events"] == 1
    assert summary["dropped_tasks_missing_user"] == 1
    assert summary["dropped_orphan_events"] == 2
    assert summary["dropped_tasks_bad_first_event"] == 1
    assert summary["rows_out"] == 1

    df = pd.read_parquet(output)
    assert df["task_id"].tolist() == ["t1"]


def test_validate_reports_bad_output_with_nonzero_exit(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    good_output = tmp_path / "processed" / "good.parquet"
    bad_output = tmp_path / "processed" / "bad.parquet"
    write_raw_data(
        raw_dir,
        base_users(),
        [
            {
                "task_id": "t1",
                "user_id": "u1",
                "created_at": "2026-03-01T00:00:00",
                "due_at": "2026-03-01T08:00:00",
                "estimated_hours": "2.0",
                "priority": "high",
            }
        ],
        [
            {
                "event_id": "e1",
                "task_id": "t1",
                "user_id": "u1",
                "event_type": "task_created",
                "ts": "2026-03-01T00:00:00",
                "payload": {},
            }
        ],
    )
    build = run_cli("build", "--input-dir", str(raw_dir), "--output", str(good_output))
    assert build.returncode == 0, build.stderr

    df = pd.read_parquet(good_output)
    df.loc[0, "outcome"] = "invalid"
    df.to_parquet(bad_output, index=False)

    validate = run_cli("validate", "--input", str(bad_output), "--raw-dir", str(raw_dir))
    assert validate.returncode != 0
    report = parse_json_stdout(validate.stdout)
    assert report["ok"] is False
    assert report["outcome_values_valid"] is False


def test_cli_help() -> None:
    for args in [("build", "--help"), ("validate", "--help")]:
        result = run_cli(*args)
        assert result.returncode == 0
        assert "usage:" in result.stdout

