from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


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

STRING_COLUMNS = ["task_id", "user_id", "plan_tier", "priority", "outcome"]
INT_COLUMNS = ["n_events", "n_reschedules"]
FLOAT_COLUMNS = ["estimated_hours", "delay_hours"]
TIMESTAMP_COLUMNS = ["first_event_ts", "last_event_ts"]
ALLOWED_EVENTS = {
    "task_created",
    "task_started",
    "task_rescheduled",
    "task_completed",
    "task_abandoned",
}
ALLOWED_OUTCOMES = {"completed", "abandoned", "ongoing"}


class PipelineError(Exception):
    """Raised for user-facing pipeline failures."""


@dataclass
class CleanResult:
    trajectories: pd.DataFrame
    tasks: pd.DataFrame
    events: pd.DataFrame
    stats: dict[str, Any]


def build_dataset(input_dir: Path, output: Path) -> dict[str, Any]:
    result = clean_raw_data(input_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.trajectories.to_parquet(output, index=False)
    return {
        "ok": True,
        "output": str(output),
        "rows_out": int(len(result.trajectories)),
        **_json_ready(result.stats),
    }


def validate_dataset(input_path: Path, raw_dir: Path) -> dict[str, Any]:
    if not input_path.exists():
        raise PipelineError(f"input parquet not found: {input_path}")
    actual = pd.read_parquet(input_path)
    expected_result = clean_raw_data(raw_dir)
    expected = expected_result.trajectories

    checks: dict[str, bool] = {}
    checks["schema_matches"] = _schema_matches(actual)
    checks["task_id_non_null_unique"] = (
        "task_id" in actual.columns
        and actual["task_id"].notna().all()
        and actual["task_id"].is_unique
    )
    checks["outcome_values_valid"] = (
        "outcome" in actual.columns
        and set(actual["outcome"].dropna().astype(str)).issubset(ALLOWED_OUTCOMES)
    )
    checks["timestamps_ordered"] = _timestamps_ordered(actual)
    checks["event_id_unique"] = expected_result.events["event_id"].is_unique
    checks["events_have_known_tasks"] = expected_result.events["task_id"].isin(
        expected_result.tasks["task_id"]
    ).all()
    checks["tasks_have_known_users"] = expected_result.tasks["plan_tier"].notna().all()
    checks["event_sequences_start_with_task_created"] = _events_start_with_created(
        expected_result.events
    )
    checks["row_count_matches_cleaned_tasks"] = len(actual) == len(expected)
    checks["values_match_rebuilt_output"] = checks["schema_matches"] and _outputs_equal(
        actual, expected
    )

    checks = {name: bool(passed) for name, passed in checks.items()}
    errors = [name for name, passed in checks.items() if not passed]
    return {
        "ok": not errors,
        "rows": int(len(actual)),
        "expected_rows": int(len(expected)),
        "errors": errors,
        **checks,
    }


def clean_raw_data(raw_dir: Path) -> CleanResult:
    users = _read_users(raw_dir / "users.csv")
    tasks = _read_tasks(raw_dir / "tasks.csv")
    events = _read_events(raw_dir / "events.jsonl")

    stats: dict[str, Any] = {
        "rows_users_raw": len(users),
        "rows_tasks_raw": len(tasks),
        "rows_events_raw": len(events),
    }

    users = _dedupe_by_key(users, "user_id", stats, "dropped_duplicate_users")
    tasks = _dedupe_by_key(tasks, "task_id", stats, "dropped_duplicate_tasks")
    events = _dedupe_by_key(events, "event_id", stats, "dropped_duplicate_events")

    task_required = (
        tasks["task_id"].notna()
        & tasks["user_id"].notna()
        & tasks["estimated_hours"].notna()
        & tasks["priority"].notna()
        & tasks["created_at"].notna()
    )
    stats["dropped_malformed_tasks"] = int((~task_required).sum())
    tasks = tasks.loc[task_required].copy()

    valid_user = tasks["user_id"].isin(users["user_id"])
    stats["dropped_tasks_missing_user"] = int((~valid_user).sum())
    tasks = tasks.loc[valid_user].merge(
        users[["user_id", "plan_tier"]], on="user_id", how="left"
    )

    event_required = (
        events["event_id"].notna()
        & events["task_id"].notna()
        & events["event_type"].isin(ALLOWED_EVENTS)
        & events["ts"].notna()
    )
    stats["dropped_malformed_events"] = int((~event_required).sum())
    events = events.loc[event_required].copy()

    orphan_event = ~events["task_id"].isin(tasks["task_id"])
    stats["dropped_orphan_events"] = int(orphan_event.sum())
    events = events.loc[~orphan_event].copy()
    events = events.sort_values(["task_id", "ts", "event_id"]).reset_index(drop=True)

    trajectories, kept_task_ids, sequence_stats = _build_trajectories(tasks, events)
    stats.update(sequence_stats)
    clean_tasks = tasks.loc[tasks["task_id"].isin(kept_task_ids)].copy()
    clean_events = events.loc[events["task_id"].isin(kept_task_ids)].copy()

    stats["rows_tasks_clean"] = int(len(clean_tasks))
    stats["rows_events_clean"] = int(len(clean_events))
    stats["kept_missing_due_at"] = int(clean_tasks["due_at"].isna().sum())

    return CleanResult(
        trajectories=_coerce_output_schema(trajectories),
        tasks=clean_tasks.reset_index(drop=True),
        events=clean_events.reset_index(drop=True),
        stats=stats,
    )


def _read_users(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise PipelineError(f"users.csv not found: {path}")
    users = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {"user_id", "signup_date", "plan_tier"}
    _require_columns(users, required, path)
    users["user_id"] = _clean_string(users["user_id"])
    users["plan_tier"] = _clean_string(users["plan_tier"])
    return users


def _read_tasks(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise PipelineError(f"tasks.csv not found: {path}")
    tasks = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {
        "task_id",
        "user_id",
        "created_at",
        "due_at",
        "estimated_hours",
        "priority",
    }
    _require_columns(tasks, required, path)
    for column in ["task_id", "user_id", "priority"]:
        tasks[column] = _clean_string(tasks[column])
    tasks["created_at"] = _parse_datetime(tasks["created_at"])
    tasks["due_at"] = _parse_datetime(tasks["due_at"].replace("", pd.NA))
    tasks["estimated_hours"] = pd.to_numeric(tasks["estimated_hours"], errors="coerce")
    return tasks


def _read_events(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise PipelineError(f"events.jsonl not found: {path}")
    rows = []
    with path.open() as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise PipelineError(f"invalid JSON on {path}:{line_number}: {exc}") from exc
            rows.append(row)
    events = pd.DataFrame(rows)
    required = {"event_id", "task_id", "user_id", "event_type", "ts", "payload"}
    _require_columns(events, required, path)
    for column in ["event_id", "task_id", "user_id", "event_type"]:
        events[column] = _clean_string(events[column])
    events["ts"] = _parse_datetime(events["ts"])
    events["payload"] = events["payload"].map(lambda value: value if isinstance(value, dict) else {})
    return events


def _require_columns(df: pd.DataFrame, required: set[str], path: Path) -> None:
    missing = sorted(required - set(df.columns))
    if missing:
        raise PipelineError(f"{path} missing required columns: {missing}")


def _clean_string(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().replace("", pd.NA)


def _parse_datetime(values: Any) -> pd.Series | pd.Timestamp:
    return pd.to_datetime(values, format="ISO8601", errors="coerce")


def _dedupe_by_key(
    df: pd.DataFrame, key: str, stats: dict[str, Any], stat_name: str
) -> pd.DataFrame:
    duplicate_rows = df.duplicated(subset=[key], keep="first")
    stats[stat_name] = int(duplicate_rows.sum())
    return df.loc[~duplicate_rows].copy()


def _build_trajectories(
    tasks: pd.DataFrame, events: pd.DataFrame
) -> tuple[pd.DataFrame, set[str], dict[str, int]]:
    rows: list[dict[str, Any]] = []
    kept_task_ids: set[str] = set()
    tasks_without_events = 0
    tasks_bad_first_event = 0
    grouped_events = {task_id: group for task_id, group in events.groupby("task_id", sort=False)}

    for task in tasks.sort_values("task_id").itertuples(index=False):
        task_events = grouped_events.get(task.task_id)
        if task_events is None or task_events.empty:
            tasks_without_events += 1
            continue
        task_events = task_events.sort_values(["ts", "event_id"]).reset_index(drop=True)
        if task_events.iloc[0]["event_type"] != "task_created":
            tasks_bad_first_event += 1
            continue

        terminal_events = task_events.loc[
            task_events["event_type"].isin(["task_completed", "task_abandoned"])
        ]
        if terminal_events.empty:
            outcome = "ongoing"
            completion_ts = None
        else:
            terminal = terminal_events.iloc[-1]
            outcome = "completed" if terminal["event_type"] == "task_completed" else "abandoned"
            completion_ts = terminal["ts"] if outcome == "completed" else None

        due_at = _effective_due_at(task.due_at, task_events)
        completed_late, delay_hours = _completion_delay(outcome, completion_ts, due_at)

        rows.append(
            {
                "task_id": task.task_id,
                "user_id": task.user_id,
                "plan_tier": task.plan_tier,
                "priority": task.priority,
                "estimated_hours": float(task.estimated_hours),
                "n_events": int(len(task_events)),
                "n_reschedules": int((task_events["event_type"] == "task_rescheduled").sum()),
                "first_event_ts": task_events.iloc[0]["ts"],
                "last_event_ts": task_events.iloc[-1]["ts"],
                "outcome": outcome,
                "completed_late": completed_late,
                "delay_hours": delay_hours,
            }
        )
        kept_task_ids.add(task.task_id)

    stats = {
        "dropped_tasks_without_events": int(tasks_without_events),
        "dropped_tasks_bad_first_event": int(tasks_bad_first_event),
    }
    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS), kept_task_ids, stats


def _effective_due_at(original_due_at: pd.Timestamp | Any, events: pd.DataFrame) -> pd.Timestamp | pd.NaT:
    due_at = original_due_at
    reschedules = events.loc[events["event_type"] == "task_rescheduled"]
    for payload in reschedules["payload"]:
        new_due_at = _parse_datetime(payload.get("new_due_at"))
        if not pd.isna(new_due_at):
            due_at = new_due_at
    return due_at


def _completion_delay(
    outcome: str, completion_ts: pd.Timestamp | None, due_at: pd.Timestamp | pd.NaT
) -> tuple[bool | pd._libs.missing.NAType, float]:
    if outcome != "completed" or completion_ts is None or pd.isna(due_at):
        return pd.NA, np.nan
    delay = max(0.0, (completion_ts - due_at).total_seconds() / 3600.0)
    return bool(completion_ts > due_at), delay


def _coerce_output_schema(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        df = pd.DataFrame(columns=OUTPUT_COLUMNS)
    df = df.loc[:, OUTPUT_COLUMNS].copy()
    for column in STRING_COLUMNS:
        df[column] = df[column].astype("string")
    for column in INT_COLUMNS:
        df[column] = df[column].astype("int64")
    df["estimated_hours"] = df["estimated_hours"].astype("float64")
    df["delay_hours"] = df["delay_hours"].astype("float64")
    for column in TIMESTAMP_COLUMNS:
        df[column] = pd.to_datetime(df[column])
    df["completed_late"] = df["completed_late"].astype("boolean")
    return df


def _schema_matches(df: pd.DataFrame) -> bool:
    if list(df.columns) != OUTPUT_COLUMNS:
        return False
    return (
        all(pd.api.types.is_string_dtype(df[column]) or df[column].dtype == object for column in STRING_COLUMNS)
        and all(pd.api.types.is_integer_dtype(df[column]) for column in INT_COLUMNS)
        and all(pd.api.types.is_float_dtype(df[column]) for column in FLOAT_COLUMNS)
        and all(pd.api.types.is_datetime64_any_dtype(df[column]) for column in TIMESTAMP_COLUMNS)
        and pd.api.types.is_bool_dtype(df["completed_late"])
    )


def _timestamps_ordered(df: pd.DataFrame) -> bool:
    if not set(TIMESTAMP_COLUMNS).issubset(df.columns):
        return False
    first_ts = pd.to_datetime(df["first_event_ts"], errors="coerce")
    last_ts = pd.to_datetime(df["last_event_ts"], errors="coerce")
    return first_ts.notna().all() and last_ts.notna().all() and (first_ts <= last_ts).all()


def _events_start_with_created(events: pd.DataFrame) -> bool:
    if events.empty:
        return True
    for _, group in events.groupby("task_id"):
        ordered = group.sort_values(["ts", "event_id"])
        if ordered.iloc[0]["event_type"] != "task_created":
            return False
    return True


def _outputs_equal(actual: pd.DataFrame, expected: pd.DataFrame) -> bool:
    if list(actual.columns) != OUTPUT_COLUMNS:
        return False
    actual_norm = _coerce_output_schema(actual).sort_values("task_id").reset_index(drop=True)
    expected_norm = _coerce_output_schema(expected).sort_values("task_id").reset_index(drop=True)
    if len(actual_norm) != len(expected_norm):
        return False
    for column in STRING_COLUMNS + INT_COLUMNS + TIMESTAMP_COLUMNS:
        if not actual_norm[column].equals(expected_norm[column]):
            return False
    for column in FLOAT_COLUMNS:
        actual_values = actual_norm[column].to_numpy(dtype=float)
        expected_values = expected_norm[column].to_numpy(dtype=float)
        if not np.allclose(actual_values, expected_values, equal_nan=True):
            return False
    actual_bool = actual_norm["completed_late"]
    expected_bool = expected_norm["completed_late"]
    return (
        actual_bool.isna().equals(expected_bool.isna())
        and actual_bool.fillna(False).equals(expected_bool.fillna(False))
    )


def _json_ready(payload: dict[str, Any]) -> dict[str, Any]:
    ready = {}
    for key, value in payload.items():
        if isinstance(value, (np.integer,)):
            ready[key] = int(value)
        elif isinstance(value, (np.floating,)):
            ready[key] = float(value)
        elif isinstance(value, (np.bool_,)):
            ready[key] = bool(value)
        else:
            ready[key] = value
    return ready
