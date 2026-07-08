from __future__ import annotations

import json
import os
import pickle
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler
from torch_geometric.loader import DataLoader

from .data import (
    FEATURE_NAMES,
    GNNError,
    compute_feature_stats,
    feature_matrix_and_labels,
    load_dataset,
    records_for_split,
    records_to_pyg,
)
from .model import GraphSageClassifier


def train(
    data_dir: Path,
    epochs: int,
    seed: int,
    output: Path,
    device_mode: str = "auto",
    hidden_channels: int = 32,
    batch_size: int = 32,
    learning_rate: float = 0.01,
    ddp: bool = False,
) -> dict[str, Any]:
    if epochs <= 0:
        raise GNNError("--epochs must be positive")

    set_seed(seed)
    ddp_state = setup_ddp(ddp, device_mode)
    rank = ddp_state["rank"]
    is_rank_zero = rank == 0
    device = ddp_state["device"]

    dataset = load_dataset(data_dir)
    train_records = records_for_split(dataset, "train")
    val_records = records_for_split(dataset, "val")
    test_records = records_for_split(dataset, "test")
    if not train_records or not val_records or not test_records:
        raise GNNError("dataset must contain non-empty train, val, and test splits")

    feature_stats = compute_feature_stats(train_records)
    train_data = records_to_pyg(train_records, stats=feature_stats)
    val_data = records_to_pyg(val_records, stats=feature_stats)
    test_data = records_to_pyg(test_records, stats=feature_stats)

    train_labels = np.concatenate([data.y.numpy() for data in train_data])
    class_weights = class_weight_tensor(train_labels, device)
    model = GraphSageClassifier(
        in_channels=len(FEATURE_NAMES),
        hidden_channels=hidden_channels,
    ).to(device)

    if ddp:
        device_ids = [device.index] if device.type == "cuda" else None
        model = DistributedDataParallel(model, device_ids=device_ids)

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    sampler = (
        DistributedSampler(
            train_data,
            num_replicas=ddp_state["world_size"],
            rank=rank,
            shuffle=True,
            seed=seed,
        )
        if ddp
        else None
    )
    loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
    )

    baseline = None
    baseline_metrics = None
    if is_rank_zero:
        output.mkdir(parents=True, exist_ok=True)
        baseline, baseline_metrics = train_baseline(
            train_records=train_records,
            val_records=val_records,
            test_records=test_records,
            stats=feature_stats,
            seed=seed,
        )

    history = []
    for epoch in range(1, epochs + 1):
        if sampler is not None:
            sampler.set_epoch(epoch)
        train_loss = train_one_epoch(model, loader, optimizer, criterion, device)
        if is_rank_zero:
            val_metrics = evaluate_gnn(model, val_data, device, batch_size=batch_size)
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_accuracy": val_metrics["accuracy"],
                    "val_f1": val_metrics["f1"],
                }
            )
            print(
                f"epoch={epoch} train_loss={train_loss:.4f} val_f1={val_metrics['f1']:.4f}",
                file=sys.stderr,
            )
        if ddp:
            dist.barrier()

    result: dict[str, Any] = {}
    if is_rank_zero:
        gnn_val = evaluate_gnn(model, val_data, device, batch_size=batch_size)
        gnn_test = evaluate_gnn(model, test_data, device, batch_size=batch_size)
        result = {
            "ok": True,
            "seed": seed,
            "device": str(device),
            "ddp": ddp,
            "epochs": epochs,
            "output": str(output),
            "gnn": {"val": gnn_val, "test": gnn_test},
            "baseline": baseline_metrics,
        }
        write_training_artifacts(
            output=output,
            model=model,
            baseline=baseline,
            result=result,
            history=history,
            feature_stats=feature_stats,
            hidden_channels=hidden_channels,
        )
    if ddp:
        dist.barrier()
        dist.destroy_process_group()
    return result


def evaluate(
    data_dir: Path,
    model_path: Path,
    device_mode: str = "auto",
    batch_size: int = 32,
) -> dict[str, Any]:
    if not model_path.exists():
        raise GNNError(f"model not found: {model_path}")
    device = resolve_device(device_mode)
    checkpoint = torch.load(model_path, map_location=device)
    feature_stats = checkpoint["feature_stats"]

    dataset = load_dataset(data_dir)
    val_data = records_to_pyg(records_for_split(dataset, "val"), stats=feature_stats)
    test_data = records_to_pyg(records_for_split(dataset, "test"), stats=feature_stats)

    model = GraphSageClassifier(
        in_channels=len(FEATURE_NAMES),
        hidden_channels=int(checkpoint["hidden_channels"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    gnn_val = evaluate_gnn(model, val_data, device, batch_size=batch_size)
    gnn_test = evaluate_gnn(model, test_data, device, batch_size=batch_size)

    result = {
        "ok": True,
        "device": str(device),
        "model": str(model_path),
        "gnn": {"val": gnn_val, "test": gnn_test},
    }
    baseline_path = model_path.parent / "baseline.pkl"
    if baseline_path.exists():
        with baseline_path.open("rb") as f:
            baseline = pickle.load(f)
        result["baseline"] = evaluate_baseline_from_dataset(dataset, baseline, feature_stats)
    return result


def summarize_runs(run_dirs: list[Path], output: Path) -> dict[str, Any]:
    if not run_dirs:
        raise GNNError("--runs must include at least one run directory")
    rows = []
    for run_dir in run_dirs:
        metrics_path = run_dir / "metrics.json"
        if not metrics_path.exists():
            raise GNNError(f"metrics file not found: {metrics_path}")
        with metrics_path.open() as f:
            rows.append(json.load(f))

    summary = {
        "ok": True,
        "runs": [str(path) for path in run_dirs],
        "n_runs": len(rows),
        "gnn": aggregate_metric_rows([row["gnn"]["test"] for row in rows]),
        "baseline": aggregate_metric_rows([row["baseline"]["test"] for row in rows]),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
        f.write("\n")
    write_summary_markdown(output.with_suffix(".md"), summary)
    return summary


def setup_ddp(ddp: bool, device_mode: str) -> dict[str, Any]:
    if not ddp:
        return {"rank": 0, "world_size": 1, "device": resolve_device(device_mode)}

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    device = resolve_device(device_mode, local_rank=local_rank)
    return {"rank": rank, "world_size": world_size, "device": device}


def resolve_device(device_mode: str, local_rank: int | None = None) -> torch.device:
    if device_mode not in {"auto", "cpu", "cuda"}:
        raise GNNError("--device must be one of: auto, cpu, cuda")
    if device_mode == "cpu":
        return torch.device("cpu")
    if device_mode == "cuda" and not torch.cuda.is_available():
        raise GNNError("CUDA was requested but is not available")
    if device_mode == "auto" and not torch.cuda.is_available():
        return torch.device("cpu")

    if local_rank is not None:
        torch.cuda.set_device(local_rank)
        return torch.device("cuda", local_rank)
    return torch.device("cuda")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def class_weight_tensor(labels: np.ndarray, device: torch.device) -> torch.Tensor:
    counts = np.bincount(labels, minlength=2).astype(np.float32)
    counts = np.where(counts == 0, 1.0, counts)
    weights = counts.sum() / (2.0 * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.CrossEntropyLoss,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_nodes = 0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        logits = model(batch.x, batch.edge_index)
        loss = criterion(logits, batch.y)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * int(batch.y.numel())
        total_nodes += int(batch.y.numel())
    return round(total_loss / max(1, total_nodes), 6)


@torch.no_grad()
def evaluate_gnn(
    model: torch.nn.Module,
    data_list: list[Any],
    device: torch.device,
    batch_size: int = 32,
) -> dict[str, float]:
    model.eval()
    y_true = []
    y_pred = []
    for batch in DataLoader(data_list, batch_size=batch_size, shuffle=False):
        batch = batch.to(device)
        logits = model(batch.x, batch.edge_index)
        predictions = logits.argmax(dim=1).detach().cpu().numpy()
        y_pred.extend(predictions.tolist())
        y_true.extend(batch.y.detach().cpu().numpy().tolist())
    return classification_metrics(np.asarray(y_true), np.asarray(y_pred))


def train_baseline(
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    test_records: list[dict[str, Any]],
    stats: dict[str, list[float]],
    seed: int,
) -> tuple[LogisticRegression, dict[str, dict[str, float]]]:
    x_train, y_train = feature_matrix_and_labels(train_records, stats=stats)
    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=seed,
    )
    model.fit(x_train, y_train)
    return model, {
        "val": evaluate_baseline(model, val_records, stats),
        "test": evaluate_baseline(model, test_records, stats),
    }


def evaluate_baseline(
    model: LogisticRegression,
    records: list[dict[str, Any]],
    stats: dict[str, list[float]],
) -> dict[str, float]:
    x, y_true = feature_matrix_and_labels(records, stats=stats)
    y_pred = model.predict(x)
    return classification_metrics(y_true, y_pred)


def evaluate_baseline_from_dataset(
    dataset: dict[str, Any],
    model: LogisticRegression,
    stats: dict[str, list[float]],
) -> dict[str, dict[str, float]]:
    return {
        "val": evaluate_baseline(model, records_for_split(dataset, "val"), stats),
        "test": evaluate_baseline(model, records_for_split(dataset, "test"), stats),
    }


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "f1": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 6),
    }


def write_training_artifacts(
    output: Path,
    model: torch.nn.Module,
    baseline: LogisticRegression | None,
    result: dict[str, Any],
    history: list[dict[str, Any]],
    feature_stats: dict[str, list[float]],
    hidden_channels: int,
) -> None:
    base_model = model.module if isinstance(model, DistributedDataParallel) else model
    checkpoint = {
        "model_state_dict": base_model.state_dict(),
        "feature_names": FEATURE_NAMES,
        "feature_stats": feature_stats,
        "hidden_channels": hidden_channels,
        "seed": result["seed"],
    }
    torch.save(checkpoint, output / "model.pt")
    if baseline is not None:
        with (output / "baseline.pkl").open("wb") as f:
            pickle.dump(baseline, f)
    write_json(result, output / "metrics.json")
    write_json({"history": history}, output / "history.json")
    write_comparison_markdown(output / "comparison.md", result)
    write_curve(output / "training_curve.png", history)


def write_json(payload: dict[str, Any], path: Path) -> None:
    with path.open("w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")


def write_comparison_markdown(path: Path, result: dict[str, Any]) -> None:
    lines = [
        "# GNN vs Baseline",
        "",
        "| Model | Test Accuracy | Test F1 |",
        "| --- | ---: | ---: |",
        f"| GNN | {result['gnn']['test']['accuracy']:.6f} | {result['gnn']['test']['f1']:.6f} |",
        (
            f"| Logistic regression | {result['baseline']['test']['accuracy']:.6f} | "
            f"{result['baseline']['test']['f1']:.6f} |"
        ),
        "",
    ]
    path.write_text("\n".join(lines))


def write_summary_markdown(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Project Three Seed Summary",
        "",
        "| Model | Mean Test Accuracy | Mean Test F1 |",
        "| --- | ---: | ---: |",
        (
            f"| GNN | {summary['gnn']['accuracy_mean']:.6f} | "
            f"{summary['gnn']['f1_mean']:.6f} |"
        ),
        (
            f"| Logistic regression | {summary['baseline']['accuracy_mean']:.6f} | "
            f"{summary['baseline']['f1_mean']:.6f} |"
        ),
        "",
    ]
    path.write_text("\n".join(lines))


def write_curve(path: Path, history: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_f1 = [row["val_f1"] for row in history]

    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(epochs, train_loss, label="train loss", color="#1f77b4")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("train loss")
    ax2 = ax1.twinx()
    ax2.plot(epochs, val_f1, label="val F1", color="#d62728")
    ax2.set_ylabel("val F1")
    lines = ax1.get_lines() + ax2.get_lines()
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def aggregate_metric_rows(rows: list[dict[str, float]]) -> dict[str, float]:
    accuracy = np.asarray([row["accuracy"] for row in rows], dtype=np.float32)
    f1 = np.asarray([row["f1"] for row in rows], dtype=np.float32)
    return {
        "accuracy_mean": round(float(accuracy.mean()), 6),
        "accuracy_std": round(float(accuracy.std(ddof=0)), 6),
        "f1_mean": round(float(f1.mean()), 6),
        "f1_std": round(float(f1.std(ddof=0)), 6),
    }

