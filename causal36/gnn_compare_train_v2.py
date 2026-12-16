"""V2 single-branch GAT comparison across four graph priors.

Unlike the V1 comparison trainer, this module uses the V2 protocol:
controlled-Chronics training, the original V2 train/validation group split
recovered from gnn_v2_metrics.json, and untouched raw-Chronics external test.
Causal graphs remain fault-specific: each sample selects its B matrix using
causal_index, which is checked against initial_fault.
"""
from __future__ import annotations

import csv
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .common import save_json
from .gnn_compare_model import SingleGraphGAT
from .gnn_data_v2 import _load_causal_bank
from .gnn_train import _seed_all, _metrics
from .gnn_train_v2 import (
    _load_dataset, _check_pair, _censored_regression_loss,
    _censored_regression_metrics,
)


GRAPH_ORDER = (
    "causal_unmasked",
    "causal_mask05",
    "physical",
    "fully_connected",
)
GRAPH_LABELS = {
    "causal_unmasked": "Unmasked causal graph (mask=1.0)",
    "causal_mask05": "Masked causal graph (mask=0.5)",
    "physical": "Physical line graph",
    "fully_connected": "Fully connected graph",
}


def _dataset_signature(train: dict[str, np.ndarray], test: dict[str, np.ndarray],
                       train_idx: np.ndarray, val_idx: np.ndarray) -> str:
    """Stable signature so cached runs cannot be reused with different NPZ data/splits."""
    digest = hashlib.sha256()
    for label, data, keys in (
        ("train", train, ("X", "y_failures", "y_class", "y_reg_valid", "y_reg_censored",
                           "group_id", "chronic_id", "initial_fault", "causal_index",
                           "causal_fault_ids", "A_phys", "A_causal_bank", "feature_names")),
        ("test", test, ("X", "y_failures", "y_class", "y_reg_valid", "y_reg_censored",
                         "chronic_id", "initial_fault", "causal_index", "causal_fault_ids",
                         "A_phys", "A_causal_bank", "feature_names")),
    ):
        digest.update(label.encode("utf-8"))
        for key in keys:
            if key not in data:
                continue
            arr = np.ascontiguousarray(data[key])
            digest.update(key.encode("utf-8"))
            digest.update(str(arr.shape).encode("ascii"))
            digest.update(str(arr.dtype).encode("ascii"))
            digest.update(arr.tobytes())
    for label, indices in (("train_idx", train_idx), ("val_idx", val_idx)):
        arr = np.ascontiguousarray(indices, dtype=np.int64)
        digest.update(label.encode("utf-8"))
        digest.update(arr.tobytes())
    return digest.hexdigest()


def _recover_original_split(train: dict[str, np.ndarray], metrics_path: Path):
    """Recover exactly the train/validation groups used by the V2 dual-GNN run."""
    if not metrics_path.exists():
        raise FileNotFoundError(
            f"Cannot find {metrics_path}. Run gnn-train-v2 first so the original "
            "train/validation group IDs are recorded in gnn_v2_metrics.json."
        )
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    split = metrics.get("split", {})
    if "train_group_ids" not in split or "validation_group_ids" not in split:
        raise KeyError(
            f"{metrics_path} does not contain split.train_group_ids and "
            "split.validation_group_ids."
        )

    groups = np.asarray(train["group_id"], dtype=np.int64)
    unique_groups = set(np.unique(groups).tolist())
    train_groups = set(int(x) for x in split["train_group_ids"])
    val_groups = set(int(x) for x in split["validation_group_ids"])
    if train_groups & val_groups:
        raise ValueError("Original V2 train and validation Chronics groups overlap.")
    if train_groups | val_groups != unique_groups:
        missing = sorted(unique_groups - (train_groups | val_groups))
        extra = sorted((train_groups | val_groups) - unique_groups)
        raise ValueError(
            "The split saved in gnn_v2_metrics.json does not exactly cover the current "
            f"training dataset. Missing groups={missing[:10]}, extra groups={extra[:10]}. "
            "Do not silently create a new split; check that the metrics and NPZ belong together."
        )

    train_idx = np.flatnonzero(np.isin(groups, list(train_groups))).astype(np.int64)
    val_idx = np.flatnonzero(np.isin(groups, list(val_groups))).astype(np.int64)
    if not len(train_idx) or not len(val_idx):
        raise ValueError("Recovered V2 train or validation partition is empty.")
    if split.get("n_train") is not None and int(split["n_train"]) != len(train_idx):
        raise ValueError(
            f"Train sample count mismatch: metrics={split['n_train']}, current={len(train_idx)}"
        )
    if split.get("n_validation") is not None and int(split["n_validation"]) != len(val_idx):
        raise ValueError(
            "Validation sample count mismatch: "
            f"metrics={split['n_validation']}, current={len(val_idx)}"
        )
    return train_idx, val_idx, sorted(train_groups), sorted(val_groups), split


def _get_topk_from_report(train_dataset: Path) -> int:
    """Read the Top-K used to build the V2 mask=0.5 causal bank."""
    candidates = [
        train_dataset.with_name(f"{train_dataset.stem}_report.json"),
        train_dataset.with_suffix(".report.json"),
    ]
    for path in candidates:
        if path.exists():
            report = json.loads(path.read_text(encoding="utf-8"))
            value = report.get("causal_graph", {}).get("topk_per_target_line")
            if value is not None:
                return int(value)
    # The V2 data-generation default is 8. The loaded bank is still verified
    # against the mask=0.5 CSV files below, so a mismatch fails loudly.
    print("[gnn-compare-v2][warn] dataset report not found; assuming causal Top-K=8", flush=True)
    return 8


def _load_graph_banks(
    outdir: Path,
    train: dict[str, np.ndarray],
    test: dict[str, np.ndarray],
    topk: int,
):
    """Load four graph priors while preserving the V2 fault-specific B bank."""
    n_nodes = int(train["X"].shape[1])
    A_phys = np.asarray(train["A_phys"], dtype=np.float32)
    A_mask05 = np.asarray(train["A_causal_bank"], dtype=np.float32)
    fault_ids = np.asarray(train["causal_fault_ids"], dtype=np.int64)

    if A_phys.shape != (n_nodes, n_nodes):
        raise ValueError(f"A_phys shape {A_phys.shape}; expected {(n_nodes, n_nodes)}")
    if not np.isfinite(A_phys).all() or not np.allclose(A_phys, A_phys.T, atol=1e-6):
        raise ValueError("A_phys must be finite and symmetric")
    if not np.allclose(np.diag(A_phys), 0.0, atol=1e-6):
        raise ValueError("A_phys must not contain self-loops before model preprocessing")
    if A_mask05.shape != (len(fault_ids), n_nodes, n_nodes):
        raise ValueError("A_causal_bank dimensions do not match causal_fault_ids and line count")

    # The V2 train/test pair must contain the exact same physical graph and
    # fault-specific mask=0.5 bank. _check_pair above already checks this; keep
    # explicit checks here to make graph provenance visible in this module.
    if not np.array_equal(np.asarray(test["causal_fault_ids"], dtype=np.int64), fault_ids):
        raise ValueError("Train/test causal_fault_ids differ")
    if not np.allclose(np.asarray(test["A_causal_bank"], dtype=np.float32), A_mask05,
                       rtol=1e-6, atol=1e-7):
        raise ValueError("Train/test mask=0.5 causal banks differ")

    # Reconstruct mask=0.5 from its source CSVs when available and verify the
    # NPZ bank was generated from this exact causal-results directory.
    mask05_folder = outdir / "causal_results_csv" / "mask_0.5"
    mask1_folder = outdir / "causal_results_csv" / "mask_1"
    if mask05_folder.is_dir() and any(mask05_folder.glob("causal_B_anomaly_F*.csv")):
        ids05, bank05_csv, info05 = _load_causal_bank(outdir, n_nodes, 0.5, topk)
        if not np.array_equal(ids05, fault_ids):
            raise ValueError("mask_0.5 CSV fault IDs do not match the V2 dataset causal_fault_ids")
        if not np.allclose(bank05_csv, A_mask05, rtol=1e-5, atol=1e-6):
            diff = float(np.max(np.abs(bank05_csv - A_mask05)))
            raise ValueError(
                "Rebuilt mask=0.5 causal bank does not match the training NPZ "
                f"(max abs diff={diff:.3g}). Check output folder and dataset provenance."
            )
    else:
        info05 = {
            "source_folder": "A_causal_bank in V2 training dataset",
            "n_fault_specific_matrices": int(len(fault_ids)),
            "topk_per_target_line": int(topk),
            "note": "mask_0.5 CSV directory unavailable; using the stored V2 bank",
        }

    if not mask1_folder.is_dir():
        raise FileNotFoundError(
            f"Missing unmasked causal matrices: {mask1_folder}. "
            "Run `python run_pipeline.py fit --out output --masks 0.5 1.0` first."
        )
    ids1, A_unmasked, info1 = _load_causal_bank(outdir, n_nodes, 1.0, topk)
    if not np.array_equal(ids1, fault_ids):
        missing = sorted(set(fault_ids.tolist()) - set(ids1.tolist()))
        extra = sorted(set(ids1.tolist()) - set(fault_ids.tolist()))
        raise ValueError(
            "mask=1.0 and mask=0.5 causal fault IDs must be identical. "
            f"Missing in mask=1.0={missing[:10]}, extra={extra[:10]}"
        )

    A_full = np.ones((n_nodes, n_nodes), dtype=np.float32)
    np.fill_diagonal(A_full, 0.0)

    graphs = {
        "causal_unmasked": A_unmasked,
        "causal_mask05": A_mask05,
        "physical": A_phys,
        "fully_connected": A_full,
    }
    info = {
        "causal_unmasked": {
            **info1,
            "description": "Fault-specific mask=1.0 B matrices; no attenuation of non-physical effects; same Top-K as mask=0.5",
            "directed": True,
            "signed": True,
            "orientation": "A[target, source]; B[i,j] means line j causes line i",
        },
        "causal_mask05": {
            **info05,
            "description": "Fault-specific mask=0.5 B matrices; non-physical effects multiplied by 0.5; same Top-K",
            "directed": True,
            "signed": True,
            "orientation": "A[target, source]; B[i,j] means line j causes line i",
        },
        "physical": {
            "description": "Undirected line graph: two line nodes are adjacent when they share a substation",
            "directed": False,
            "signed": False,
            "source": "A_phys stored in both V2 NPZ datasets",
        },
        "fully_connected": {
            "description": "All distinct line nodes are connected; self-loops are added during common preprocessing",
            "directed": False,
            "signed": False,
        },
    }
    return graphs, info, fault_ids


def _normalise_adjacency(raw: np.ndarray, *, signed: bool, device: torch.device) -> torch.Tensor:
    """Add self-loops and row-normalize a shared matrix or a matrix bank."""
    A = torch.as_tensor(raw, dtype=torch.float32)
    if A.ndim not in (2, 3):
        raise ValueError(f"Adjacency must be [N,N] or [K,N,N], got {tuple(A.shape)}")
    n_nodes = A.shape[-1]
    if A.shape[-2] != n_nodes:
        raise ValueError(f"Adjacency must be square, got {tuple(A.shape)}")
    eye = torch.eye(n_nodes, dtype=A.dtype, device=A.device)
    A = A.clone() + (eye if A.ndim == 2 else eye.unsqueeze(0))
    degree = A.abs().sum(dim=-1) if signed else A.sum(dim=-1)
    A = A / degree.clamp_min(1e-8).unsqueeze(-1)
    return A.to(device)


def _make_loader(data_tensors, indices=None, *, batch_size: int, shuffle: bool, seed: int | None = None):
    tensors = data_tensors if indices is None else tuple(t[indices] for t in data_tensors)
    dataset = TensorDataset(*tensors)
    generator = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(int(seed))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)


def _predict(model, loader, graph_name, adjacency_t, device):
    model.eval()
    y_reg_true, y_reg_pred, y_cls_true, y_cls_pred = [], [], [], []
    valid_rows, censored_rows, probabilities, causal_indices = [], [], [], []
    with torch.no_grad():
        for xb, yrb, ycb, rvb, rcb, cib in loader:
            xb = xb.to(device)
            cib = cib.to(device)
            adjacency = adjacency_t[cib] if graph_name.startswith("causal_") else adjacency_t
            pred_reg, logits = model(xb, adjacency)
            probs = torch.softmax(logits, dim=-1)
            y_reg_true.extend(yrb.numpy().tolist())
            y_reg_pred.extend(pred_reg.cpu().numpy().tolist())
            y_cls_true.extend(ycb.numpy().tolist())
            y_cls_pred.extend(logits.argmax(dim=-1).cpu().numpy().tolist())
            valid_rows.extend(rvb.numpy().tolist())
            censored_rows.extend(rcb.numpy().tolist())
            probabilities.extend(probs.cpu().numpy().tolist())
            causal_indices.extend(cib.cpu().numpy().tolist())
    return {
        "y_reg_true": np.asarray(y_reg_true, dtype=np.float32),
        "y_reg_pred": np.asarray(y_reg_pred, dtype=np.float32),
        "y_cls_true": np.asarray(y_cls_true, dtype=np.int64),
        "y_cls_pred": np.asarray(y_cls_pred, dtype=np.int64),
        "reg_valid": np.asarray(valid_rows, dtype=bool),
        "reg_censored": np.asarray(censored_rows, dtype=bool),
        "probabilities": np.asarray(probabilities, dtype=np.float32),
        "causal_index": np.asarray(causal_indices, dtype=np.int64),
    }


def _regression_subset_metrics(y_true, y_pred, mask):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if not np.any(mask):
        return {"n": 0, "MAE": None, "RMSE": None, "R2": None}
    yt, yp = y_true[mask], y_pred[mask]
    err = yp - yt
    denom = float(np.sum((yt - yt.mean()) ** 2))
    return {
        "n": int(len(yt)),
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "R2": float(1.0 - np.sum(err ** 2) / denom) if denom > 1e-12 else None,
    }


def _train_one(
    *, graph_name: str, graph_info: dict[str, Any], adjacency_raw: np.ndarray,
    X_train: np.ndarray, y_reg: np.ndarray, y_cls: np.ndarray,
    reg_valid: np.ndarray, reg_censored: np.ndarray,
    causal_index: np.ndarray, train_idx: np.ndarray, val_idx: np.ndarray,
    test: dict[str, np.ndarray], X_test: np.ndarray, causal_fault_ids: np.ndarray,
    target_definition: str,
    dataset_signature: str,
    adjacency_t: torch.Tensor, feature_mean: np.ndarray, feature_std: np.ndarray,
    device: torch.device, output_dir: Path,
    seed: int, epochs: int, batch_size: int, hidden_dim: int, learning_rate: float,
    dropout: float, patience: int, lambda_reg: float, lambda_cls: float,
    overwrite: bool,
):
    started = time.monotonic()
    run_dir = output_dir / graph_name / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.json"
    history_path = run_dir / "training_history.json"
    pred_npz_path = run_dir / "test_predictions.npz"
    pred_csv_path = run_dir / "test_predictions.csv"
    model_path = run_dir / "best_model.pt"

    requested_hyperparameters = {
        "epochs": int(epochs), "batch_size": int(batch_size),
        "hidden_dim": int(hidden_dim), "learning_rate": float(learning_rate),
        "dropout": float(dropout), "patience": int(patience),
        "lambda_reg": float(lambda_reg), "lambda_cls": float(lambda_cls),
        "dataset_signature": str(dataset_signature),
        "target_definition": str(target_definition),
    }
    if all(p.exists() for p in (metrics_path, history_path, pred_npz_path, pred_csv_path, model_path)) and not overwrite:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if metrics.get("hyperparameters") != requested_hyperparameters:
            raise FileExistsError(
                f"{run_dir} already contains a completed run with different hyperparameters. "
                "Use --overwrite to replace it, or choose a new --out directory."
            )
        print(f"[gnn-compare-v2][skip] {graph_name} seed={seed} already completed", flush=True)
        history = json.loads(history_path.read_text(encoding="utf-8"))["history"]
        with np.load(pred_npz_path, allow_pickle=False) as p:
            pred = {k: np.asarray(p[k]) for k in p.files}
        return metrics, history, pred

    _seed_all(seed)
    n_features = int(X_train.shape[-1])
    model = SingleGraphGAT(in_dim=n_features, hidden_dim=hidden_dim, dropout=dropout).to(device)
    parameter_count = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    counts = np.bincount(y_cls[train_idx], minlength=3).astype(np.float32)
    class_weights = np.minimum(len(train_idx) / (3.0 * np.maximum(counts, 1.0)), 10.0)
    cls_loss_fn = nn.CrossEntropyLoss(
        weight=torch.as_tensor(class_weights, dtype=torch.float32, device=device)
    )

    X_t = torch.as_tensor(X_train, dtype=torch.float32)
    yr_t = torch.as_tensor(y_reg, dtype=torch.float32)
    yc_t = torch.as_tensor(y_cls, dtype=torch.long)
    rv_t = torch.as_tensor(reg_valid, dtype=torch.bool)
    rc_t = torch.as_tensor(reg_censored, dtype=torch.bool)
    ci_t = torch.as_tensor(causal_index, dtype=torch.long)
    train_tensors = (X_t, yr_t, yc_t, rv_t, rc_t, ci_t)
    train_loader = _make_loader(train_tensors, train_idx, batch_size=batch_size, shuffle=True, seed=seed + 99173)
    val_loader = _make_loader(train_tensors, val_idx, batch_size=batch_size, shuffle=False)

    X_test_t = torch.as_tensor(X_test, dtype=torch.float32)
    y_test_reg_t = torch.as_tensor(np.asarray(test["y_failures"], dtype=np.float32))
    y_test_cls_t = torch.as_tensor(np.asarray(test["y_class"], dtype=np.int64))
    test_valid_t = torch.as_tensor(np.asarray(test["y_reg_valid"], dtype=bool))
    test_censored_t = torch.as_tensor(
        np.asarray(test.get("y_reg_censored", np.zeros(len(test["X"]), dtype=bool)), dtype=bool)
    )
    test_ci_t = torch.as_tensor(np.asarray(test["causal_index"], dtype=np.int64))
    test_loader = DataLoader(
        TensorDataset(
            X_test_t, y_test_reg_t, y_test_cls_t, test_valid_t, test_censored_t, test_ci_t
        ),
        batch_size=batch_size, shuffle=False,
    )

    def run_epoch(loader, training: bool):
        model.train(training)
        total_loss = total_cls = total_n = 0.0
        total_reg = total_reg_n = 0.0
        total_reg_exact = total_reg_censored = 0
        for xb, yrb, ycb, rvb, rcb, cib in loader:
            xb, yrb, ycb = xb.to(device), yrb.to(device), ycb.to(device)
            rvb, rcb, cib = rvb.to(device), rcb.to(device), cib.to(device)
            adjacency = adjacency_t[cib] if graph_name.startswith("causal_") else adjacency_t
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(training):
                pred_reg, pred_cls = model(xb, adjacency)
                loss_reg, n_exact, n_censored = _censored_regression_loss(
                    pred_reg, yrb, rvb, rcb
                )
                loss_cls = cls_loss_fn(pred_cls, ycb)
                loss = lambda_reg * loss_reg + lambda_cls * loss_cls
                if training:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    optimizer.step()
            batch_n = len(xb)
            total_loss += float(loss.detach()) * batch_n
            total_cls += float(loss_cls.detach()) * batch_n
            total_n += batch_n
            n_supervised = n_exact + n_censored
            if n_supervised:
                total_reg += float(loss_reg.detach()) * n_supervised
                total_reg_n += n_supervised
                total_reg_exact += n_exact
                total_reg_censored += n_censored
        return {
            "loss": total_loss / max(total_n, 1),
            "reg_loss": total_reg / max(total_reg_n, 1),
            "cls_loss": total_cls / max(total_n, 1),
            "regression_valid_samples": int(total_reg_n),
            "regression_exact_samples": int(total_reg_exact),
            "regression_censored_samples": int(total_reg_censored),
        }

    best_val, best_epoch, wait, best_state = float("inf"), 0, 0, None
    history: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(train_loader, True)
        val_metrics = run_epoch(val_loader, False)
        history.append({"epoch": epoch, "train": train_metrics, "validation": val_metrics})
        print(
            f"[gnn-compare-v2:{graph_name}:seed{seed}] epoch {epoch:03d}/{epochs} "
            f"train={train_metrics['loss']:.4f} "
            f"(reg={train_metrics['reg_loss']:.4f}, cls={train_metrics['cls_loss']:.4f}) "
            f"val={val_metrics['loss']:.4f} "
            f"(reg={val_metrics['reg_loss']:.4f}, cls={val_metrics['cls_loss']:.4f})",
            flush=True,
        )
        if val_metrics["loss"] < best_val - 1e-5:
            best_val = float(val_metrics["loss"])
            best_epoch = epoch
            wait = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                print(
                    f"[gnn-compare-v2:{graph_name}:seed{seed}] early stopping at epoch {epoch}; "
                    f"best epoch={best_epoch}", flush=True,
                )
                break
    if best_state is None:
        raise RuntimeError(f"No best checkpoint was produced for {graph_name} seed={seed}")
    model.load_state_dict(best_state)

    train_eval_loader = _make_loader(train_tensors, train_idx, batch_size=batch_size, shuffle=False)
    val_eval_loader = _make_loader(train_tensors, val_idx, batch_size=batch_size, shuffle=False)
    train_pred = _predict(model, train_eval_loader, graph_name, adjacency_t, device)
    val_pred = _predict(model, val_eval_loader, graph_name, adjacency_t, device)
    test_pred = _predict(model, test_loader, graph_name, adjacency_t, device)

    def pack_metrics(pred):
        base = _metrics(pred["y_reg_true"], pred["y_reg_pred"], pred["y_cls_true"], pred["y_cls_pred"], pred["reg_valid"])
        censored_metrics = _censored_regression_metrics(
            pred["y_reg_true"], pred["y_reg_pred"], pred["reg_censored"]
        )
        base["n_regression_censored"] = censored_metrics["n"]
        base["regression_censored"] = censored_metrics
        base["n_regression_unlabelled"] = int(
            len(pred["reg_valid"])
            - int(pred["reg_valid"].sum())
            - int(pred["reg_censored"].sum())
        )
        base["n_regression_excluded"] = base["n_regression_unlabelled"]
        nonzero_mask = pred["reg_valid"] & (pred["y_reg_true"] > 0)
        base["regression_nonzero"] = _regression_subset_metrics(
            pred["y_reg_true"], pred["y_reg_pred"], nonzero_mask
        )
        return base

    test_metrics = pack_metrics(test_pred)
    metrics = {
        "version": 3,
        "target_schema_version": int(np.asarray(test.get("target_schema_version", 1)).item()),
        "dataset_signature": str(dataset_signature),
        "graph": graph_name,
        "graph_label": GRAPH_LABELS[graph_name],
        "seed": int(seed),
        "parameter_count": parameter_count,
        "best_epoch": int(best_epoch),
        "best_validation_loss": float(best_val),
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "n_train": int(len(train_idx)),
        "n_validation": int(len(val_idx)),
        "n_external_test": int(len(test["X"])),
        "train": pack_metrics(train_pred),
        "validation": pack_metrics(val_pred),
        "external_raw_chronics_test": test_metrics,
        "graph_info": graph_info,
        "class_weights": class_weights.tolist(),
        "loss_weights": {"regression": float(lambda_reg), "classification": float(lambda_cls)},
        "hyperparameters": requested_hyperparameters,
        "training_history": history,
        "evaluation_protocol": (
            "V2 protocol: train on controlled operating conditions; select checkpoint by the "
            "original group-disjoint validation partition; test on the untouched raw-Chronics "
            "external set. Exact regression labels use Smooth-L1; max-depth right-censored "
            "lower bounds use one-sided loss. Regression metrics are reported on exact labels; "
            "censored lower-bound satisfaction is reported separately. Classification uses every sample."
        ),
    }

    n_test = len(test_pred["y_reg_true"])
    chronic_ids = np.asarray(test.get("chronic_id", np.asarray([""] * n_test))).astype(str)
    scenario_ids = np.asarray(test.get("scenario_id", np.arange(n_test)), dtype=np.int64)
    initial_faults = np.asarray(test["initial_fault"], dtype=np.int64)
    renewable_actual = np.asarray(test.get("renewable_penetration_actual", np.full(n_test, np.nan)), dtype=float)
    selected_fault_ids = causal_fault_ids[test_pred["causal_index"]]
    with pred_csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "sample_index", "chronic_id", "scenario_id", "initial_fault",
            "renewable_penetration_actual", "y_failures_true", "y_failures_pred",
            "regression_valid", "regression_censored", "risk_class_true", "risk_class_pred",
            "prob_safe", "prob_warning", "prob_emergency", "causal_matrix_fault_id",
        ])
        for i in range(n_test):
            writer.writerow([
                i, chronic_ids[i], int(scenario_ids[i]), int(initial_faults[i]),
                float(renewable_actual[i]), float(test_pred["y_reg_true"][i]),
                float(test_pred["y_reg_pred"][i]), int(test_pred["reg_valid"][i]),
                int(test_pred["reg_censored"][i]),
                int(test_pred["y_cls_true"][i]), int(test_pred["y_cls_pred"][i]),
                *[float(x) for x in test_pred["probabilities"][i]], int(selected_fault_ids[i]),
            ])
    np.savez_compressed(pred_npz_path, **test_pred)
    save_json(metrics_path, metrics)
    save_json(history_path, {"history": history})
    torch.save({
        "model_state_dict": model.state_dict(),
        "graph": graph_name,
        "graph_info": graph_info,
        "in_dim": n_features,
        "hidden_dim": int(hidden_dim),
        "dropout": float(dropout),
        "feature_mean": np.asarray(feature_mean, dtype=np.float32).tolist(),
        "feature_std": np.asarray(feature_std, dtype=np.float32).tolist(),
        "adjacency_raw": np.asarray(adjacency_raw, dtype=np.float32),
        "adjacency_normalized": adjacency_t.detach().cpu().numpy(),
        "causal_fault_ids": causal_fault_ids,
        "causal_selection": "per-sample causal_index maps to initial_fault; no averaging",
        "best_epoch": int(best_epoch),
        "target_definition": str(target_definition),
        "training_mode": "controlled",
        "test_mode": "raw",
    }, model_path)
    return metrics, history, test_pred


def _write_csv(path: Path, rows: list[dict[str, Any]]):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _summarize(all_metrics: dict[str, list[dict[str, Any]]], output_dir: Path):
    metric_paths = {
        "accuracy": ("external_raw_chronics_test", "classification_accuracy"),
        "macro_F1": ("external_raw_chronics_test", "macro_F1"),
        "warning_recall": ("external_raw_chronics_test", "warning_recall_class1"),
        "emergency_recall": ("external_raw_chronics_test", "emergency_recall_class2"),
        "MAE": ("external_raw_chronics_test", "MAE_failures"),
        "RMSE": ("external_raw_chronics_test", "RMSE_failures"),
        "R2": ("external_raw_chronics_test", "R2_failures"),
        "nonzero_MAE": ("external_raw_chronics_test", "regression_nonzero", "MAE"),
        "nonzero_RMSE": ("external_raw_chronics_test", "regression_nonzero", "RMSE"),
        "nonzero_R2": ("external_raw_chronics_test", "regression_nonzero", "R2"),
        "censored_n": ("external_raw_chronics_test", "regression_censored", "n"),
        "censored_lower_bound_satisfaction": (
            "external_raw_chronics_test", "regression_censored", "lower_bound_satisfaction_rate"
        ),
        "censored_mean_shortfall": (
            "external_raw_chronics_test", "regression_censored", "mean_lower_bound_shortfall"
        ),
    }
    per_seed_rows = []
    summary_rows = []
    for graph_name in GRAPH_ORDER:
        records = all_metrics.get(graph_name, [])
        if not records:
            continue
        for record in records:
            row = {
                "graph": graph_name,
                "graph_label": GRAPH_LABELS[graph_name],
                "seed": record["seed"],
                "parameter_count": record["parameter_count"],
                "best_epoch": record["best_epoch"],
            }
            test_metrics = record["external_raw_chronics_test"]
            for col, path in metric_paths.items():
                value = test_metrics
                for key in path[1:]:
                    value = value.get(key) if isinstance(value, dict) else None
                row[col] = value
            per_seed_rows.append(row)

        summary = {
            "graph": graph_name,
            "graph_label": GRAPH_LABELS[graph_name],
            "n_seeds": len(records),
            "parameter_count_mean": float(np.mean([r["parameter_count"] for r in records])),
        }
        for col in metric_paths:
            values = np.asarray([row[col] for row in per_seed_rows if row["graph"] == graph_name and row[col] is not None], dtype=float)
            summary[f"{col}_mean"] = float(values.mean()) if len(values) else None
            summary[f"{col}_std"] = float(values.std(ddof=1)) if len(values) > 1 else (0.0 if len(values) == 1 else None)
        summary_rows.append(summary)
    _write_csv(output_dir / "per_seed_metrics.csv", per_seed_rows)
    _write_csv(output_dir / "summary_mean_std.csv", summary_rows)
    save_json(output_dir / "summary_mean_std.json", summary_rows)
    return per_seed_rows, summary_rows


def _plot_results(all_histories, all_predictions, all_metrics, output_dir: Path):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[gnn-compare-v2][warn] matplotlib unavailable; plots skipped", flush=True)
        return

    # Training/validation curves: mean and sample-standard-deviation bands.
    panels = [
        ("train", "loss", "Training total loss"),
        ("validation", "loss", "Validation total loss"),
        ("validation", "reg_loss", "Validation regression loss"),
        ("validation", "cls_loss", "Validation classification loss"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, (part, key, title) in zip(axes.flat, panels):
        for graph_name in GRAPH_ORDER:
            histories = all_histories.get(graph_name, [])
            if not histories:
                continue
            curves = [[float(item[part][key]) for item in h] for h in histories]
            max_len = max(map(len, curves))
            arr = np.full((len(curves), max_len), np.nan, dtype=np.float64)
            for i, curve in enumerate(curves):
                arr[i, :len(curve)] = curve
            mean = np.nanmean(arr, axis=0)
            std = np.zeros(max_len, dtype=np.float64)
            for j in range(max_len):
                vals = arr[:, j]
                vals = vals[np.isfinite(vals)]
                if len(vals) > 1:
                    std[j] = vals.std(ddof=1)
            x = np.arange(1, max_len + 1)
            ax.plot(x, mean, label=GRAPH_LABELS[graph_name])
            ax.fill_between(x, mean - std, mean + std, alpha=0.15)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, alpha=0.25)
    axes.flat[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "loss_curves_mean_std.png", dpi=180)
    plt.close(fig)

    # External test prediction curves; all graph conditions share test row order.
    fig, ax = plt.subplots(figsize=(13, 6))
    rows = []
    reference_y = None
    reference_valid = None
    reference_censored = None
    plotted_graphs = [g for g in GRAPH_ORDER if all_predictions.get(g)]
    for graph_pos, graph_name in enumerate(plotted_graphs):
        records = all_predictions.get(graph_name, [])
        if not records:
            continue
        y_true = records[0]["y_reg_true"]
        valid = records[0]["reg_valid"]
        censored = records[0]["reg_censored"]
        if reference_y is None:
            reference_y, reference_valid = y_true, valid
            reference_censored = censored
        else:
            if (not np.array_equal(y_true, reference_y)
                    or not np.array_equal(valid, reference_valid)
                    or not np.array_equal(censored, reference_censored)):
                raise RuntimeError("External test labels/order differ across graph comparisons")
        pred_stack = np.stack([r["y_reg_pred"] for r in records], axis=0)
        pred_mean = pred_stack.mean(axis=0)
        valid_ids = np.flatnonzero(valid)
        order = valid_ids[np.lexsort((valid_ids, y_true[valid_ids]))]
        if graph_pos == 0:
            ax.plot(np.arange(len(order)), y_true[order], linewidth=2.2, label="Ground truth")
        ax.plot(np.arange(len(order)), pred_mean[order], linewidth=1.4, label=f"{GRAPH_LABELS[graph_name]} (seed mean)")
        for i in range(len(y_true)):
            rows.append({
                "graph": graph_name,
                "sample_index": i,
                "y_failures_true": float(y_true[i]),
                "y_failures_pred_mean": float(pred_mean[i]),
                "regression_valid": int(valid[i]),
                "regression_censored": int(censored[i]),
                "prediction_std_across_seeds": float(pred_stack[:, i].std(ddof=1)) if len(records) > 1 else 0.0,
            })
    ax.set_title("External raw-Chronics test: failure-count prediction")
    ax.set_xlabel("Test samples sorted by true additional failure count")
    ax.set_ylabel("Additional failed lines")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "test_prediction_curve_mean.png", dpi=180)
    plt.close(fig)
    _write_csv(output_dir / "test_predictions_mean_over_seeds.csv", rows)

    # Confusion matrices averaged over seeds, retaining raw counts.
    available = [g for g in GRAPH_ORDER if all_metrics.get(g)]
    fig, axes = plt.subplots(1, len(available), figsize=(4.2 * len(available), 4))
    if len(available) == 1:
        axes = [axes]
    for ax, graph_name in zip(axes, available):
        cms = np.asarray([
            r["external_raw_chronics_test"]["confusion_matrix_rows_true_cols_pred"]
            for r in all_metrics[graph_name]
        ], dtype=np.float64)
        cm = cms.mean(axis=0)
        im = ax.imshow(cm, interpolation="nearest")
        ax.set_title(GRAPH_LABELS[graph_name], fontsize=9)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.set_xticks([0, 1, 2], labels=["Safe", "Warning", "Emergency"])
        ax.set_yticks([0, 1, 2], labels=["Safe", "Warning", "Emergency"])
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cm[i, j]:.1f}", ha="center", va="center")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_dir / "test_confusion_matrices_mean.png", dpi=180)
    plt.close(fig)


def run_graph_comparison_v2(
    outdir: Path,
    *,
    train_dataset: Path | None = None,
    test_dataset: Path | None = None,
    metrics_path: Path | None = None,
    result_dir: Path | None = None,
    graphs: tuple[str, ...] | list[str] = GRAPH_ORDER,
    seeds: tuple[int, ...] | list[int] = (2026, 2027, 2028, 2029, 2030),
    epochs: int = 100,
    batch_size: int = 32,
    hidden_dim: int = 64,
    learning_rate: float = 1e-3,
    dropout: float = 0.15,
    patience: int = 12,
    device_name: str = "auto",
    lambda_reg: float = 1.0,
    lambda_cls: float = 1.0,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run four single-GAT graph-prior experiments using the V2 split/protocol."""
    comparison_started = time.monotonic()
    outdir = Path(outdir)
    train_dataset = Path(train_dataset) if train_dataset else outdir / "gnn_train_controlled.npz"
    test_dataset = Path(test_dataset) if test_dataset else outdir / "gnn_test_raw.npz"
    metrics_path = Path(metrics_path) if metrics_path else outdir / "gnn_v2_metrics.json"
    selected_graphs = tuple(graphs)
    selected_seeds = tuple(int(s) for s in seeds)
    if not selected_graphs or any(g not in GRAPH_ORDER for g in selected_graphs):
        raise ValueError(f"graphs must be selected from {GRAPH_ORDER}")
    if not selected_seeds or len(set(selected_seeds)) != len(selected_seeds):
        raise ValueError("seeds must be non-empty and unique")
    if epochs < 1 or batch_size < 1 or hidden_dim < 1 or patience < 1:
        raise ValueError("epochs, batch_size, hidden_dim and patience must be positive")

    train = _load_dataset(train_dataset)
    test = _load_dataset(test_dataset)
    _check_pair(train, test, train_dataset, test_dataset)
    train_idx, val_idx, train_groups, val_groups, original_split = _recover_original_split(train, metrics_path)
    if original_split.get("n_external_test") is not None and int(original_split["n_external_test"]) != len(test["X"]):
        raise ValueError(
            "External test sample count differs from gnn_v2_metrics.json: "
            f"metrics={original_split['n_external_test']}, current={len(test['X'])}. "
            "Check that the test NPZ and original V2 metrics belong to the same run."
        )
    dataset_signature = _dataset_signature(train, test, train_idx, val_idx)

    X = np.asarray(train["X"], dtype=np.float32)
    status = np.asarray(train["line_status"], dtype=np.float32)
    y_reg = np.asarray(train["y_failures"], dtype=np.float32)
    y_cls = np.asarray(train["y_class"], dtype=np.int64)
    reg_valid = np.asarray(train["y_reg_valid"], dtype=bool)
    reg_censored = np.asarray(
        train.get("y_reg_censored", np.zeros(len(y_reg), dtype=bool)), dtype=bool
    )
    if np.any(reg_valid & reg_censored):
        raise ValueError("Training data marks a row as both exact and right-censored")
    target_schema_version = int(np.asarray(train.get("target_schema_version", 1)).item())
    if target_schema_version >= 2 and not np.all(reg_valid | reg_censored):
        raise ValueError("Target schema v2 has rows without an exact or censored regression target")
    causal_index = np.asarray(train["causal_index"], dtype=np.int64)
    X_test = np.asarray(test["X"], dtype=np.float32)
    status_test = np.asarray(test["line_status"], dtype=np.float32)
    test_reg_valid = np.asarray(test["y_reg_valid"], dtype=bool)
    test_reg_censored = np.asarray(
        test.get("y_reg_censored", np.zeros(len(test["X"]), dtype=bool)), dtype=bool
    )
    if np.any(test_reg_valid & test_reg_censored):
        raise ValueError("Test data marks a row as both exact and right-censored")
    if target_schema_version >= 2 and not np.all(test_reg_valid | test_reg_censored):
        raise ValueError("Target schema v2 test data has rows without an exact or censored target")
    X7_raw = np.concatenate([X, status[..., None]], axis=-1).astype(np.float32)
    X_test7_raw = np.concatenate([X_test, status_test[..., None]], axis=-1).astype(np.float32)
    if not np.isfinite(X7_raw).all() or not np.isfinite(X_test7_raw).all():
        raise ValueError("V2 node features contain non-finite values")
    if not np.any(reg_valid):
        raise ValueError("No regression-valid controlled training rows")

    # Exactly the same feature scaling protocol as gnn_train_v2: train split only.
    feature_mean = X7_raw[train_idx].reshape(-1, X7_raw.shape[-1]).mean(axis=0)
    feature_std = X7_raw[train_idx].reshape(-1, X7_raw.shape[-1]).std(axis=0)
    feature_std[feature_std < 1e-6] = 1.0
    X7 = (X7_raw - feature_mean[None, None, :]) / feature_std[None, None, :]
    X_test7 = (X_test7_raw - feature_mean[None, None, :]) / feature_std[None, None, :]

    topk = _get_topk_from_report(train_dataset)
    graph_matrices, graph_info, causal_fault_ids = _load_graph_banks(outdir, train, test, topk)
    device = torch.device(
        "cuda" if device_name == "auto" and torch.cuda.is_available()
        else "cpu" if device_name == "auto" else device_name
    )
    if device.type == "cpu":
        torch.set_num_threads(1)

    # Normalize each causal matrix independently; use absolute degree for signed B.
    graph_tensors: dict[str, torch.Tensor] = {}
    for name, matrix in graph_matrices.items():
        signed = name.startswith("causal_")
        graph_tensors[name] = _normalise_adjacency(matrix, signed=signed, device=device)

    output_dir = Path(result_dir) if result_dir is not None else outdir / "gnn_graph_comparison_v2"
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, matrix in graph_matrices.items():
        np.savez_compressed(output_dir / f"adjacency_{name}.npz", adjacency=matrix)
    save_json(output_dir / "graph_definitions.json", {
        name: {
            **graph_info[name],
            "shape": list(graph_matrices[name].shape),
            "nonzero_entries": int(np.count_nonzero(graph_matrices[name])),
            "self_loops_added_before_GAT": True,
            "normalization": "row-normalized; absolute row degree for signed causal B",
        }
        for name in selected_graphs
    })

    external_train_ids = sorted(set(np.asarray(train.get("chronic_id", [])).astype(str).tolist()))
    external_test_ids = sorted(set(np.asarray(test.get("chronic_id", [])).astype(str).tolist()))
    manifest = {
        "protocol": "V2 controlled-Chronics train / original group-disjoint validation / untouched raw-Chronics external test",
        "metrics_source": str(metrics_path),
        "train_dataset": str(train_dataset),
        "test_dataset": str(test_dataset),
        "train_group_ids": train_groups,
        "validation_group_ids": val_groups,
        "n_train": int(len(train_idx)),
        "n_validation": int(len(val_idx)),
        "n_external_test": int(len(test["X"])),
        "train_chronics_ids": external_train_ids,
        "test_chronics_ids": external_test_ids,
        "train_test_chronics_overlap": sorted(set(external_train_ids) & set(external_test_ids)),
        "split_strategy": original_split.get("split_strategy", "recovered from gnn_v2_metrics.json"),
    }
    if manifest["train_test_chronics_overlap"]:
        raise ValueError("Train/test Chronics overlap found; refusing graph comparison")
    save_json(output_dir / "split_manifest.json", manifest)

    all_metrics: dict[str, list[dict[str, Any]]] = {g: [] for g in selected_graphs}
    all_histories: dict[str, list[list[dict[str, Any]]]] = {g: [] for g in selected_graphs}
    all_predictions: dict[str, list[dict[str, np.ndarray]]] = {g: [] for g in selected_graphs}
    total = len(selected_graphs) * len(selected_seeds)
    run_no = 0
    for graph_name in selected_graphs:
        for seed in selected_seeds:
            run_no += 1
            print(f"\n[gnn-compare-v2] run {run_no}/{total}: graph={graph_name}, seed={seed}", flush=True)
            metrics, history, predictions = _train_one(
                graph_name=graph_name,
                graph_info=graph_info[graph_name],
                adjacency_raw=graph_matrices[graph_name],
                X_train=X7,
                y_reg=y_reg,
                y_cls=y_cls,
                reg_valid=reg_valid,
                reg_censored=reg_censored,
                causal_index=causal_index,
                train_idx=train_idx,
                val_idx=val_idx,
                test=test,
                X_test=X_test7,
                causal_fault_ids=causal_fault_ids,
                target_definition=str(np.asarray(train.get("target_definition", np.asarray("unknown"))).item()),
                dataset_signature=dataset_signature,
                adjacency_t=graph_tensors[graph_name],
                feature_mean=feature_mean,
                feature_std=feature_std,
                device=device,
                output_dir=output_dir,
                seed=seed,
                epochs=epochs,
                batch_size=batch_size,
                hidden_dim=hidden_dim,
                learning_rate=learning_rate,
                dropout=dropout,
                patience=patience,
                lambda_reg=lambda_reg,
                lambda_cls=lambda_cls,
                overwrite=overwrite,
            )
            all_metrics[graph_name].append(metrics)
            all_histories[graph_name].append(history)
            all_predictions[graph_name].append(predictions)

    per_seed_rows, summary_rows = _summarize(all_metrics, output_dir)
    _plot_results(all_histories, all_predictions, all_metrics, output_dir)
    summary = {
        "version": 3,
        "target_schema_version": target_schema_version,
        "dataset_signature": dataset_signature,
        "protocol": manifest["protocol"],
        "train_dataset": str(train_dataset),
        "test_dataset": str(test_dataset),
        "metrics_source": str(metrics_path),
        "n_train_total": int(len(train["X"])),
        "n_train": int(len(train_idx)),
        "n_validation": int(len(val_idx)),
        "n_external_test": int(len(test["X"])),
        "n_external_test_regression_exact": int(test_reg_valid.sum()),
        "n_external_test_regression_censored": int(test_reg_censored.sum()),
        "n_nodes": int(X.shape[1]),
        "n_features": int(X7.shape[-1]),
        "graph_conditions": list(selected_graphs),
        "seeds": list(selected_seeds),
        "topk_per_target_line": int(topk),
        "hyperparameters": {
            "epochs": int(epochs), "batch_size": int(batch_size),
            "hidden_dim": int(hidden_dim), "learning_rate": float(learning_rate),
            "dropout": float(dropout), "patience": int(patience),
            "lambda_reg": float(lambda_reg), "lambda_cls": float(lambda_cls),
        },
        "summary_mean_std": summary_rows,
        "per_seed_metrics": per_seed_rows,
        "elapsed_seconds": round(time.monotonic() - comparison_started, 2),
        "interpretation_note": (
            "Causal graph conditions use fault-specific B matrices selected by each sample's "
            "initial_fault. mask=1.0 means no attenuation of non-physical causal coefficients; "
            "mask=0.5 halves those coefficients. Both use the same Top-K per target line. "
            "Physical graph is the V2 shared-substation line graph. Fully-connected graph links "
            "all distinct line nodes. All four use the same SingleGraphGAT architecture."
        ),
    }
    save_json(output_dir / "comparison_summary.json", summary)
    print(f"\n[gnn-compare-v2] finished. Results: {output_dir.resolve()}", flush=True)
    return summary
