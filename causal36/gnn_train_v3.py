"""V3 multi-task training, evaluation and plots for both 10-step horizons."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from .common import save_json
from .gnn_model import normalize_adjacency
from .gnn_model_v3 import RiskDualGNNV3, RiskSingleGATV3
from .gnn_data_v2 import _load_causal_bank


TARGET_NAMES = ("trip_count", "load_loss_fraction", "critical_loss_fraction")
INDICATOR_NAMES = ("line_trip", "total_load_loss", "critical_load_loss")
TARGET_SCALES = np.asarray([10.0, 1.0, 1.0], dtype=np.float32)
GRAPH_NAMES = (
    "causal_unmasked", "causal_mask05", "physical", "fully_connected",
    "dual", "dual_physical_control", "dual_causal_shuffled",
)
DUAL_GRAPH_NAMES = ("dual", "dual_physical_control", "dual_causal_shuffled")


def _seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load(path: Path) -> dict[str, np.ndarray]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as f:
        data = {k: np.asarray(f[k]) for k in f.files}
    required = {
        "X", "line_status", "y_targets", "y_target_valid", "y_target_censored",
        "y_risk_class", "y_class_valid", "y_indicator_classes",
        "y_indicator_class_valid", "group_id", "chronic_id",
        "initial_fault", "causal_index", "A_phys", "A_causal_bank",
        "causal_fault_ids", "dataset_mode", "task", "target_schema_version",
    }
    missing = required - set(data)
    if missing:
        raise ValueError(f"{path} missing V3 arrays: {sorted(missing)}")
    if int(data["target_schema_version"].item()) != 4:
        raise ValueError(
            f"{path} is not a V3.4 multi-indicator dataset (target_schema_version=4). "
            "Re-label the A1/A2 cascade datasets before training."
        )
    if data["y_targets"].shape != (len(data["X"]), 3):
        raise ValueError("y_targets must have shape [N,3]: trip, total loss, critical loss")
    if data["y_indicator_classes"].shape != (len(data["X"]), 3):
        raise ValueError("y_indicator_classes must have shape [N,3]")
    if data["y_indicator_class_valid"].shape != data["y_indicator_classes"].shape:
        raise ValueError("y_indicator_class_valid shape mismatch")
    if data["y_target_valid"].shape != data["y_targets"].shape:
        raise ValueError("y_target_valid shape mismatch")
    if data["y_target_censored"].shape != data["y_targets"].shape:
        raise ValueError("y_target_censored shape mismatch")
    return data


def _check_pair(train, test, train_path, test_path):
    task_train = str(train["task"].item())
    task_test = str(test["task"].item())
    if task_train != task_test:
        raise ValueError(f"Train/test tasks differ: {task_train} vs {task_test}")
    train_mode = str(train["dataset_mode"].item())
    test_mode = str(test["dataset_mode"].item())
    if test_mode != "raw":
        raise ValueError("External test dataset must use untouched raw Chronics")
    if task_train == "cascade" and train_mode != "controlled":
        raise ValueError("Cascade training must use controlled load x renewable operating conditions")
    if task_train == "chronics" and train_mode != "raw":
        raise ValueError("Chronics-horizon training must use natural raw Chronics states")
    train_ids = set(np.asarray(train["chronic_id"]).astype(str).tolist())
    test_ids = set(np.asarray(test["chronic_id"]).astype(str).tolist())
    overlap = train_ids & test_ids
    if overlap:
        raise ValueError(f"Train/test Chronics overlap: {sorted(overlap)[:10]}")
    for key in ("A_phys", "causal_fault_ids", "A_causal_bank", "feature_names"):
        if key not in train or key not in test:
            continue
        if train[key].shape != test[key].shape:
            raise ValueError(f"Train/test graph or feature metadata differs for {key}")
        if np.issubdtype(train[key].dtype, np.number) and np.issubdtype(test[key].dtype, np.number):
            same = np.allclose(train[key], test[key])
        else:
            same = np.array_equal(train[key], test[key])
        if not same:
            raise ValueError(f"Train/test graph or feature metadata differs for {key}")
    for label, data in (("train", train), ("test", test)):
        idx = np.asarray(data["causal_index"], dtype=int)
        faults = np.asarray(data["initial_fault"], dtype=int)
        ids = np.asarray(data["causal_fault_ids"], dtype=int)
        if np.any(idx < 0) or np.any(idx >= len(ids)) or not np.array_equal(ids[idx], faults):
            raise ValueError(f"{label} causal_index does not map to initial_fault")
    return task_train, sorted(train_ids), sorted(test_ids)


def _group_split(groups, y_class, class_valid, seed, val_ratio=0.2, attempts=1000):
    groups = np.asarray(groups)
    y_class = np.asarray(y_class, dtype=int)
    class_valid = np.asarray(class_valid, dtype=bool)
    unique = np.unique(groups)
    if len(unique) < 3:
        raise ValueError("Need at least three independent Chronics groups for train/validation split")
    n_val = max(1, min(len(unique) - 1, int(round(len(unique) * val_ratio))))
    rng = np.random.default_rng(seed)
    valid_classes = y_class[class_valid]
    total = np.bincount(valid_classes[valid_classes >= 0], minlength=3).astype(float)
    total_dist = total / max(total.sum(), 1.0)
    best = None
    best_score = float("inf")
    for _ in range(attempts):
        val_groups = set(rng.choice(unique, size=n_val, replace=False).tolist())
        val_mask = np.isin(groups, list(val_groups))
        tr_idx = np.flatnonzero(~val_mask)
        va_idx = np.flatnonzero(val_mask)
        tr_valid = class_valid[tr_idx] & (y_class[tr_idx] >= 0)
        va_valid = class_valid[va_idx] & (y_class[va_idx] >= 0)
        tr_counts = np.bincount(y_class[tr_idx][tr_valid], minlength=3).astype(float)
        va_counts = np.bincount(y_class[va_idx][va_valid], minlength=3).astype(float)
        tr_dist = tr_counts / max(tr_counts.sum(), 1.0)
        va_dist = va_counts / max(va_counts.sum(), 1.0)
        missing_penalty = 3.0 * (
            np.count_nonzero((total > 0) & (tr_counts == 0))
            + np.count_nonzero((total > 0) & (va_counts == 0))
        )
        size_penalty = ((len(va_idx) / len(groups)) - val_ratio) ** 2
        score = missing_penalty + np.square(tr_dist-total_dist).sum() + np.square(va_dist-total_dist).sum() + size_penalty
        if score < best_score:
            best_score = score
            best = (tr_idx, va_idx, sorted(set(groups[tr_idx].tolist())),
                    sorted(set(groups[va_idx].tolist())))
    if best is None:
        raise RuntimeError("Unable to make a group-disjoint validation split")
    tr_idx, va_idx, tr_groups, va_groups = best
    return tr_idx, va_idx, {
        "strategy": "group-disjoint whole-Chronics 80/20 split",
        "train_group_ids": [int(x) for x in tr_groups],
        "validation_group_ids": [int(x) for x in va_groups],
        "n_train_groups": len(tr_groups),
        "n_validation_groups": len(va_groups),
        "score": float(best_score),
    }


def _normalise_adj(raw, *, signed, device):
    A = torch.as_tensor(raw, dtype=torch.float32)
    eye = torch.eye(A.shape[-1], dtype=A.dtype)
    A = A.clone() + (eye if A.ndim == 2 else eye.unsqueeze(0))
    degree = A.abs().sum(dim=-1) if signed else A.sum(dim=-1)
    return (A / degree.clamp_min(1e-8).unsqueeze(-1)).to(device)


def _load_graph(graph, outdir, train):
    n = int(train["X"].shape[1])
    if graph == "causal_mask05":
        return np.asarray(train["A_causal_bank"], dtype=np.float32), True
    if graph == "physical":
        return np.asarray(train["A_phys"], dtype=np.float32), False
    if graph == "fully_connected":
        A = np.ones((n, n), dtype=np.float32)
        np.fill_diagonal(A, 0.0)
        return A, False
    if graph == "causal_unmasked":
        topk = 8
        report_candidates = [
            Path(outdir) / "gnn_train_controlled_cascade_v3_report.json",
            Path(outdir) / "gnn_train_raw_chronics_v3_report.json",
        ]
        for rp in report_candidates:
            if rp.exists():
                rep = json.loads(rp.read_text(encoding="utf-8"))
                topk = int(rep.get("causal_graph", {}).get("topk_per_target_line", topk))
                break
        ids, bank, _ = _load_causal_bank(Path(outdir), n, 1.0, topk)
        if not np.array_equal(ids, np.asarray(train["causal_fault_ids"], dtype=int)):
            raise ValueError("Unmasked causal B matrix IDs do not match V3 dataset")
        return bank.astype(np.float32), True
    raise ValueError(f"Unsupported graph={graph}")


def _load_dual_adjacencies(graph: str, train: dict[str, np.ndarray], device):
    """Build the two graph branches, including parameter-matched controls.

    dual_physical_control keeps the dual architecture and replaces the causal
    prior with the physical graph in branch two. dual_causal_shuffled keeps the
    same causal graph bank but cyclically mismatches each fault with another
    fault's matrix, testing whether correct fault-to-graph routing matters.
    """
    if graph not in DUAL_GRAPH_NAMES:
        raise ValueError(f"Unsupported dual graph mode: {graph}")
    A_phys_raw = np.asarray(train["A_phys"], dtype=np.float32)
    causal_bank = np.asarray(train["A_causal_bank"], dtype=np.float32)
    A_phys = _normalise_adj(A_phys_raw, signed=False, device=device)

    if graph == "dual_physical_control":
        causal_input = np.repeat(A_phys_raw[None, :, :], len(causal_bank), axis=0)
        causal_signed = False
    elif graph == "dual_causal_shuffled":
        if len(causal_bank) < 2:
            raise ValueError("dual_causal_shuffled requires at least two fault-specific causal matrices")
        causal_input = np.roll(causal_bank, shift=1, axis=0)
        causal_signed = True
    else:
        causal_input = causal_bank
        causal_signed = True

    A_causal = _normalise_adj(causal_input, signed=causal_signed, device=device)
    return A_phys, A_causal


def _masked_regression_loss(pred, target, valid, censored):
    valid = valid.bool() & torch.isfinite(target)
    censored = censored.bool() & valid
    exact = valid & ~censored
    n_exact = int(exact.sum().item())
    n_censored = int(censored.sum().item())
    zero = pred.sum() * 0.0
    loss = zero
    if n_exact:
        loss = loss + F.smooth_l1_loss(pred[exact], target[exact], reduction="sum")
    if n_censored:
        shortfall = torch.relu(target[censored] - pred[censored])
        loss = loss + F.smooth_l1_loss(shortfall, torch.zeros_like(shortfall), reduction="sum")
    return loss / max(n_exact + n_censored, 1), n_exact, n_censored


def _reg_metrics(y, p, exact_mask):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    mask = np.asarray(exact_mask, bool) & np.isfinite(y) & np.isfinite(p)
    if not np.any(mask):
        return {"n": 0, "mae": None, "rmse": None, "r2": None}
    err = p[mask] - y[mask]
    ss_res = float(np.square(err).sum())
    ss_tot = float(np.square(y[mask] - y[mask].mean()).sum())
    return {
        "n": int(mask.sum()),
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt(np.square(err).mean())),
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else None,
    }


def _class_metrics(y, p, valid):
    y = np.asarray(y, int)
    p = np.asarray(p, int)
    mask = np.asarray(valid, bool) & (y >= 0)
    if not np.any(mask):
        return {"n": 0, "accuracy": None, "macro_f1": None, "confusion_matrix": None}
    yt, yp = y[mask], p[mask]
    cm = np.zeros((3, 3), dtype=int)
    for a, b in zip(yt, yp):
        cm[int(a), int(b)] += 1
    f1 = []
    for c in range(3):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        f1.append(2 * tp / max(2 * tp + fp + fn, 1))
    return {
        "n": int(mask.sum()),
        "accuracy": float(np.mean(yt == yp)),
        "macro_f1": float(np.mean(f1)),
        "confusion_matrix": cm.tolist(),
        "class_recall": {
            str(c): float(cm[c, c] / max(cm[c, :].sum(), 1)) for c in range(3)
        },
    }


def _plot_training(history, predictions, outdir: Path, task: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir.mkdir(parents=True, exist_ok=True)
    epochs = np.arange(1, len(history) + 1)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epochs, [h["train"]["total_loss"] for h in history], label="Train")
    ax.plot(epochs, [h["validation"]["total_loss"] for h in history], label="Validation")
    ax.set_title(f"V3.4 {task}: training / validation loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "training_loss_curve.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for j, ax in enumerate(axes.flat):
        ax.plot(epochs, [h["train"]["target_losses"][TARGET_NAMES[j]] for h in history], label="Train")
        ax.plot(epochs, [h["validation"]["target_losses"][TARGET_NAMES[j]] for h in history], label="Validation")
        ax.set_title(TARGET_NAMES[j])
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Smooth-L1 loss")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle(f"V3.4 {task}: independent indicator regression curves")
    fig.tight_layout()
    fig.savefig(outdir / "target_loss_curves.png", dpi=180)
    plt.close(fig)

    y_true = predictions["y_true"]
    y_pred = predictions["y_pred"]
    valid = predictions["valid"]
    censored = predictions["censored"]
    for j, name in enumerate(TARGET_NAMES):
        mask = valid[:, j].astype(bool) & ~censored[:, j].astype(bool) & np.isfinite(y_true[:, j])
        if not np.any(mask):
            continue
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(y_true[mask, j], y_pred[mask, j], s=16, alpha=0.55)
        lo = min(float(y_true[mask, j].min()), float(y_pred[mask, j].min()))
        hi = max(float(y_true[mask, j].max()), float(y_pred[mask, j].max()))
        ax.plot([lo, hi], [lo, hi], linestyle="--")
        ax.set_title(f"External test: {name}")
        ax.set_xlabel("True")
        ax.set_ylabel("Predicted")
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(outdir / f"test_scatter_{name}.png", dpi=180)
        plt.close(fig)

        errors = y_pred[mask, j] - y_true[mask, j]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(errors, bins=30)
        ax.set_title(f"External test error: {name}")
        ax.set_xlabel("Prediction error")
        ax.set_ylabel("Count")
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(outdir / f"test_error_distribution_{name}.png", dpi=180)
        plt.close(fig)

    def save_cm(y, p, valid_mask, title, filename):
        mask = np.asarray(valid_mask, bool) & (np.asarray(y, int) >= 0)
        if not np.any(mask):
            return
        cm = np.zeros((3, 3), dtype=int)
        for a, b in zip(np.asarray(y, int)[mask], np.asarray(p, int)[mask]):
            if 0 <= int(a) < 3 and 0 <= int(b) < 3:
                cm[int(a), int(b)] += 1
        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(cm, interpolation="nearest")
        ax.set_title(title)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_xticks([0, 1, 2], ["Safe", "Warning", "Emergency"])
        ax.set_yticks([0, 1, 2], ["Safe", "Warning", "Emergency"])
        for i in range(3):
            for j in range(3):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(outdir / filename, dpi=180)
        plt.close(fig)

    save_cm(
        predictions["class_true"], predictions["class_pred"], predictions["class_valid"],
        f"V3.4 {task}: final OR risk classes", "test_risk_confusion_matrix.png",
    )
    for j, name in enumerate(INDICATOR_NAMES):
        save_cm(
            predictions["indicator_true"][:, j], predictions["indicator_pred"][:, j],
            predictions["indicator_valid"][:, j],
            f"V3.4 {task}: {name}", f"test_confusion_{name}.png",
        )

def train_gnn_v3(
    outdir: Path,
    *,
    train_dataset: Path,
    test_dataset: Path,
    task: str,
    graph: str = "dual",
    epochs: int = 100,
    batch_size: int = 32,
    hidden_dim: int = 64,
    learning_rate: float = 1e-3,
    dropout: float = 0.15,
    patience: int = 12,
    seed: int = 2027,
    device: str = "auto",
    lambda_reg: float = 1.0,
    lambda_cls: float = 1.0,
    result_dir: Path | None = None,
):
    started = time.monotonic()
    outdir = Path(outdir)
    train_dataset, test_dataset = Path(train_dataset), Path(test_dataset)
    train = _load(train_dataset)
    test = _load(test_dataset)
    task_actual, train_ids, test_ids = _check_pair(train, test, train_dataset, test_dataset)
    if task_actual != task:
        raise ValueError(f"Requested task={task}, datasets contain task={task_actual}")
    if graph not in GRAPH_NAMES:
        raise ValueError(f"graph must be one of {GRAPH_NAMES}")
    _seed(seed)

    X = np.asarray(train["X"], dtype=np.float32)
    status = np.asarray(train["line_status"], dtype=np.float32)
    X7 = np.concatenate([X, status[..., None]], axis=-1)
    y_raw = np.asarray(train["y_targets"], dtype=np.float32)
    y_valid = np.asarray(train["y_target_valid"], dtype=bool)
    y_censored = np.asarray(train["y_target_censored"], dtype=bool)
    y_class = np.asarray(train["y_risk_class"], dtype=np.int64)
    class_valid = np.asarray(train["y_class_valid"], dtype=bool)
    y_indicator = np.asarray(train["y_indicator_classes"], dtype=np.int64)
    indicator_valid = np.asarray(train["y_indicator_class_valid"], dtype=bool)
    groups = np.asarray(train["group_id"], dtype=np.int64)

    train_idx, val_idx, split_info = _group_split(groups, y_class, class_valid, seed)
    mean = X7[train_idx].reshape(-1, X7.shape[-1]).mean(axis=0)
    std = X7[train_idx].reshape(-1, X7.shape[-1]).std(axis=0)
    std[std < 1e-6] = 1.0
    X7 = (X7 - mean[None, None, :]) / std[None, None, :]
    X_test = np.concatenate([
        np.asarray(test["X"], dtype=np.float32),
        np.asarray(test["line_status"], dtype=np.float32)[..., None],
    ], axis=-1)
    X_test = (X_test - mean[None, None, :]) / std[None, None, :]

    scales = TARGET_SCALES.copy()
    y_norm = y_raw / scales[None, :]
    y_test_raw = np.asarray(test["y_targets"], dtype=np.float32)
    y_test_norm = y_test_raw / scales[None, :]
    y_test_valid = np.asarray(test["y_target_valid"], dtype=bool)
    y_test_censored = np.asarray(test["y_target_censored"], dtype=bool)
    y_test_class = np.asarray(test["y_risk_class"], dtype=np.int64)
    y_test_class_valid = np.asarray(test["y_class_valid"], dtype=bool)
    y_test_indicator = np.asarray(test["y_indicator_classes"], dtype=np.int64)
    y_test_indicator_valid = np.asarray(test["y_indicator_class_valid"], dtype=bool)
    causal_idx = np.asarray(train["causal_index"], dtype=np.int64)
    test_causal_idx = np.asarray(test["causal_index"], dtype=np.int64)

    device_obj = torch.device(
        "cuda" if device == "auto" and torch.cuda.is_available()
        else "cpu" if device == "auto" else device
    )
    if device_obj.type == "cpu":
        torch.set_num_threads(1)

    if graph in DUAL_GRAPH_NAMES:
        A_phys, A_causal = _load_dual_adjacencies(graph, train, device_obj)
        model = RiskDualGNNV3(X7.shape[-1], hidden_dim, dropout).to(device_obj)
        graph_raw = None
    else:
        graph_raw, signed = _load_graph(graph, outdir, train)
        A_graph = _normalise_adj(graph_raw, signed=signed, device=device_obj)
        model = RiskSingleGATV3(X7.shape[-1], hidden_dim, dropout).to(device_obj)

    X_t = torch.as_tensor(X7, dtype=torch.float32)
    y_t = torch.as_tensor(y_norm, dtype=torch.float32)
    valid_t = torch.as_tensor(y_valid, dtype=torch.bool)
    censored_t = torch.as_tensor(y_censored, dtype=torch.bool)
    indicator_t = torch.as_tensor(y_indicator, dtype=torch.long)
    indicator_valid_t = torch.as_tensor(indicator_valid, dtype=torch.bool)
    ci_t = torch.as_tensor(causal_idx, dtype=torch.long)

    def make_loader(indices, shuffle=False):
        ds = TensorDataset(
            X_t[indices], y_t[indices], valid_t[indices], censored_t[indices],
            indicator_t[indices], indicator_valid_t[indices], ci_t[indices],
        )
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    train_loader = make_loader(train_idx, True)
    val_loader = make_loader(val_idx, False)

    # Independent class weights for each indicator; labels absent from a given
    # indicator are masked rather than fabricated or rebalanced by duplication.
    class_weights_by_indicator = []
    enabled_indicators = []
    for j in range(3):
        mask_j = indicator_valid[train_idx, j] & (y_indicator[train_idx, j] >= 0)
        counts = np.bincount(y_indicator[train_idx, j][mask_j], minlength=3).astype(float)
        enabled = bool(mask_j.any())
        enabled_indicators.append(enabled)
        if enabled:
            weights = int(mask_j.sum()) / (3.0 * np.maximum(counts, 1.0))
            weights = np.minimum(weights, 10.0)
            class_weights_by_indicator.append(
                torch.as_tensor(weights, dtype=torch.float32, device=device_obj)
            )
        else:
            class_weights_by_indicator.append(None)
    if not any(enabled_indicators):
        raise ValueError("No valid per-indicator classification labels in the training split")

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)

    def forward(xb, cib):
        if graph in DUAL_GRAPH_NAMES:
            return model(xb, A_phys, A_causal[cib])
        adj = A_graph[cib] if graph_raw.ndim == 3 else A_graph
        return model(xb, adj)

    def run_epoch(loader, training):
        model.train(training)
        total_sum = 0.0
        count = 0
        reg_sum = np.zeros(3, dtype=float)
        reg_count = np.zeros(3, dtype=int)
        cls_sum = np.zeros(3, dtype=float)
        cls_count = np.zeros(3, dtype=int)
        for xb, yb, vb, cb, yclb, clvb, cib in loader:
            xb = xb.to(device_obj)
            yb = yb.to(device_obj)
            vb = vb.to(device_obj)
            cb = cb.to(device_obj)
            yclb = yclb.to(device_obj)
            clvb = clvb.to(device_obj)
            cib = cib.to(device_obj)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(training):
                pred, logits = forward(xb, cib)
                target_losses = []
                for j in range(3):
                    loss_j, ne, nc = _masked_regression_loss(
                        pred[:, j], yb[:, j], vb[:, j], cb[:, j]
                    )
                    target_losses.append(loss_j)
                    reg_sum[j] += float(loss_j.detach()) * (ne + nc)
                    reg_count[j] += ne + nc
                active_reg = [j for j in range(3) if bool(vb[:, j].any())]
                loss_reg = (
                    torch.stack([target_losses[j] for j in active_reg]).mean()
                    if active_reg else pred.sum() * 0.0
                )

                indicator_losses = []
                for j in range(3):
                    mask_j = clvb[:, j] & (yclb[:, j] >= 0)
                    if class_weights_by_indicator[j] is None or not bool(mask_j.any()):
                        continue
                    loss_j = F.cross_entropy(
                        logits[mask_j, j, :], yclb[mask_j, j],
                        weight=class_weights_by_indicator[j],
                    )
                    indicator_losses.append(loss_j)
                    cls_sum[j] += float(loss_j.detach()) * int(mask_j.sum())
                    cls_count[j] += int(mask_j.sum())
                loss_cls = (
                    torch.stack(indicator_losses).mean()
                    if indicator_losses else logits.sum() * 0.0
                )
                loss = lambda_reg * loss_reg + lambda_cls * loss_cls
                if training:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    optimizer.step()
            b = len(xb)
            total_sum += float(loss.detach()) * b
            count += b

        target_loss_means = {
            TARGET_NAMES[j]: float(reg_sum[j] / max(reg_count[j], 1))
            for j in range(3)
        }
        indicator_loss_means = {
            INDICATOR_NAMES[j]: float(cls_sum[j] / max(cls_count[j], 1))
            for j in range(3)
        }
        return {
            "total_loss": float(total_sum / max(count, 1)),
            "regression_loss": float(np.mean([
                reg_sum[j] / max(reg_count[j], 1) for j in range(3) if reg_count[j] > 0
            ])) if np.any(reg_count) else 0.0,
            "classification_loss": float(np.mean([
                cls_sum[j] / max(cls_count[j], 1) for j in range(3) if cls_count[j] > 0
            ])) if np.any(cls_count) else 0.0,
            "target_losses": target_loss_means,
            "target_supervised_counts": {TARGET_NAMES[j]: int(reg_count[j]) for j in range(3)},
            "indicator_classification_losses": indicator_loss_means,
            "indicator_classification_counts": {INDICATOR_NAMES[j]: int(cls_count[j]) for j in range(3)},
        }

    best_val = float("inf")
    best_epoch = 0
    wait = 0
    best_state = None
    history = []
    for epoch in range(1, epochs + 1):
        tr = run_epoch(train_loader, True)
        va = run_epoch(val_loader, False)
        history.append({"epoch": epoch, "train": tr, "validation": va})
        print(
            f"[gnn-train-v3.4] task={task} graph={graph} epoch={epoch:03d}/{epochs} "
            f"train={tr['total_loss']:.4f} val={va['total_loss']:.4f} "
            f"targets={tr['target_supervised_counts']}",
            flush=True,
        )
        if va["total_loss"] < best_val - 1e-5:
            best_val = va["total_loss"]
            best_epoch = epoch
            wait = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                print(f"[gnn-train-v3.4] early stopping at epoch {epoch}; best={best_epoch}", flush=True)
                break
    if best_state is None:
        raise RuntimeError("V3.4 training did not produce a model state")
    model.load_state_dict(best_state)

    test_x_t = torch.as_tensor(X_test, dtype=torch.float32)
    test_ds = TensorDataset(
        test_x_t,
        torch.as_tensor(y_test_norm, dtype=torch.float32),
        torch.as_tensor(y_test_valid, dtype=torch.bool),
        torch.as_tensor(y_test_censored, dtype=torch.bool),
        torch.as_tensor(y_test_indicator, dtype=torch.long),
        torch.as_tensor(y_test_indicator_valid, dtype=torch.bool),
        torch.as_tensor(test_causal_idx, dtype=torch.long),
    )
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    pred_norm, pred_indicator = [], []
    model.eval()
    if device_obj.type == "cuda":
        torch.cuda.synchronize(device_obj)
    inference_started = time.perf_counter()
    with torch.no_grad():
        for xb, yb, vb, cb, yclb, clvb, cib in test_loader:
            xb = xb.to(device_obj)
            cib = cib.to(device_obj)
            pred, logits = forward(xb, cib)
            pred_norm.append(pred.cpu().numpy())
            pred_indicator.append(logits.argmax(dim=-1).cpu().numpy())
    if device_obj.type == "cuda":
        torch.cuda.synchronize(device_obj)
    inference_seconds = max(0.0, time.perf_counter() - inference_started)
    inference_ms_per_sample = inference_seconds * 1000.0 / max(len(X_test), 1)
    inference_samples_per_second = len(X_test) / max(inference_seconds, 1e-9)
    n_parameters = int(sum(parameter.numel() for parameter in model.parameters()))
    trainable_parameters = int(sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    ))
    pred_raw = np.concatenate(pred_norm, axis=0) * scales[None, :]
    indicator_pred = np.concatenate(pred_indicator, axis=0)
    enabled = np.asarray(enabled_indicators, dtype=bool)
    class_pred = indicator_pred[:, enabled].max(axis=1)
    exact_mask = y_test_valid & ~y_test_censored
    target_metrics = {}
    for j, name in enumerate(TARGET_NAMES):
        target_metrics[name] = _reg_metrics(y_test_raw[:, j], pred_raw[:, j], exact_mask[:, j])
        cmask = y_test_valid[:, j] & y_test_censored[:, j]
        if np.any(cmask):
            target_metrics[name]["censored_n"] = int(cmask.sum())
            target_metrics[name]["lower_bound_satisfaction_rate"] = float(
                np.mean(pred_raw[cmask, j] >= y_test_raw[cmask, j])
            )
            target_metrics[name]["mean_lower_bound_shortfall"] = float(
                np.maximum(y_test_raw[cmask, j] - pred_raw[cmask, j], 0.0).mean()
            )
        else:
            target_metrics[name]["censored_n"] = 0
            target_metrics[name]["lower_bound_satisfaction_rate"] = None
            target_metrics[name]["mean_lower_bound_shortfall"] = None
    indicator_metrics = {
        INDICATOR_NAMES[j]: _class_metrics(
            y_test_indicator[:, j], indicator_pred[:, j], y_test_indicator_valid[:, j]
        ) for j in range(3)
    }
    cls_metrics = _class_metrics(y_test_class, class_pred, y_test_class_valid)

    result_dir = Path(result_dir) if result_dir else (
        outdir / "gnn_v3_results" / task / graph / f"seed_{seed}"
    )
    result_dir.mkdir(parents=True, exist_ok=True)
    model_path = result_dir / "risk_gnn_v3.pt"
    torch.save({
        "state_dict": model.state_dict(),
        "graph": graph,
        "task": task,
        "in_dim": int(X7.shape[-1]),
        "hidden_dim": int(hidden_dim),
        "dropout": float(dropout),
        "feature_mean": mean.tolist(),
        "feature_std": std.tolist(),
        "target_scales": scales.tolist(),
        "critical_loads_configured": bool(np.asarray(train.get("critical_loads_configured", 0)).item()),
        "enabled_indicators": enabled.tolist(),
        "risk_definition": {
            "aggregation": "max/OR across three indicator classes",
            "line_trip": "0 safe; 1 warning; >=2 or V2 islanding/AC-nonconvergence emergency",
            "total_load_loss": "0 safe; >0 and <5% warning; >=5% emergency",
            "critical_load_loss": "any partial loss warning; any one disconnected or >=95% unserved critical load emergency",
        },
    }, model_path)

    pred_csv = result_dir / "external_test_predictions.csv"
    with pred_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "sample_index", "chronic_id", "timestamp_step", "initial_fault",
            "true_trip_count", "pred_trip_count", "true_load_loss_fraction",
            "pred_load_loss_fraction", "true_critical_loss_fraction",
            "pred_critical_loss_fraction",
            "true_line_trip_class", "pred_line_trip_class",
            "true_total_load_loss_class", "pred_total_load_loss_class",
            "true_critical_load_loss_class", "pred_critical_load_loss_class",
            "true_risk_class", "pred_risk_class", "class_valid",
        ])
        chronic = np.asarray(test["chronic_id"]).astype(str)
        steps = np.asarray(test.get("timestamp_step", np.zeros(len(X_test))), dtype=int)
        faults = np.asarray(test["initial_fault"], dtype=int)
        for i in range(len(X_test)):
            writer.writerow([
                i, chronic[i], int(steps[i]), int(faults[i]),
                *[float(x) if np.isfinite(x) else "" for x in y_test_raw[i]],
                *[float(x) for x in pred_raw[i]],
                *[int(x) for x in y_test_indicator[i]],
                *[int(x) for x in indicator_pred[i]],
                int(y_test_class[i]), int(class_pred[i]), int(y_test_class_valid[i]),
            ])

    predictions = {
        "y_true": y_test_raw,
        "y_pred": pred_raw,
        "valid": y_test_valid,
        "censored": y_test_censored,
        "class_true": y_test_class,
        "class_pred": class_pred,
        "class_valid": y_test_class_valid,
        "indicator_true": y_test_indicator,
        "indicator_pred": indicator_pred,
        "indicator_valid": y_test_indicator_valid,
    }
    _plot_training(history, predictions, result_dir, task)
    metrics = {
        "schema_version": 4,
        "risk_schema": "three_indicator_non_compensatory_v1",
        "task": task,
        "graph": graph,
        "seed": int(seed),
        "train_dataset": str(train_dataset),
        "test_dataset": str(test_dataset),
        "n_train_total": int(len(X)),
        "n_train": int(len(train_idx)),
        "n_validation": int(len(val_idx)),
        "n_external_test": int(len(X_test)),
        "train_chronics_ids": train_ids,
        "test_chronics_ids": test_ids,
        "train_test_chronics_overlap": [],
        "split": split_info,
        "best_epoch": int(best_epoch),
        "best_validation_loss": float(best_val),
        "target_metrics": target_metrics,
        "indicator_classification": indicator_metrics,
        "risk_classification": cls_metrics,
        "enabled_indicators": {
            INDICATOR_NAMES[j]: bool(enabled[j]) for j in range(3)
        },
        "critical_loads_configured": bool(np.asarray(train.get("critical_loads_configured", 0)).item()),
        "training_history": history,
        "artifacts": {
            "model": str(model_path),
            "predictions": str(pred_csv),
            "training_loss_curve": str(result_dir / "training_loss_curve.png"),
            "target_loss_curves": str(result_dir / "target_loss_curves.png"),
            "final_risk_confusion_matrix": str(result_dir / "test_risk_confusion_matrix.png"),
        },
        "n_parameters": n_parameters,
        "trainable_parameters": trainable_parameters,
        "inference_seconds": round(inference_seconds, 6),
        "inference_ms_per_sample": round(inference_ms_per_sample, 6),
        "inference_samples_per_second": round(inference_samples_per_second, 3),
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    save_json(result_dir / "metrics_v3.json", metrics)
    save_json(result_dir / "training_history_v3.json", history)
    print(
        f"[gnn-train-v3.4] finished task={task} graph={graph}; "
        f"final_class={json.dumps(cls_metrics, ensure_ascii=False)}",
        flush=True,
    )
    print(f"[gnn-train-v3.4] plots and metrics -> {result_dir.resolve()}", flush=True)
    return metrics

def run_gnn_comparison_v3(
    outdir: Path,
    *,
    task: str,
    train_dataset: Path,
    test_dataset: Path,
    graphs=("causal_unmasked", "causal_mask05", "physical", "fully_connected"),
    seeds=(2026, 2027, 2028, 2029, 2030),
    epochs=100,
    batch_size=32,
    hidden_dim=64,
    learning_rate=1e-3,
    dropout=0.15,
    patience=12,
    device="auto",
):
    outdir = Path(outdir)
    rows = []
    for graph in graphs:
        if graph not in GRAPH_NAMES:
            raise ValueError(f"Unsupported comparison graph={graph}; choose from {GRAPH_NAMES}")
        for seed in seeds:
            metrics = train_gnn_v3(
                outdir, train_dataset=train_dataset, test_dataset=test_dataset,
                task=task, graph=graph, epochs=epochs, batch_size=batch_size,
                hidden_dim=hidden_dim, learning_rate=learning_rate,
                dropout=dropout, patience=patience, seed=seed, device=device,
            )
            row = {
                "task": task, "graph": graph, "seed": int(seed),
                "best_epoch": metrics["best_epoch"],
                "accuracy": metrics["risk_classification"]["accuracy"],
                "macro_f1": metrics["risk_classification"]["macro_f1"],
                "n_parameters": metrics["n_parameters"],
                "inference_ms_per_sample": metrics["inference_ms_per_sample"],
                "inference_samples_per_second": metrics["inference_samples_per_second"],
                "elapsed_seconds": metrics["elapsed_seconds"],
            }
            for target, values in metrics["target_metrics"].items():
                for key in ("mae", "rmse", "r2", "n"):
                    row[f"{target}_{key}"] = values.get(key)
            for indicator, values in metrics["indicator_classification"].items():
                row[f"{indicator}_accuracy"] = values.get("accuracy")
                row[f"{indicator}_macro_f1"] = values.get("macro_f1")
            rows.append(row)
    result_dir = outdir / "gnn_v3_results" / task / "graph_comparison"
    result_dir.mkdir(parents=True, exist_ok=True)
    csv_path = result_dir / "comparison_per_seed.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    numeric_keys = [k for k in rows[0] if k not in {"task", "graph", "seed"}]
    summary = []
    for graph in graphs:
        subset = [r for r in rows if r["graph"] == graph]
        item = {"task": task, "graph": graph, "n_seeds": len(subset)}
        for key in numeric_keys:
            vals = np.asarray([r[key] for r in subset if r[key] is not None], dtype=float)
            item[f"{key}_mean"] = float(vals.mean()) if len(vals) else None
            item[f"{key}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else (0.0 if len(vals) == 1 else None)
        summary.append(item)
    save_json(result_dir / "comparison_mean_std.json", summary)
    with (result_dir / "comparison_mean_std.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plot_metrics = [
            ("trip_count_mae", "Trip-count MAE"),
            ("load_loss_fraction_mae", "Load-loss fraction MAE"),
            ("critical_loss_fraction_mae", "Critical-load loss MAE"),
            ("line_trip_macro_f1", "Line-trip Macro-F1"),
            ("total_load_loss_macro_f1", "Total-loss Macro-F1"),
            ("critical_load_loss_macro_f1", "Critical-loss Macro-F1"),
            ("macro_f1", "Final OR-risk Macro-F1"),
        ]
        fig, axes = plt.subplots(1, len(plot_metrics), figsize=(4.0 * len(plot_metrics), 4.5))
        for ax, (key, title) in zip(axes, plot_metrics):
            means = [item.get(f"{key}_mean") for item in summary]
            stds = [item.get(f"{key}_std") for item in summary]
            xs = np.arange(len(graphs))
            keep = [i for i, v in enumerate(means) if v is not None]
            if keep:
                ax.bar(
                    [xs[i] for i in keep], [means[i] for i in keep],
                    yerr=[stds[i] or 0.0 for i in keep], capsize=3,
                )
            ax.set_xticks(xs, [g.replace("causal_", "") for g in graphs], rotation=35, ha="right")
            ax.set_title(title, fontsize=9)
            ax.grid(True, axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(result_dir / "comparison_metric_summary.png", dpi=180)
        plt.close(fig)
    except ImportError:
        pass
    return {"per_seed": rows, "summary": summary, "result_dir": str(result_dir)}
