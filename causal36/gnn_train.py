"""Train/evaluate the causal-guided dual-graph GNN.

The split is grouped by whole chronics IDs (or episode IDs if the collector could
not expose chronics IDs). A class-aware group search attempts to ensure that all
three risk classes occur in train/validation/test. Regression loss and metrics
exclude samples whose full forecast horizon was not observed.
"""
from __future__ import annotations

import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .common import save_json
from .gnn_model import CausalDualGNN, normalize_adjacency


CLASSES = (0, 1, 2)


def _seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _group_split(
    group_ids: np.ndarray,
    y_cls: np.ndarray,
    seed: int,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    attempts: int = 5000,
):
    """Class-aware random split with no group overlap across partitions.

    A group represents a whole chronics trajectory in datasets produced by the
    revised collector. It is never split between train, validation and test.
    """
    group_ids = np.asarray(group_ids)
    y_cls = np.asarray(y_cls, dtype=np.int64)
    groups = np.unique(group_ids)
    if len(groups) < 6:
        raise ValueError(
            f"Only {len(groups)} independent groups are available; at least 6 are required "
            "for grouped train/validation/test, and 10-20+ are recommended. "
            "Re-run gnn-data without --chronic-id and use --episodes 20 or more."
        )
    if not 0.0 < train_ratio < 1.0 or not 0.0 < val_ratio < 1.0 or train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio and val_ratio must be positive and sum to less than 1")

    # Precompute rows/classes per group with light Python loops. This also makes
    # split search fast for small datasets on CPUs with many OpenMP threads.
    group_rows = {g: [] for g in groups.tolist()}
    group_class_counts = {g: {c: 0 for c in CLASSES} for g in groups.tolist()}
    for row_idx, (g, cls) in enumerate(zip(group_ids.tolist(), y_cls.tolist())):
        group_rows[g].append(row_idx)
        if cls in CLASSES:
            group_class_counts[g][cls] += 1

    groups_per_class = {
        str(cls): sum(1 for g in groups.tolist() if group_class_counts[g][cls] > 0)
        for cls in CLASSES
    }
    insufficient = {c: n for c, n in groups_per_class.items() if n < 3}
    if insufficient:
        raise ValueError(
            "Cannot guarantee all risk classes in train/validation/test: each class must "
            f"occur in at least 3 distinct chronics groups; group support={groups_per_class}. "
            "Collect more independent chronics and/or more examples for rare classes."
        )

    rng = np.random.default_rng(seed)
    n_groups = len(groups)
    n_train = max(1, int(round(n_groups * train_ratio)))
    n_val = max(1, int(round(n_groups * val_ratio)))
    if n_train + n_val >= n_groups:
        n_train = max(1, n_groups - 2)
        n_val = 1
    n_test = n_groups - n_train - n_val
    if n_test < 1:
        raise ValueError("Not enough independent groups to form a non-empty test set")

    total_counts = {cls: sum(group_class_counts[g][cls] for g in groups.tolist()) for cls in CLASSES}
    total_n = max(sum(total_counts.values()), 1)
    global_class_dist = {cls: total_counts[cls] / total_n for cls in CLASSES}
    target_sample_ratios = [train_ratio, val_ratio, 1.0 - train_ratio - val_ratio]

    best = None
    best_score = float("inf")
    group_list = groups.tolist()
    for _ in range(attempts):
        perm = rng.permutation(group_list).tolist()
        group_sets = (
            perm[:n_train],
            perm[n_train:n_train + n_val],
            perm[n_train + n_val:],
        )
        counts_by_split = [
            {cls: sum(group_class_counts[g][cls] for g in gs) for cls in CLASSES}
            for gs in group_sets
        ]
        if any(any(counts[cls] == 0 for cls in CLASSES) for counts in counts_by_split):
            continue

        indices = [
            np.asarray([i for g in gs for i in group_rows[g]], dtype=np.int64)
            for gs in group_sets
        ]
        sample_sizes = [len(idx) for idx in indices]
        sample_total = max(sum(sample_sizes), 1)
        sample_ratios = [n / sample_total for n in sample_sizes]
        size_score = sum((sample_ratios[i] - target_sample_ratios[i]) ** 2 for i in range(3))
        class_score = 0.0
        for counts in counts_by_split:
            split_total = max(sum(counts.values()), 1)
            class_score += sum(
                ((counts[cls] / split_total) - global_class_dist[cls]) ** 2
                for cls in CLASSES
            ) / len(CLASSES)
        score = float(size_score + 2.0 * class_score)
        if score < best_score:
            best_score = score
            best = indices
            if score < 0.01:
                break

    if best is None:
        raise ValueError(
            "Could not find a grouped split with all three risk classes represented in every "
            f"partition after {attempts} attempts. Number of groups={n_groups}; "
            f"groups-per-class={groups_per_class}. Collect more independent chronics, "
            "especially groups containing warning/emergency events."
        )

    train_idx, val_idx, test_idx = best
    train_groups = set(np.unique(group_ids[train_idx]).tolist())
    val_groups = set(np.unique(group_ids[val_idx]).tolist())
    test_groups = set(np.unique(group_ids[test_idx]).tolist())
    if train_groups & val_groups or train_groups & test_groups or val_groups & test_groups:
        raise RuntimeError("Internal error: grouped split leaked groups across partitions")

    def class_counts(idx):
        return {str(c): int(np.sum(y_cls[idx] == c)) for c in CLASSES}

    return train_idx, val_idx, test_idx, {
        "n_groups": int(n_groups),
        "train_groups": int(len(train_groups)),
        "val_groups": int(len(val_groups)),
        "test_groups": int(len(test_groups)),
        "train_group_ids": sorted(int(x) for x in train_groups),
        "val_group_ids": sorted(int(x) for x in val_groups),
        "test_group_ids": sorted(int(x) for x in test_groups),
        "train_class_counts": class_counts(train_idx),
        "val_class_counts": class_counts(val_idx),
        "test_class_counts": class_counts(test_idx),
        "groups_per_class": groups_per_class,
        "split_score": float(best_score),
        "split_strategy": "class-aware grouping by whole chronics/episode group_id; no group overlap",
    }


def _metrics(
    y_true_reg: np.ndarray,
    y_pred_reg: np.ndarray,
    cls_true: np.ndarray,
    cls_pred: np.ndarray,
    reg_valid: np.ndarray | None = None,
):
    """Regression metrics on full-horizon rows; classification metrics on all rows."""
    y_true_reg = np.asarray(y_true_reg, dtype=np.float64)
    y_pred_reg = np.asarray(y_pred_reg, dtype=np.float64)
    cls_true = np.asarray(cls_true, dtype=np.int64)
    cls_pred = np.asarray(cls_pred, dtype=np.int64)
    if reg_valid is None:
        reg_valid = np.ones(len(y_true_reg), dtype=bool)
    else:
        reg_valid = np.asarray(reg_valid, dtype=bool)

    yt = y_true_reg[reg_valid]
    yp = y_pred_reg[reg_valid]
    if len(yt):
        err = yp - yt
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        denom = float(np.sum((yt - np.mean(yt)) ** 2))
        r2 = float(1.0 - np.sum(err ** 2) / denom) if denom > 1e-12 else None
    else:
        mae = rmse = r2 = None

    confusion = np.zeros((3, 3), dtype=int)
    for true, pred in zip(cls_true, cls_pred):
        if 0 <= true < 3 and 0 <= pred < 3:
            confusion[true, pred] += 1
    per_class = {}
    f1s = []
    for c in CLASSES:
        tp = int(confusion[c, c])
        fp = int(confusion[:, c].sum() - tp)
        fn = int(confusion[c, :].sum() - tp)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[str(c)] = {
            "precision": float(precision), "recall": float(recall), "f1": float(f1),
            "support": int(confusion[c, :].sum()),
        }
        f1s.append(f1)

    emergency_total = int(confusion[2, :].sum())
    warning_total = int(confusion[1, :].sum())
    return {
        "n": int(len(cls_true)),
        "n_regression_valid": int(reg_valid.sum()),
        "n_regression_excluded": int((~reg_valid).sum()),
        "MAE_failures": mae, "RMSE_failures": rmse, "R2_failures": r2,
        "classification_accuracy": float(np.mean(cls_true == cls_pred)) if len(cls_true) else None,
        "macro_F1": float(np.mean(f1s)) if f1s else None,
        "warning_recall_class1": float(confusion[1, 1] / warning_total) if warning_total else None,
        "emergency_recall_class2": float(confusion[2, 2] / emergency_total) if emergency_total else None,
        "per_class": per_class,
        "confusion_matrix_rows_true_cols_pred": confusion.tolist(),
        "class_support": {str(c): int(np.sum(cls_true == c)) for c in CLASSES},
    }


def train_gnn(
    outdir: Path, *, dataset_path: Path | None = None,
    epochs: int = 100, batch_size: int = 32, hidden_dim: int = 64,
    learning_rate: float = 1e-3, dropout: float = 0.15,
    patience: int = 12, seed: int = 2026, device: str = "auto",
    lambda_reg: float = 1.0, lambda_cls: float = 1.0,
):
    started = time.monotonic()
    dataset_path = dataset_path or (outdir / "gnn_dataset.npz")
    if not dataset_path.exists():
        raise FileNotFoundError(f"{dataset_path} not found. Run `gnn-data` first.")
    _seed_all(seed)

    with np.load(dataset_path, allow_pickle=False) as d:
        X = np.asarray(d["X"], np.float32)
        status = np.asarray(d["line_status"], np.float32)
        y_reg = np.asarray(d["y_failures"], np.float32)
        y_cls = np.asarray(d["y_class"], np.int64)
        groups = np.asarray(d["group_id"], np.int64)
        scenario_ids = np.asarray(d["scenario_id"], np.int64)
        faults = np.asarray(d["initial_fault"], np.int64)
        A_phys_raw = np.asarray(d["A_phys"], np.float32)
        A_causal_raw = np.asarray(d["A_causal"], np.float32)
        feature_names = [str(x) for x in d["feature_names"].tolist()]
        reg_valid = (
            np.asarray(d["y_reg_valid"], dtype=bool)
            if "y_reg_valid" in d.files else np.ones(len(y_reg), dtype=bool)
        )
        steps_observed = (
            np.asarray(d["steps_observed"], dtype=np.int64)
            if "steps_observed" in d.files else np.full(len(y_reg), -1, dtype=np.int64)
        )
        chronic_ids = (
            np.asarray(d["chronic_id"]).astype(str)
            if "chronic_id" in d.files else np.asarray(["unknown"] * len(y_reg))
        )
        grouping_unit = (
            str(d["grouping_unit"].item())
            if "grouping_unit" in d.files else "legacy_group_id"
        )
        chronics_ids_verified = (
            bool(d["chronics_ids_verified"].item())
            if "chronics_ids_verified" in d.files else None
        )
        # Read target metadata while the NPZ archive is open. This must not
        # depend on whether the chronics-verification fallback branch executes.
        target_definition = (
            str(d["target_definition"].item())
            if "target_definition" in d.files else "legacy target definition"
        )

    # The collector report stores this flag as `independent_chronics_verified`.
    # If an older NPZ does not include the alias, read the sibling report instead
    # of incorrectly marking verified chronics as unverified.
    if chronics_ids_verified is None:
        report_path = dataset_path.with_name("gnn_dataset_report.json")
        if report_path.exists():
            try:
                with report_path.open("r", encoding="utf-8") as report_file:
                    dataset_report = json.load(report_file)
                chronics_ids_verified = bool(
                    dataset_report.get("independent_chronics_verified", False)
                )
            except (OSError, json.JSONDecodeError):
                chronics_ids_verified = False
        else:
            chronics_ids_verified = False

    n_examples = len(X)
    if X.ndim != 3 or len(status) != n_examples or len(y_reg) != n_examples:
        raise ValueError("Dataset feature/label sample dimensions are inconsistent")
    if len(y_cls) != n_examples or len(groups) != n_examples or len(reg_valid) != n_examples:
        raise ValueError("Dataset class/group/regression-valid arrays have inconsistent lengths")
    if X.shape[1] != A_phys_raw.shape[0] or A_phys_raw.shape != A_causal_raw.shape:
        raise ValueError("Dataset feature or graph dimensions are inconsistent")
    if not np.isfinite(X).all() or not np.isfinite(A_causal_raw).all():
        raise ValueError("Dataset contains non-finite features/causal weights")
    if not np.isin(y_cls, CLASSES).all():
        raise ValueError("Risk labels must be 0, 1 or 2")
    if not np.any(reg_valid):
        raise ValueError("No full-horizon regression-valid samples exist in this dataset")

    train_idx, val_idx, test_idx, split_info = _group_split(groups, y_cls, seed)
    # Standardize with training split only.
    X6 = np.concatenate([X, status[..., None]], axis=-1).astype(np.float32)
    feature_mean = X6[train_idx].reshape(-1, X6.shape[-1]).mean(axis=0)
    feature_std = X6[train_idx].reshape(-1, X6.shape[-1]).std(axis=0)
    feature_std[feature_std < 1e-6] = 1.0
    X6 = (X6 - feature_mean[None, None, :]) / feature_std[None, None, :]

    A_phys = (A_phys_raw > 0).astype(np.float32)
    A_phys = A_phys + np.eye(A_phys.shape[0], dtype=np.float32)
    A_phys_t = normalize_adjacency(A_phys, add_self_loops=False, absolute_degree=False)
    A_causal_t = normalize_adjacency(A_causal_raw, absolute_degree=True)

    device_obj = torch.device(
        "cuda" if device == "auto" and torch.cuda.is_available()
        else "cpu" if device == "auto" else device
    )
    if device_obj.type == "cpu":
        # Small 59-node graph batches are usually faster without large OpenMP
        # thread pools, especially on workstations reporting many logical CPUs.
        torch.set_num_threads(1)
    X_t = torch.as_tensor(X6, dtype=torch.float32)
    y_reg_t = torch.as_tensor(y_reg, dtype=torch.float32)
    y_cls_t = torch.as_tensor(y_cls, dtype=torch.long)
    reg_valid_t = torch.as_tensor(reg_valid, dtype=torch.bool)
    A_phys_t = A_phys_t.to(device_obj)
    A_causal_t = A_causal_t.to(device_obj)

    def make_dataset(idx):
        return TensorDataset(X_t[idx], y_reg_t[idx], y_cls_t[idx], reg_valid_t[idx])

    train_ds, val_ds, test_ds = make_dataset(train_idx), make_dataset(val_idx), make_dataset(test_idx)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = CausalDualGNN(in_dim=X6.shape[-1], hidden_dim=hidden_dim, dropout=dropout).to(device_obj)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    reg_loss_fn = nn.SmoothL1Loss(reduction="none")
    counts = np.bincount(y_cls[train_idx], minlength=3).astype(np.float32)
    weights = len(train_idx) / (3.0 * np.maximum(counts, 1.0))
    weights = np.minimum(weights, 10.0)
    cls_loss_fn = nn.CrossEntropyLoss(
        weight=torch.as_tensor(weights, dtype=torch.float32, device=device_obj)
    )

    best_val = float("inf")
    best_epoch = 0
    wait = 0
    best_state = None
    history = []

    def run_epoch(loader, training: bool):
        model.train(training)
        total_loss = total_cls = total_n = 0.0
        total_reg_sum = total_reg_n = 0.0
        for xb, yrb, ycb, rvb in loader:
            xb = xb.to(device_obj)
            yrb = yrb.to(device_obj)
            ycb = ycb.to(device_obj)
            rvb = rvb.to(device_obj)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(training):
                pred_reg, pred_cls = model(xb, A_phys_t, A_causal_t)
                per_reg = reg_loss_fn(pred_reg, yrb)
                valid_float = rvb.to(per_reg.dtype)
                n_valid = valid_float.sum()
                loss_reg = (
                    (per_reg * valid_float).sum() / n_valid
                    if bool(n_valid.item() > 0)
                    else pred_reg.sum() * 0.0
                )
                loss_cls = cls_loss_fn(pred_cls, ycb)
                loss = lambda_reg * loss_reg + lambda_cls * loss_cls
                if training:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    optimizer.step()
            b = len(xb)
            total_loss += float(loss.detach()) * b
            total_cls += float(loss_cls.detach()) * b
            total_n += b
            n_valid_int = int(n_valid.item())
            if n_valid_int:
                total_reg_sum += float(loss_reg.detach()) * n_valid_int
                total_reg_n += n_valid_int
        return {
            "loss": total_loss / max(total_n, 1),
            "reg_loss": total_reg_sum / max(total_reg_n, 1),
            "cls_loss": total_cls / max(total_n, 1),
            "regression_valid_samples": int(total_reg_n),
        }

    for epoch in range(1, epochs + 1):
        tr = run_epoch(train_loader, True)
        va = run_epoch(val_loader, False)
        history.append({"epoch": epoch, "train": tr, "validation": va})
        print(
            f"[gnn-train] epoch {epoch:03d}/{epochs} "
            f"train={tr['loss']:.4f} (reg={tr['reg_loss']:.4f}, cls={tr['cls_loss']:.4f}) "
            f"val={va['loss']:.4f} (reg={va['reg_loss']:.4f}, cls={va['cls_loss']:.4f})",
            flush=True,
        )
        if va["loss"] < best_val - 1e-5:
            best_val = va["loss"]
            best_epoch = epoch
            wait = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                print(
                    f"[gnn-train] early stopping at epoch {epoch}; best epoch={best_epoch}",
                    flush=True,
                )
                break
    if best_state is None:
        raise RuntimeError("Training did not produce a valid model state")
    model.load_state_dict(best_state)

    def predict(loader):
        model.eval()
        reg_all, cls_all, prob_all, true_reg, true_cls, valid_all, steps_all = [], [], [], [], [], [], []
        # steps are aligned by using a small index tensor in each dataset below.
        with torch.no_grad():
            for xb, yrb, ycb, rvb in loader:
                xb = xb.to(device_obj)
                pr, pc = model(xb, A_phys_t, A_causal_t)
                probs = torch.softmax(pc, dim=-1)
                reg_all.extend(pr.cpu().numpy().tolist())
                cls_all.extend(pc.argmax(dim=-1).cpu().numpy().tolist())
                prob_all.extend(probs.cpu().numpy().tolist())
                true_reg.extend(yrb.numpy().tolist())
                true_cls.extend(ycb.numpy().tolist())
                valid_all.extend(rvb.numpy().tolist())
        return (
            np.asarray(true_reg, np.float32), np.asarray(reg_all, np.float32),
            np.asarray(true_cls, np.int64), np.asarray(cls_all, np.int64),
            np.asarray(prob_all, np.float32), np.asarray(valid_all, bool),
        )

    ytr, ptr, ctr, cptr, _, rvalid_tr = predict(DataLoader(train_ds, batch_size=batch_size))
    yv, pv, cv, cpv, _, rvalid_v = predict(val_loader)
    yt, pt, ct, cpt, probt, rvalid_t = predict(test_loader)

    # Regression targets are filtered only for metrics; classification includes every
    # observed sample, including early-terminal emergency examples.
    metrics = {
        "dataset_path": str(dataset_path),
        "n_examples": int(n_examples),
        "n_nodes": int(X.shape[1]),
        "physical_features": [name for name in feature_names if name != "initial_fault"],
        "intervention_features": [name for name in feature_names if name == "initial_fault"],
        "model_input_features": feature_names + ["line_status"],
        "target_definition": target_definition,
        "grouping_unit": grouping_unit,
        "independent_chronics_verified": bool(chronics_ids_verified),
        "split": {
            **split_info,
            "n_train": int(len(train_idx)), "n_val": int(len(val_idx)), "n_test": int(len(test_idx)),
            "train_regression_valid": int(rvalid_tr.sum()),
            "val_regression_valid": int(rvalid_v.sum()),
            "test_regression_valid": int(rvalid_t.sum()),
        },
        "best_epoch": int(best_epoch),
        "best_validation_loss": float(best_val),
        "train": _metrics(ytr, ptr, ctr, cptr, rvalid_tr),
        "validation": _metrics(yv, pv, cv, cpv, rvalid_v),
        "test": _metrics(yt, pt, ct, cpt, rvalid_t),
        "loss_weights": {"regression": float(lambda_reg), "classification": float(lambda_cls)},
        "class_weight_train": weights.tolist(),
        "training_history": history,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "caveat": (
            "Classification metrics include all retained samples. Regression metrics/loss exclude "
            "early-terminal or incomplete-horizon samples. Split is grouped by group_id and requires "
            "all three classes in every partition; independent chronics IDs should be verified in "
            f"gnn_dataset_report.json. independent_chronics_verified={chronics_ids_verified}."
        ),
    }

    outdir.mkdir(parents=True, exist_ok=True)
    model_path = outdir / "causal_dual_gnn.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "in_dim": int(X6.shape[-1]),
        "hidden_dim": int(hidden_dim),
        "dropout": float(dropout),
        "feature_mean": feature_mean.tolist(),
        "feature_std": feature_std.tolist(),
        "feature_names": feature_names + ["line_status"],
        "input_timing": "pre-initial-fault state plus one-hot initial-fault node feature",
        "A_phys_raw": A_phys_raw,
        "A_causal_raw": A_causal_raw,
        "target_definition": target_definition,
        "grouping_unit": grouping_unit,
        "independent_chronics_verified": bool(chronics_ids_verified),
    }, model_path)
    save_json(outdir / "gnn_metrics.json", metrics)
    with (outdir / "gnn_test_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "sample_index", "group_id", "chronic_id", "scenario_id", "initial_fault",
            "y_failures_true", "y_failures_pred", "regression_valid", "steps_observed",
            "risk_class_true", "risk_class_pred", "prob_safe", "prob_warning", "prob_emergency",
        ])
        for local_i, dataset_i in enumerate(test_idx):
            w.writerow([
                int(dataset_i), int(groups[dataset_i]), str(chronic_ids[dataset_i]),
                int(scenario_ids[dataset_i]), int(faults[dataset_i]),
                int(yt[local_i]), float(pt[local_i]), int(rvalid_t[local_i]),
                int(steps_observed[dataset_i]), int(ct[local_i]), int(cpt[local_i]),
                *[float(v) for v in probt[local_i]],
            ])
    print(f"[gnn-train] saved model: {model_path}", flush=True)
    print(f"[gnn-train] test metrics: {json.dumps(metrics['test'], ensure_ascii=False)}", flush=True)
    print(f"[gnn-train] report: {outdir / 'gnn_metrics.json'}", flush=True)
    return metrics
