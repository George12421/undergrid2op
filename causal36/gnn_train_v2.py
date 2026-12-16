"""Train on controlled operating points and evaluate on untouched raw Chronics."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .common import save_json
from .gnn_model import CausalDualGNN, normalize_adjacency
from .gnn_train import _seed_all, _group_split, _metrics


def _censored_regression_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    exact_mask: torch.Tensor,
    censored_mask: torch.Tensor,
) -> tuple[torch.Tensor, int, int]:
    """Smooth-L1 for exact labels plus one-sided loss for lower-bound labels."""
    exact_mask = exact_mask.bool()
    censored_mask = censored_mask.bool()
    if torch.any(exact_mask & censored_mask):
        raise ValueError("A regression row cannot be both exact and right-censored")
    exact_n = int(exact_mask.sum().item())
    censored_n = int(censored_mask.sum().item())
    losses = prediction.sum() * 0.0
    if exact_n:
        losses = losses + F.smooth_l1_loss(
            prediction[exact_mask], target[exact_mask], reduction="sum"
        )
    if censored_n:
        # For a right-censored lower bound L, predictions >= L are compatible;
        # only predictions below L receive a penalty.
        shortfall = torch.relu(target[censored_mask] - prediction[censored_mask])
        losses = losses + F.smooth_l1_loss(
            shortfall, torch.zeros_like(shortfall), reduction="sum"
        )
    supervised_n = exact_n + censored_n
    return losses / max(supervised_n, 1), exact_n, censored_n


def _censored_regression_metrics(y_lower, y_pred, censored_mask):
    y_lower = np.asarray(y_lower, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    mask = np.asarray(censored_mask, dtype=bool)
    if not np.any(mask):
        return {
            "n": 0,
            "lower_bound_satisfaction_rate": None,
            "mean_lower_bound_shortfall": None,
        }
    shortfall = np.maximum(y_lower[mask] - y_pred[mask], 0.0)
    return {
        "n": int(mask.sum()),
        "lower_bound_satisfaction_rate": float(np.mean(shortfall <= 1e-8)),
        "mean_lower_bound_shortfall": float(np.mean(shortfall)),
    }


def _load_dataset(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as d:
        data = {key: np.asarray(d[key]) for key in d.files}
    required = {
        "X", "line_status", "y_failures", "y_class", "y_reg_valid",
        "group_id", "initial_fault", "causal_index", "A_phys",
        "A_causal_bank", "causal_fault_ids", "feature_names", "dataset_mode",
    }
    missing = required - set(data)
    if missing:
        raise ValueError(f"{path} missing required arrays: {sorted(missing)}")
    return data


def _check_pair(train: dict, test: dict, train_path: Path, test_path: Path):
    train_mode = str(train["dataset_mode"].item())
    test_mode = str(test["dataset_mode"].item())
    if train_mode != "controlled" or test_mode != "raw":
        raise ValueError(
            f"Expected controlled training and raw Chronics test datasets; got {train_mode!r} and {test_mode!r}."
        )
    for key in ("A_phys", "causal_fault_ids", "A_causal_bank", "feature_names"):
        same_shape = train[key].shape == test[key].shape
        if same_shape:
            if np.issubdtype(train[key].dtype, np.number) and np.issubdtype(test[key].dtype, np.number):
                same_values = np.allclose(train[key], test[key])
            else:
                same_values = np.array_equal(train[key], test[key])
        else:
            same_values = False
        if not same_values:
            raise ValueError(
                f"Train/test {key} differ. Both datasets must use the same physical graph, "
                "line order and fault-specific B-matrix bank."
            )
    train_chronics = set(np.asarray(train.get("chronic_id", [])).astype(str).tolist())
    test_chronics = set(np.asarray(test.get("chronic_id", [])).astype(str).tolist())
    overlap = train_chronics.intersection(test_chronics)
    if overlap:
        example = sorted(overlap)[:8]
        raise ValueError(
            "Train/test Chronics overlap detected; use disjoint --chronics-pattern filters. "
            f"Examples: {example}"
        )
    if len(train["X"]) == 0 or len(test["X"]) == 0:
        raise ValueError("Train or test dataset is empty")
    if train["X"].shape[1:] != test["X"].shape[1:]:
        raise ValueError("Train/test node feature shapes differ")
    train_target = str(np.asarray(train.get("target_definition", "")).item())
    test_target = str(np.asarray(test.get("target_definition", "")).item())
    if train_target != test_target:
        raise ValueError("Train/test target definitions differ; use the same cascade label protocol")
    train_schema = int(np.asarray(train.get("target_schema_version", 1)).item())
    test_schema = int(np.asarray(test.get("target_schema_version", 1)).item())
    if train_schema != test_schema:
        raise ValueError(
            f"Train/test target schema versions differ: {train_schema} vs {test_schema}"
        )
    for label, data in (("train", train), ("test", test)):
        idx = np.asarray(data["causal_index"], dtype=np.int64)
        faults = np.asarray(data["initial_fault"], dtype=np.int64)
        bank_ids = np.asarray(data["causal_fault_ids"], dtype=np.int64)
        if np.any(idx < 0) or np.any(idx >= len(bank_ids)):
            raise ValueError(f"{label} dataset contains out-of-range causal_index")
        if not np.array_equal(bank_ids[idx], faults):
            raise ValueError(
                f"{label} dataset causal_index does not map to its initial_fault IDs; "
                "refusing to train with a mismatched causal matrix."
            )


def _make_train_val_split(groups: np.ndarray, y_cls: np.ndarray, seed: int,
                          val_ratio: float = 0.2, attempts: int = 3000):
    """Group-disjoint train/validation split; optimize class coverage when possible."""
    groups = np.asarray(groups)
    y_cls = np.asarray(y_cls, dtype=np.int64)
    unique = np.unique(groups)
    if len(unique) < 3:
        raise ValueError(
            f"Only {len(unique)} independent Chronics groups in controlled training data; "
            "use at least 3, preferably 10-20 or more."
        )
    n_val = max(1, min(len(unique) - 1, int(round(len(unique) * val_ratio))))
    rng = np.random.default_rng(seed)
    total_counts = np.bincount(y_cls, minlength=3).astype(float)
    total_dist = total_counts / max(total_counts.sum(), 1.0)
    best = None
    best_score = float("inf")
    for _ in range(attempts):
        val_groups = set(rng.choice(unique, size=n_val, replace=False).tolist())
        val_mask = np.asarray([g in val_groups for g in groups], dtype=bool)
        tr = np.flatnonzero(~val_mask)
        va = np.flatnonzero(val_mask)
        if not len(tr) or not len(va):
            continue
        tr_counts = np.bincount(y_cls[tr], minlength=3).astype(float)
        va_counts = np.bincount(y_cls[va], minlength=3).astype(float)
        tr_dist = tr_counts / max(tr_counts.sum(), 1.0)
        va_dist = va_counts / max(va_counts.sum(), 1.0)
        missing_penalty = 5.0 * (
            np.count_nonzero(tr_counts == 0) + np.count_nonzero(va_counts == 0)
        )
        size_penalty = ((len(va) / len(groups)) - val_ratio) ** 2
        score = missing_penalty + np.square(tr_dist - total_dist).sum() + np.square(va_dist - total_dist).sum() + size_penalty
        if score < best_score:
            best_score = float(score)
            best = (tr, va, sorted(int(x) for x in set(groups[tr])),
                    sorted(int(x) for x in set(groups[va])), tr_counts, va_counts)
            if score < 0.02:
                break
    if best is None:
        raise RuntimeError("Could not construct a group-disjoint train/validation split")
    tr, va, tr_groups, va_groups, tr_counts, va_counts = best
    info = {
        "split_strategy": "group-disjoint 80/20 (approx.) split by whole Chronics IDs",
        "train_group_ids": tr_groups,
        "validation_group_ids": va_groups,
        "n_train_groups": len(tr_groups),
        "n_validation_groups": len(va_groups),
        "train_class_counts": {str(i): int(v) for i, v in enumerate(tr_counts)},
        "validation_class_counts": {str(i): int(v) for i, v in enumerate(va_counts)},
        "split_score": best_score,
    }
    missing = [i for i in range(3) if tr_counts[i] == 0 or va_counts[i] == 0]
    if missing:
        info["warning"] = f"Classes {missing} are absent from train or validation; class-stratified early stopping is limited."
    return tr, va, info


def train_gnn_v2(
    outdir: Path, *, train_dataset: Path, test_dataset: Path,
    epochs: int = 100, batch_size: int = 32, hidden_dim: int = 64,
    learning_rate: float = 1e-3, dropout: float = 0.15,
    patience: int = 12, seed: int = 2026, device: str = "auto",
    lambda_reg: float = 1.0, lambda_cls: float = 1.0,
):
    started = time.monotonic()
    outdir = Path(outdir)
    train_dataset, test_dataset = Path(train_dataset), Path(test_dataset)
    _seed_all(seed)
    train = _load_dataset(train_dataset)
    test = _load_dataset(test_dataset)
    _check_pair(train, test, train_dataset, test_dataset)

    def report_verified(dataset_path: Path) -> bool:
        report_path = dataset_path.with_suffix(".report.json")
        if not report_path.exists():
            return False
        try:
            with report_path.open("r", encoding="utf-8") as handle:
                return bool(json.load(handle).get("independent_chronics_verified", False))
        except (OSError, json.JSONDecodeError):
            return False

    train_ids_verified = report_verified(train_dataset)
    test_ids_verified = report_verified(test_dataset)

    X = np.asarray(train["X"], dtype=np.float32)
    status = np.asarray(train["line_status"], dtype=np.float32)
    y_reg = np.asarray(train["y_failures"], dtype=np.float32)
    y_cls = np.asarray(train["y_class"], dtype=np.int64)
    reg_valid = np.asarray(train["y_reg_valid"], dtype=bool)
    reg_censored = np.asarray(
        train.get("y_reg_censored", np.zeros(len(y_reg), dtype=bool)), dtype=bool
    )
    if np.any(reg_valid & reg_censored):
        raise ValueError("Training data marks a row as both exact and censored")
    target_schema_version = int(np.asarray(train.get("target_schema_version", 1)).item())
    if target_schema_version >= 2 and not np.all(reg_valid | reg_censored):
        raise ValueError(
            "Target schema v2 requires every row to be either exact or right-censored; "
            "unlabelled rows remain. Inspect the dataset report before training."
        )
    groups = np.asarray(train["group_id"], dtype=np.int64)
    causal_index = np.asarray(train["causal_index"], dtype=np.int64)
    if X.ndim != 3 or not np.isfinite(X).all():
        raise ValueError("Training X must be finite [samples,nodes,features]")
    if not np.isin(y_cls, (0, 1, 2)).all():
        raise ValueError("Risk classes must be 0, 1, 2")
    if not np.any(reg_valid):
        raise ValueError("No regression-valid controlled training samples")

    train_idx, val_idx, split_info = _make_train_val_split(groups, y_cls, seed)
    # Include the separately stored line-status feature as in the v1 model.
    X7 = np.concatenate([X, status[..., None]], axis=-1).astype(np.float32)
    feature_mean = X7[train_idx].reshape(-1, X7.shape[-1]).mean(axis=0)
    feature_std = X7[train_idx].reshape(-1, X7.shape[-1]).std(axis=0)
    feature_std[feature_std < 1e-6] = 1.0
    X7 = (X7 - feature_mean[None, None, :]) / feature_std[None, None, :]

    X_test = np.asarray(test["X"], dtype=np.float32)
    status_test = np.asarray(test["line_status"], dtype=np.float32)
    y_test_reg = np.asarray(test["y_failures"], dtype=np.float32)
    y_test_cls = np.asarray(test["y_class"], dtype=np.int64)
    test_reg_valid = np.asarray(test["y_reg_valid"], dtype=bool)
    test_reg_censored = np.asarray(
        test.get("y_reg_censored", np.zeros(len(y_test_reg), dtype=bool)), dtype=bool
    )
    if np.any(test_reg_valid & test_reg_censored):
        raise ValueError("Test data marks a row as both exact and censored")
    if target_schema_version >= 2 and not np.all(test_reg_valid | test_reg_censored):
        raise ValueError(
            "Target schema v2 test data contains rows that are neither exact nor censored"
        )
    test_causal_index = np.asarray(test["causal_index"], dtype=np.int64)
    X_test7 = np.concatenate([X_test, status_test[..., None]], axis=-1).astype(np.float32)
    X_test7 = (X_test7 - feature_mean[None, None, :]) / feature_std[None, None, :]

    A_phys_raw = np.asarray(train["A_phys"], dtype=np.float32)
    A_phys = (A_phys_raw > 0).astype(np.float32) + np.eye(A_phys_raw.shape[0], dtype=np.float32)
    A_phys_t = normalize_adjacency(torch.as_tensor(A_phys), absolute_degree=False)
    A_causal_bank_raw = np.asarray(train["A_causal_bank"], dtype=np.float32)
    A_causal_bank_t = normalize_adjacency(
        torch.as_tensor(A_causal_bank_raw), absolute_degree=True
    )

    device_obj = torch.device(
        "cuda" if device == "auto" and torch.cuda.is_available()
        else "cpu" if device == "auto" else device
    )
    if device_obj.type == "cpu":
        torch.set_num_threads(1)

    X_t = torch.as_tensor(X7, dtype=torch.float32)
    y_reg_t = torch.as_tensor(y_reg, dtype=torch.float32)
    y_cls_t = torch.as_tensor(y_cls, dtype=torch.long)
    reg_valid_t = torch.as_tensor(reg_valid, dtype=torch.bool)
    reg_censored_t = torch.as_tensor(reg_censored, dtype=torch.bool)
    causal_index_t = torch.as_tensor(causal_index, dtype=torch.long)
    X_test_t = torch.as_tensor(X_test7, dtype=torch.float32)
    y_test_reg_t = torch.as_tensor(y_test_reg, dtype=torch.float32)
    y_test_cls_t = torch.as_tensor(y_test_cls, dtype=torch.long)
    test_reg_valid_t = torch.as_tensor(test_reg_valid, dtype=torch.bool)
    test_reg_censored_t = torch.as_tensor(test_reg_censored, dtype=torch.bool)
    test_causal_index_t = torch.as_tensor(test_causal_index, dtype=torch.long)
    A_phys_t = A_phys_t.to(device_obj)
    A_causal_bank_t = A_causal_bank_t.to(device_obj)

    def make_loader(indices, shuffle=False):
        ds = TensorDataset(
            X_t[indices], y_reg_t[indices], y_cls_t[indices],
            reg_valid_t[indices], reg_censored_t[indices], causal_index_t[indices],
        )
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    train_loader = make_loader(train_idx, shuffle=True)
    val_loader = make_loader(val_idx, shuffle=False)
    test_ds = TensorDataset(
        X_test_t, y_test_reg_t, y_test_cls_t, test_reg_valid_t,
        test_reg_censored_t, test_causal_index_t,
    )
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = CausalDualGNN(in_dim=X7.shape[-1], hidden_dim=hidden_dim, dropout=dropout).to(device_obj)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    counts = np.bincount(y_cls[train_idx], minlength=3).astype(np.float32)
    class_weights = len(train_idx) / (3.0 * np.maximum(counts, 1.0))
    class_weights = np.minimum(class_weights, 10.0)
    cls_loss_fn = nn.CrossEntropyLoss(
        weight=torch.as_tensor(class_weights, dtype=torch.float32, device=device_obj)
    )

    def run_epoch(loader, training: bool):
        model.train(training)
        totals = {
            "loss": 0.0, "reg": 0.0, "cls": 0.0, "n": 0,
            "n_reg": 0, "n_reg_exact": 0, "n_reg_censored": 0,
        }
        for xb, yrb, ycb, rvb, rcb, cib in loader:
            xb = xb.to(device_obj)
            yrb = yrb.to(device_obj)
            ycb = ycb.to(device_obj)
            rvb = rvb.to(device_obj)
            rcb = rcb.to(device_obj)
            cib = cib.to(device_obj)
            Ac_batch = A_causal_bank_t[cib]
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(training):
                pred_reg, pred_cls = model(xb, A_phys_t, Ac_batch)
                loss_reg, n_exact, n_censored = _censored_regression_loss(
                    pred_reg, yrb, rvb, rcb
                )
                loss_cls = cls_loss_fn(pred_cls, ycb)
                loss = lambda_reg * loss_reg + lambda_cls * loss_cls
                if training:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    optimizer.step()
            b = len(xb)
            totals["loss"] += float(loss.detach()) * b
            totals["cls"] += float(loss_cls.detach()) * b
            totals["n"] += b
            n_supervised = n_exact + n_censored
            if n_supervised:
                totals["reg"] += float(loss_reg.detach()) * n_supervised
                totals["n_reg"] += n_supervised
                totals["n_reg_exact"] += n_exact
                totals["n_reg_censored"] += n_censored
        return {
            "loss": totals["loss"] / max(totals["n"], 1),
            "reg_loss": totals["reg"] / max(totals["n_reg"], 1),
            "cls_loss": totals["cls"] / max(totals["n"], 1),
            "regression_valid_samples": totals["n_reg"],
            "regression_exact_samples": totals["n_reg_exact"],
            "regression_censored_samples": totals["n_reg_censored"],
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
            f"[gnn-train-v2] epoch {epoch:03d}/{epochs} "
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
                print(f"[gnn-train-v2] early stopping at epoch {epoch}; best epoch={best_epoch}", flush=True)
                break
    if best_state is None:
        raise RuntimeError("Training did not produce a valid model state")
    model.load_state_dict(best_state)

    def predict(loader, has_sample_ids=False):
        model.eval()
        yreg_true, yreg_pred, ycls_true, ycls_pred = [], [], [], []
        valid_rows, censored_rows, probabilities, causal_ids = [], [], [], []
        with torch.no_grad():
            for batch in loader:
                xb, yrb, ycb, rvb, rcb, cib = batch[:6]
                xb = xb.to(device_obj)
                cib = cib.to(device_obj)
                pred_reg, logits = model(xb, A_phys_t, A_causal_bank_t[cib])
                probs = torch.softmax(logits, dim=-1)
                yreg_true.extend(yrb.numpy().tolist())
                yreg_pred.extend(pred_reg.cpu().numpy().tolist())
                ycls_true.extend(ycb.numpy().tolist())
                ycls_pred.extend(logits.argmax(dim=-1).cpu().numpy().tolist())
                valid_rows.extend(rvb.numpy().tolist())
                censored_rows.extend(rcb.numpy().tolist())
                probabilities.extend(probs.cpu().numpy().tolist())
                causal_ids.extend(cib.cpu().numpy().tolist())
        return (
            np.asarray(yreg_true), np.asarray(yreg_pred),
            np.asarray(ycls_true), np.asarray(ycls_pred),
            np.asarray(valid_rows, dtype=bool), np.asarray(censored_rows, dtype=bool),
            np.asarray(probabilities),
            np.asarray(causal_ids, dtype=np.int64),
        )

    train_eval = predict(make_loader(train_idx, shuffle=False))
    val_eval = predict(val_loader)
    test_eval = predict(test_loader)
    test_metrics = _metrics(test_eval[0], test_eval[1], test_eval[2], test_eval[3], test_eval[4])
    test_metrics["n_regression_censored"] = int(test_eval[5].sum())
    test_metrics["regression_censored"] = _censored_regression_metrics(
        test_eval[0], test_eval[1], test_eval[5]
    )
    test_metrics["n_regression_unlabelled"] = int(
        len(test_eval[4]) - int(test_eval[4].sum()) - int(test_eval[5].sum())
    )
    test_metrics["n_regression_excluded"] = test_metrics["n_regression_unlabelled"]

    outdir.mkdir(parents=True, exist_ok=True)
    model_path = outdir / "causal_dual_gnn_v2.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "in_dim": int(X7.shape[-1]),
        "hidden_dim": int(hidden_dim),
        "dropout": float(dropout),
        "feature_mean": feature_mean.tolist(),
        "feature_std": feature_std.tolist(),
        "feature_names": [str(x) for x in train["feature_names"].tolist()] + ["line_status"],
        "A_phys_raw": A_phys_raw,
        "A_causal_bank_raw": A_causal_bank_raw,
        "causal_fault_ids": np.asarray(train["causal_fault_ids"], dtype=np.int64),
        "causal_selection": "select B by zero-based initial_fault line ID; no global B averaging",
        "target_definition": str(train.get("target_definition", np.asarray("unknown")).item()),
        "training_mode": "controlled load_factor x renewable_penetration",
        "test_mode": "untouched raw Grid2Op Chronics",
    }, model_path)

    def metric_from_eval(values):
        result = _metrics(values[0], values[1], values[2], values[3], values[4])
        result["n_regression_censored"] = int(values[5].sum())
        result["regression_censored"] = _censored_regression_metrics(
            values[0], values[1], values[5]
        )
        result["n_regression_unlabelled"] = int(
            len(values[4]) - int(values[4].sum()) - int(values[5].sum())
        )
        result["n_regression_excluded"] = result["n_regression_unlabelled"]
        return result

    test_sample_meta = {
        "initial_fault": np.asarray(test["initial_fault"], dtype=np.int64),
        "chronic_id": np.asarray(test.get("chronic_id", np.asarray([""] * len(test["X"])))) .astype(str),
        "scenario_id": np.asarray(test.get("scenario_id", np.arange(len(test["X"]))), dtype=np.int64),
        "condition_id": np.asarray(test.get("condition_id", np.full(len(test["X"]), -1)), dtype=np.int64),
        "renewable_penetration_actual": np.asarray(test.get("renewable_penetration_actual", np.full(len(test["X"]), -1.0)), dtype=float),
        "terminal_trigger_lines": np.asarray(
            test.get("terminal_trigger_lines", np.asarray([""] * len(test["X"])))
        ).astype(str),
    }
    with (outdir / "gnn_v2_raw_test_predictions.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "sample_index", "chronic_id", "scenario_id", "initial_fault",
            "renewable_penetration_actual", "y_failures_true", "y_failures_pred",
            "regression_valid", "regression_censored", "terminal_trigger_lines",
            "risk_class_true", "risk_class_pred",
            "prob_safe", "prob_warning", "prob_emergency", "causal_matrix_fault_id",
        ])
        for i in range(len(test["X"])):
            writer.writerow([
                i, test_sample_meta["chronic_id"][i], int(test_sample_meta["scenario_id"][i]),
                int(test_sample_meta["initial_fault"][i]),
                float(test_sample_meta["renewable_penetration_actual"][i]),
                int(test_eval[0][i]), float(test_eval[1][i]), int(test_eval[4][i]),
                int(test_eval[5][i]), test_sample_meta["terminal_trigger_lines"][i],
                int(test_eval[2][i]), int(test_eval[3][i]),
                *[float(v) for v in test_eval[6][i]],
                int(train["causal_fault_ids"][test_eval[7][i]]),
            ])

    metrics = {
        "version": 3,
        "target_schema_version": int(np.asarray(train.get("target_schema_version", 1)).item()),
        "train_dataset": str(train_dataset),
        "test_dataset": str(test_dataset),
        "training_dataset_mode": "controlled",
        "test_dataset_mode": "raw",
        "n_train_examples_total": int(len(X)),
        "n_external_test_examples": int(len(test["X"])),
        "n_nodes": int(X.shape[1]),
        "feature_names": [str(x) for x in train["feature_names"].tolist()] + ["line_status"],
        "causal_matrix_strategy": "fault-specific B bank; select B using each sample's initial_fault; no averaging",
        "physical_graph_strategy": "v1 shared-substation line adjacency (59x59); Ybus weighting not yet enabled",
        "target_definition": str(train["target_definition"].item()),
        "split": {
            **split_info,
            "n_train": int(len(train_idx)),
            "n_validation": int(len(val_idx)),
            "n_external_test": int(len(test["X"])),
            "train_regression_valid": int(train_eval[4].sum()),
            "validation_regression_valid": int(val_eval[4].sum()),
            "external_test_regression_valid": int(test_eval[4].sum()),
            "train_regression_censored": int(train_eval[5].sum()),
            "validation_regression_censored": int(val_eval[5].sum()),
            "external_test_regression_censored": int(test_eval[5].sum()),
        },
        "best_epoch": int(best_epoch),
        "best_validation_loss": float(best_val),
        "train": metric_from_eval(train_eval),
        "validation": metric_from_eval(val_eval),
        "external_raw_chronics_test": test_metrics,
        "class_weights": class_weights.tolist(),
        "training_history": history,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "chronics_independence": {
            "train_ids": sorted(set(np.asarray(train["chronic_id"]).astype(str).tolist())),
            "test_ids": sorted(set(np.asarray(test["chronic_id"]).astype(str).tolist())),
            "overlap": [],
            "train_chronics_ids_verified": bool(train_ids_verified),
            "test_chronics_ids_verified": bool(test_ids_verified),
            "verified_by_id_intersection": bool(train_ids_verified and test_ids_verified),
        },
        "caveats": [
            "The revised target counts the terminal overloaded line event when its trip would cause islanding or AC non-convergence. Max-depth paths remain right-censored lower bounds and use one-sided regression loss.",
            "This target is the maximum additional line-outage event count along an explored quasi-static AC cascade-tree path; it is not the old v1 next-H-Grid2Op-steps target.",
            "The physical graph remains the original shared-substation line adjacency; Ybus-derived electrical weighting is a separate extension.",
            "The controlled renewable share uses proportional renewable dispatch bounded by generator Pmin/Pmax and conventional headroom; it does not reproduce weather-dependent availability exactly.",
        ],
    }
    save_json(outdir / "gnn_v2_metrics.json", metrics)
    print(f"[gnn-train-v2] saved model: {model_path}", flush=True)
    print(f"[gnn-train-v2] raw Chronics test: {json.dumps(test_metrics, ensure_ascii=False)}", flush=True)
    print(f"[gnn-train-v2] report: {outdir / 'gnn_v2_metrics.json'}", flush=True)
    return metrics
