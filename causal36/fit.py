"""Paper Algorithm 1 adaptation: SparseICA -> assignment -> scale -> B.

Sparse-ICA/gSCAD implementation follows the submitted jsB_mask.py. The
assignment here is the best SINGLE Hungarian assignment, NOT Murty's k-best
cyclic candidate enumeration. Do not call it exact cyclic-LiNGAM identification.
"""
from __future__ import annotations

import warnings
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment

from .common import load_json, read_square_matrix, write_csv_no_header, save_json


def _gscad_derivative(W, lam=0.05, lam1=0.075, a=3.7, m=200.):
    beta = np.abs(W)
    first = np.tanh(m * beta) * (beta <= lam1)
    denom = max((a - 1) * lam1, 1e-9)
    second = (np.tanh(m * lam1) * np.maximum(0, a * lam1 - beta)
              / denom * (beta > lam1))
    return lam * (first + second) * np.sign(W)


def sparse_ica(X: np.ndarray, *, steps: int=500, learning_rate=0.01,
               penalty: float=0.05, ridge: float=1e-6,
               tol: float=1e-6, seed: int=2024) -> tuple[np.ndarray,dict]:
    """X is (line, sample); produce W approximately mapping X -> noises."""
    X = np.asarray(X, dtype=np.float64)
    n, m = X.shape
    if m < max(n + 1, 3 * n):
        raise ValueError(f"Insufficient paired samples {m} for {n} features; "
                         f"require >= {3*n} as a conservative numerical gate")
    if not np.isfinite(X).all():
        raise ValueError("Input anomalies contain NaN/Inf")
    sd = X.std(axis=1)
    if np.any(sd < 1e-10):
        raise ValueError(f"Near-constant anomaly rows, example IDs {np.flatnonzero(sd<1e-10)[:8]}")
    XC = X - X.mean(axis=1, keepdims=True)
    cov = np.cov(XC)
    eigenval, V = eigh(cov, check_finite=True)
    eps = max(ridge, 1e-10)
    effective_rank = int(np.count_nonzero(eigenval > max(eigenval[-1],eps)*1e-6))
    whitening = np.diag(1. / np.sqrt(np.maximum(eigenval, eps))) @ V.T
    X_white = whitening @ XC
    W = np.eye(n)
    n_steps = 0
    change = float('inf')
    for it in range(steps):
        old = W.copy()
        Y = W @ X_white
        expectation = (np.tanh(Y) @ Y.T) / m
        gradient = (np.eye(n) - expectation -
                    (_gscad_derivative(W, lam=penalty) @ W.T)) @ W
        W += learning_rate * gradient
        # Polar orthogonalization: preserve an ICA unmixing basis.
        U, _, Vh = np.linalg.svd(W, full_matrices=False)
        W = U @ Vh
        change = float(np.max(np.abs(W - old)))
        n_steps = it + 1
        if change < tol:
            break
    W_ica = W @ whitening
    if not np.isfinite(W_ica).all():
        raise ValueError("ICA returned non-finite unmixing matrix")
    info = {"n_steps": n_steps, "final_change": change,
            "effective_covariance_rank": effective_rank,
            "n_features": n, "n_samples": m,
            "covariance_min_eig": float(eigenval[0]),
            "covariance_max_eig": float(eigenval[-1])}
    return W_ica, info


def unmixing_to_b(W_ica: np.ndarray, threshold: float=0.02) -> tuple[np.ndarray,dict]:
    """Hungarian minimization of sum 1/|W[row,col]|, row normalization."""
    W = np.asarray(W_ica, float)
    n = len(W)
    if W.shape != (n, n):
        raise ValueError("W must be square")
    costs = 1. / (np.abs(W) + 1e-12)
    rows, cols = linear_sum_assignment(costs)
    ordered = np.zeros_like(W)
    ordered[cols, :] = W[rows, :]
    diag = np.diag(ordered).copy()
    if np.any(np.abs(diag) < 1e-8):
        raise ValueError("ICA/assignment near-zero diagonal, model not identifiable")
    aligned = ordered / diag[:, None]
    B = np.eye(n) - aligned
    np.fill_diagonal(B, 0.0)
    B[np.abs(B) < threshold] = 0.0
    return B, {"assignment_cost": float(costs[rows, cols].sum()),
               "min_abs_assigned_diagonal": float(np.abs(diag).min()),
               "B_nonzero": int(np.count_nonzero(B)),
               "B_spectral_radius": float(max(np.abs(np.linalg.eigvals(B))))}


def apply_physical_mask(B: np.ndarray, physical_adj: np.ndarray, mask_value: float):
    """Keep adjacent line effects; multiply NON-adjacent effects by mask_value."""
    if not (0 <= mask_value <= 1):
        raise ValueError("mask_value must be in [0,1]")
    if physical_adj.shape != B.shape:
        raise ValueError("Physical adjacency shape != B shape")
    mult = np.where(np.asarray(physical_adj).astype(bool), 1., mask_value)
    result = B * mult
    np.fill_diagonal(result, 0.0)
    return result


def fit_all(outdir: Path, masks: list[float], *, iterations: int,
            threshold: float, seed: int, min_samples: int=0,
            make_plots: bool=False):
    meta = load_json(outdir / "grid_metadata.json")
    n = int(meta["n_line"])
    adj = read_square_matrix(outdir / "physical_line_topology.csv", n)
    npz_files = sorted((outdir / "anomaly_data_npz").glob("anomaly_F*.npz"))
    if not npz_files:
        raise FileNotFoundError("No anomaly_F*.npz. Run collect before fit.")
    stats = {}
    for idx, f in enumerate(npz_files):
        with np.load(f) as data:
            X = np.asarray(data["anomalyMatrix"], float)
        if X.shape[0] != n:
            raise ValueError(f"{f}: {X.shape[0]} rows but expected {n}")
        if X.shape[1] < max(3*n, min_samples):
            warnings.warn(f"SKIP {f.name}: only {X.shape[1]} samples; "
                          f"need >= {max(3*n, min_samples)}")
            stats[f.stem] = {"status": "skipped_insufficient_samples", "n_samples": int(X.shape[1])}
            continue
        try:
            W, info = sparse_ica(X, steps=iterations, seed=seed+idx)
            raw_b, info_b = unmixing_to_b(W, threshold)
            record = {"status": "ok", **info, **info_b}
            if info["effective_covariance_rank"] < n:
                warnings.warn(f"{f.name}: covariance rank {info['effective_covariance_rank']}/{n}; "
                              "ICA may be unreliable")
            for mask in masks:
                refined = apply_physical_mask(raw_b, adj, mask)
                folder = outdir / "causal_results_csv" / f"mask_{mask:g}"
                path = folder / f"causal_B_{f.stem}.csv"
                write_csv_no_header(path, refined)
                # Save BOTH raw and masked results: mask=1 is data-only control.
                if make_plots:
                    from .plotting import save_causal_graph
                    save_causal_graph(refined, outdir / "causal_results_png" /
                                      f"mask_{mask:g}" / f"causal_graph_{f.stem}.png")
            stats[f.stem] = record
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            stats[f.stem] = {"status": "failed", "reason": str(exc)}
            warnings.warn(f"FAILED {f.name}: {exc}")
        if (idx + 1) % 5 == 0 or idx + 1 == len(npz_files):
            print(f"[fit] {idx+1}/{len(npz_files)}: last={f.stem} "
                  f"status={stats[f.stem]['status']}")
    save_json(outdir / "fitting_report.json", {
        "source": "SparseICA + one Hungarian assignment; no Murty k-best cyclic equivalence resolution",
        "axis_convention": "B[i,j] means j causes i; row/column zero-based Grid2Op line IDs",
        "masks": masks, "threshold": threshold, "iterations": iterations,
        "results": stats,
    })
    good = sum(v["status"] == "ok" for v in stats.values())
    if good == 0:
        raise RuntimeError("No causal matrices could be fitted. See fitting_report.json; "
                           "collect more valid samples or inspect rank and injection variation")
    print(f"[fit] {good}/{len(npz_files)} fitted; results: {outdir/'causal_results_csv'}")
    return stats
