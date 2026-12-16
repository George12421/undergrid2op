"""Paper Alg.2 approximation: signed simple causal paths of <= max_hops.

B[target, source] is a source -> target directed weight. Non-adjacent
causal edges are allowed. We use all SIMPLE paths up to 3 hops, not all
walks on a cyclic graph (otherwise infinite sums require convergence).
"""
from __future__ import annotations
import numpy as np


def intervene_on_previous_failures(B: np.ndarray, failure_history: list[int]):
    if not failure_history:
        raise ValueError("Need at least one failed line")
    matrix = np.array(B, dtype=float, copy=True)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("B must be square")
    for i in failure_history[:-1]:
        matrix[int(i), :] = 0.0   # Paper eq.(18); remove parent -> failed line
    return matrix


def path_effects(B: np.ndarray, source: int, *, max_hops: int=3, edge_threshold: float=0.0):
    """Return signed sum of products along all simple paths from source."""
    n = B.shape[0]
    if B.shape != (n, n) or not 0 <= source < n or max_hops < 1:
        raise ValueError("Bad B/source/max_hops")
    # B[i,j] = source j -> target i
    by_source = [np.flatnonzero(np.abs(B[:, j]) > edge_threshold) for j in range(n)]
    total = np.zeros(n, dtype=float)
    def dfs(node: int, product: float, visited: set[int], depth: int):
        if depth >= max_hops:
            return
        for target in by_source[node]:
            target = int(target)
            if target in visited:
                continue
            next_prod = product * B[target, node]
            total[target] += next_prod
            dfs(target, next_prod, visited | {target}, depth + 1)
    dfs(int(source), 1., {int(source)}, 0)
    total[source] = 0.0
    return total


def cpath_predict(B: np.ndarray, history: list[int], *, top_fraction: float=0.25,
                  max_hops: int=3, edge_threshold: float=0.0):
    """Return predicted candidate IDs and normalized absolute causal effects."""
    if not 0 < top_fraction <= 1:
        raise ValueError("top_fraction must be (0,1]")
    altered = intervene_on_previous_failures(B, history)
    effects = path_effects(altered, int(history[-1]), max_hops=max_hops,
                           edge_threshold=edge_threshold)
    scores = np.abs(effects)
    scores[np.asarray(history, dtype=int)] = 0.0
    denom = float(scores.sum())
    if denom > 0:
        scores /= denom
    n = B.shape[0]
    count = max(1, int(np.ceil(n * top_fraction)))
    candidates = [int(i) for i in np.argsort(-scores, kind="stable")
                  if scores[i] > 1e-12 and i not in history]
    return candidates[:count], scores
