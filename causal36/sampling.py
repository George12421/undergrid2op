"""Independent 2D LHS multipliers and explicit power-balance correction."""
from __future__ import annotations

import numpy as np
from scipy.stats import qmc


def lhs_sample(n: int, load_bounds=(0.9, 1.1), renew_bounds=(0., 1.), seed=2024):
    if n < 1:
        raise ValueError("sample count must be positive")
    if not (0 < load_bounds[0] <= load_bounds[1]):
        raise ValueError("load bounds must be positive")
    if not (0 <= renew_bounds[0] <= renew_bounds[1]):
        raise ValueError("renewable bounds must be nonnegative")
    unit = qmc.LatinHypercube(d=2, seed=int(seed)).random(n)
    return qmc.scale(unit, [load_bounds[0], renew_bounds[0]],
                     [load_bounds[1], renew_bounds[1]])


def allocate_balancing(delta: float, p: np.ndarray, pmin: np.ndarray, pmax: np.ndarray,
                       conventional: np.ndarray, tol: float=1e-3):
    """Distribute net change among conventional units according to headroom.

    Does NOT invoke optimal power flow or AGC; it is a static balancing rule.
    Fails explicitly when there is insufficient headroom (no silent clipping).
    """
    result = p.copy()
    if abs(delta) <= tol:
        return result
    avail = np.where(conventional, np.maximum(0., pmax - result) if delta > 0
                     else np.maximum(0., result - pmin), 0.)
    total = float(avail.sum())
    if total < abs(delta) - tol or total < tol:
        return None
    result += np.sign(delta) * avail / total * abs(delta)
    return result


def perturbed_injections(env, obs, load_scale: float, renew_scale: float, *,
                         rng: np.random.Generator | None = None,
                         load_jitter: float = 0.05, renew_jitter: float = 0.20):
    """Vary independent load/generator components around macro LHS multipliers.

    Small independent perturbations enrich training beyond a 2D load/renewable
    manifold. Existing chronics supply the slower baseline trends. When rng is
    None, use the macro-only multipliers (deterministic test compatibility).
    """
    gen_p_orig = np.asarray(obs.gen_p, float)
    ren = np.asarray(getattr(env, "gen_renewable", np.zeros(len(gen_p_orig), bool)), bool)
    load_delta = (rng.uniform(-load_jitter, load_jitter, len(obs.load_p))
                  if rng is not None else np.zeros(len(obs.load_p)))
    ren_delta = (rng.uniform(-renew_jitter, renew_jitter, np.count_nonzero(ren))
                 if rng is not None else np.zeros(np.count_nonzero(ren)))
    load_multipliers = load_scale * (1. + load_delta)
    load_p = np.asarray(obs.load_p, float) * load_multipliers
    load_q = np.asarray(obs.load_q, float) * load_multipliers
    new_gen_p = gen_p_orig.copy()
    new_gen_p[ren] *= np.maximum(0., renew_scale * (1. + ren_delta))
    pmin = np.asarray(getattr(env, "gen_pmin", np.zeros_like(new_gen_p)), float)
    pmax = np.asarray(getattr(env, "gen_pmax", np.full_like(new_gen_p, np.inf)), float)
    if np.any(new_gen_p[ren] < pmin[ren] - 1e-6) or np.any(new_gen_p[ren] > pmax[ren] + 1e-6):
        return None
    delta = float((load_p.sum() - np.asarray(obs.load_p, float).sum()) -
                  (new_gen_p[ren].sum() - gen_p_orig[ren].sum()))
    balanced = allocate_balancing(delta, new_gen_p, pmin, pmax, ~ren)
    if balanced is None:
        return None
    return {"new_load_p": load_p, "new_load_q": load_q, "new_gen_p": balanced}


def _bounded_proportional_dispatch(total: float, lower: np.ndarray,
                                   upper: np.ndarray, weights: np.ndarray,
                                   tol: float = 1e-5) -> np.ndarray | None:
    """Allocate ``total`` across units, proportionally to weights and within bounds."""
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if lower.shape != upper.shape or lower.shape != weights.shape:
        raise ValueError("lower/upper/weights must have identical shapes")
    capacity = np.maximum(upper - lower, 0.0)
    remaining = float(total - lower.sum())
    if remaining < -tol or remaining > capacity.sum() + tol:
        return None
    remaining = min(max(remaining, 0.0), float(capacity.sum()))
    if remaining <= tol:
        return lower.copy()
    weights = np.maximum(weights, 0.0)
    if weights.sum() <= tol:
        weights = np.where(np.isfinite(capacity), capacity, 1.0)
    if weights.sum() <= tol or not np.isfinite(weights).all():
        return None

    # Find alpha such that sum(min(capacity_i, alpha * weight_i)) = remaining.
    lo, hi = 0.0, 1.0
    for _ in range(100):
        if np.minimum(capacity, hi * weights).sum() >= remaining:
            break
        hi *= 2.0
    else:
        return None
    for _ in range(80):
        mid = (lo + hi) / 2.0
        value = float(np.minimum(capacity, mid * weights).sum())
        if value < remaining:
            lo = mid
        else:
            hi = mid
    allocated = np.minimum(capacity, hi * weights)
    result = lower + allocated
    if abs(float(result.sum()) - total) > max(tol, 1e-4 * max(abs(total), 1.0)):
        return None
    return result


def controlled_injections(env, obs, load_factor: float, renewable_penetration: float,
                          *, tol: float = 1e-3):
    """Create a controlled operating point with a target RES share of total load.

    Loads are scaled uniformly (P and Q). Renewable dispatch is redistributed
    proportionally to its original snapshot dispatch, subject to generator
    Pmin/Pmax. Conventional generators then balance the net injection change
    using the existing static headroom allocation rule.

    This keeps the renewable-generator locations and relative dispatch pattern
    fixed; it does NOT create new renewable spatial profiles or model weather
    availability beyond the Grid2Op generator Pmax bounds.

    Returns the Grid2Op ``Simulator.predict`` injection kwargs, or ``None`` if
    the requested point is infeasible under the available generator bounds.
    """
    load_factor = float(load_factor)
    renewable_penetration = float(renewable_penetration)
    if load_factor <= 0:
        raise ValueError("load_factor must be positive")
    if not 0.0 <= renewable_penetration <= 1.0:
        raise ValueError("renewable_penetration must be in [0, 1]")

    load_p0 = np.asarray(obs.load_p, dtype=float)
    load_q0 = np.asarray(obs.load_q, dtype=float)
    gen_p0 = np.asarray(obs.gen_p, dtype=float)
    load_p = load_p0 * load_factor
    load_q = load_q0 * load_factor

    renewable = np.asarray(
        getattr(env, "gen_renewable", np.zeros(len(gen_p0), dtype=bool)), dtype=bool
    )
    if renewable.shape != gen_p0.shape or not np.any(renewable):
        return None
    conventional = ~renewable
    pmin = np.asarray(getattr(env, "gen_pmin", np.zeros_like(gen_p0)), dtype=float)
    pmax = np.asarray(getattr(env, "gen_pmax", np.full_like(gen_p0, np.inf)), dtype=float)
    if pmin.shape != gen_p0.shape or pmax.shape != gen_p0.shape:
        raise ValueError("Generator Pmin/Pmax dimensions do not match gen_p")

    target_res_total = renewable_penetration * float(load_p.sum())
    res_dispatch = _bounded_proportional_dispatch(
        target_res_total,
        pmin[renewable],
        pmax[renewable],
        np.maximum(gen_p0[renewable] - pmin[renewable], 0.0),
        tol=tol,
    )
    if res_dispatch is None:
        return None

    gen_p = gen_p0.copy()
    old_res_total = float(gen_p0[renewable].sum())
    gen_p[renewable] = res_dispatch
    delta_conventional = (
        float(load_p.sum() - load_p0.sum())
        - float(gen_p[renewable].sum() - old_res_total)
    )
    balanced = allocate_balancing(
        delta_conventional, gen_p, pmin, pmax, conventional, tol=tol
    )
    if balanced is None:
        return None

    return {
        "new_load_p": load_p,
        "new_load_q": load_q,
        "new_gen_p": balanced,
    }
