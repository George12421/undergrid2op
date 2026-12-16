"""V3 cascading-risk indicators and explicit critical-load configuration.

Grid2Op environments provide load IDs, names, substations and time-varying
P/Q, but do not provide semantic labels such as hospital/telecom/priority load.
Critical loads must therefore be configured by the user in critical_loads.csv.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np


def export_load_inventory(env, obs, outdir: Path) -> tuple[Path, Path]:
    """Export all loads and a blank user-editable critical-load template."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    inventory_path = outdir / "load_inventory.csv"
    critical_path = outdir / "critical_loads.csv"

    names = [str(x) for x in getattr(env, "name_load", [f"load_{i}" for i in range(env.n_load)])]
    subids = np.asarray(getattr(env, "load_to_subid"), dtype=int)
    p = np.asarray(getattr(obs, "load_p"), dtype=float)
    q = np.asarray(getattr(obs, "load_q"), dtype=float)

    with inventory_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "load_id", "load_name", "substation_id_zero_based",
            "reference_load_p_mw", "reference_load_q_mvar",
            "positive_consumption_at_reference", "is_interconnection_or_negative_at_reference",
        ])
        for i in range(int(env.n_load)):
            writer.writerow([
                i, names[i], int(subids[i]), float(p[i]), float(q[i]),
                int(p[i] > 0), int(p[i] < 0),
            ])

    if not critical_path.exists():
        with critical_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["load_id", "is_critical", "critical_weight", "critical_level", "notes"])
            for i in range(int(env.n_load)):
                writer.writerow([i, 0, 1.0, "", "请依据实际负荷用途填写；不要仅凭负荷大小推断关键属性"])

    return inventory_path, critical_path


def load_critical_loads(path: str | Path | None, n_load: int) -> dict[int, float]:
    """Read user-labelled critical loads; return {load_id: positive weight}."""
    if path is None:
        return {}
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Critical-load configuration not found: {path}. "
            "Run `python run_pipeline.py v3-inspect-loads` and edit critical_loads.csv."
        )
    selected: dict[int, float] = {}
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {"load_id", "is_critical", "critical_weight"}
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(f"{path} must contain columns {sorted(required)}")
        for row in reader:
            load_id = int(row["load_id"])
            if not 0 <= load_id < int(n_load):
                raise ValueError(f"critical load_id {load_id} outside [0,{n_load})")
            flag = str(row["is_critical"]).strip().lower() in {"1", "true", "yes", "y"}
            if not flag:
                continue
            weight = float(row["critical_weight"])
            if not np.isfinite(weight) or weight <= 0:
                raise ValueError(f"Critical load {load_id} must have positive finite critical_weight")
            if load_id in selected:
                raise ValueError(f"Duplicate critical load_id={load_id} in {path}")
            selected[load_id] = weight
    return selected


TRIP_EMERGENCY_TERMINATIONS = {
    "initial_AC_nonconvergence",
    "AC_nonconvergence",
    "next_AC_nonconvergence",
    "candidate_would_island",
    "chronics_early_game_over",
}

TOTAL_LOAD_EMERGENCY_FRACTION = 0.05
CRITICAL_LOAD_FULL_LOSS_FRACTION = 0.95
ZERO_LOSS_TOLERANCE = 1e-6


def estimate_unserved_load(
    env,
    terminal_obs,
    reference_obs,
    failed_line_ids,
    critical_weights: dict[int, float] | None = None,
) -> dict[str, Any]:
    """Estimate unserved demand using pre-contingency load as the reference.

    This remains a quasi-static component active-power-balance proxy, not an
    explicit Grid2Op load-shedding measurement. Disconnected loads are counted
    from their pre-contingency reference demand, avoiding the old 0*1=0 issue
    when Grid2Op reports terminal load_p=0 after a load is disconnected.
    Connected component deficits are allocated proportionally over reference
    positive demand. Negative loads are treated as external injections.
    """
    critical_weights = critical_weights or {}
    n_sub = int(env.n_sub)
    n_line = int(env.n_line)
    line_or = np.asarray(env.line_or_to_subid, dtype=int)
    line_ex = np.asarray(env.line_ex_to_subid, dtype=int)
    failed = {int(x) for x in failed_line_ids if 0 <= int(x) < n_line}

    graph = nx.MultiGraph()
    graph.add_nodes_from(range(n_sub))
    for line_id, (u, v) in enumerate(zip(line_or, line_ex)):
        if line_id not in failed:
            graph.add_edge(int(u), int(v), key=int(line_id), line_id=int(line_id))
    components = list(nx.connected_components(graph))
    sub_to_component: dict[int, int] = {}
    for cid, comp in enumerate(components):
        for sub in comp:
            sub_to_component[int(sub)] = cid

    load_sub = np.asarray(env.load_to_subid, dtype=int)
    gen_sub = np.asarray(env.gen_to_subid, dtype=int)
    p_gen = np.asarray(terminal_obs.gen_p, dtype=float)
    p_load_ref = np.asarray(reference_obs.load_p, dtype=float)
    if len(p_load_ref) != int(env.n_load):
        raise ValueError("reference load_p dimensions do not match env.n_load")
    if len(p_gen) != int(env.n_gen):
        raise ValueError("gen_p dimensions do not match env.n_gen")
    if not np.isfinite(p_load_ref).all() or not np.isfinite(p_gen).all():
        raise ValueError("reference load_p or terminal gen_p contains NaN/Inf")

    reference_positive = np.maximum(p_load_ref, 0.0)
    reference_negative = np.maximum(-p_load_ref, 0.0)

    load_bus = getattr(terminal_obs, "load_bus", None)
    load_connected = (
        np.asarray(load_bus, dtype=int) > 0
        if load_bus is not None else np.ones(int(env.n_load), dtype=bool)
    )
    gen_bus = getattr(terminal_obs, "gen_bus", None)
    gen_connected = (
        np.asarray(gen_bus, dtype=int) > 0
        if gen_bus is not None else np.ones(int(env.n_gen), dtype=bool)
    )
    if load_connected.shape != (int(env.n_load),):
        raise ValueError("terminal load_bus dimensions do not match env.n_load")
    if gen_connected.shape != (int(env.n_gen),):
        raise ValueError("terminal gen_bus dimensions do not match env.n_gen")

    unserved_by_load = np.zeros(int(env.n_load), dtype=float)
    # A disconnected load is fully unserved at its pre-contingency demand.
    unserved_by_load[~load_connected] = reference_positive[~load_connected]

    # Estimate deficit in each connected component using the same operating
    # point's reference demand and terminal connected generation.
    for cid in range(len(components)):
        load_ids = [
            i for i in range(int(env.n_load))
            if sub_to_component.get(int(load_sub[i])) == cid
            and load_connected[i] and reference_positive[i] > 0.0
        ]
        gen_ids = [
            i for i in range(int(env.n_gen))
            if sub_to_component.get(int(gen_sub[i])) == cid and gen_connected[i]
        ]
        if not load_ids:
            continue
        demand = float(reference_positive[load_ids].sum())
        generation = float(np.maximum(p_gen[gen_ids], 0.0).sum()) if gen_ids else 0.0
        negative_ids = [
            i for i in range(int(env.n_load))
            if sub_to_component.get(int(load_sub[i])) == cid and load_connected[i]
        ]
        ext_injection = float(reference_negative[negative_ids].sum()) if negative_ids else 0.0
        deficit = min(demand, max(0.0, demand - generation - ext_injection))
        if demand > 1e-9 and deficit > 0.0:
            unserved_by_load[load_ids] += deficit * reference_positive[load_ids] / demand

    unserved_by_load = np.minimum(
        np.maximum(unserved_by_load, 0.0), reference_positive
    )
    total_unserved = float(unserved_by_load.sum())
    reference_total_positive_load = float(reference_positive.sum())
    total_fraction = (
        min(1.0, total_unserved / reference_total_positive_load)
        if reference_total_positive_load > 1e-9 else None
    )

    critical_ids = sorted(int(x) for x in critical_weights)
    critical_denominator = 0.0
    critical_unserved_weighted = 0.0
    critical_unserved_mw = 0.0
    critical_details: list[dict[str, Any]] = []
    for load_id in critical_ids:
        weight = float(critical_weights[load_id])
        reference_p = float(reference_positive[load_id])
        if reference_p <= 1e-9:
            critical_details.append({
                "load_id": load_id, "weight": weight, "reference_mw": reference_p,
                "unserved_mw": 0.0, "loss_fraction": None,
                "disconnected": bool(not load_connected[load_id]),
                "indicator_class": None, "valid": False,
            })
            continue
        terminal_unserved = float(unserved_by_load[load_id])
        loss_fraction = min(1.0, terminal_unserved / reference_p)
        disconnected = bool(not load_connected[load_id])
        if disconnected or loss_fraction >= CRITICAL_LOAD_FULL_LOSS_FRACTION:
            indicator_class = 2
        elif loss_fraction > ZERO_LOSS_TOLERANCE:
            indicator_class = 1
        else:
            indicator_class = 0
        critical_denominator += weight * reference_p
        critical_unserved_weighted += weight * terminal_unserved
        critical_unserved_mw += terminal_unserved
        critical_details.append({
            "load_id": load_id,
            "weight": weight,
            "reference_mw": reference_p,
            "unserved_mw": terminal_unserved,
            "loss_fraction": loss_fraction,
            "disconnected": disconnected,
            "indicator_class": int(indicator_class),
            "valid": True,
        })

    critical_fraction = (
        min(1.0, critical_unserved_weighted / critical_denominator)
        if critical_denominator > 1e-9 else None
    )
    valid_critical_details = [x for x in critical_details if x["valid"]]
    if not valid_critical_details:
        critical_class = None
    else:
        critical_class = max(int(x["indicator_class"]) for x in valid_critical_details)

    return {
        "total_load_loss_mw": total_unserved,
        "total_load_loss_fraction": total_fraction,
        "unserved_load_by_id_mw": unserved_by_load.tolist(),
        "critical_load_loss_mw": critical_unserved_mw if critical_ids else None,
        "critical_load_loss_fraction": critical_fraction,
        "critical_load_ids": critical_ids,
        "critical_load_details": critical_details,
        "critical_load_indicator_class": critical_class,
        "n_critical_loads_fully_lost": int(sum(
            1 for x in valid_critical_details if x["indicator_class"] == 2
        )),
        "n_critical_loads_partially_lost": int(sum(
            1 for x in valid_critical_details if x["indicator_class"] == 1
        )),
        "n_islands": int(len(components)),
        "load_loss_method": (
            "pre-contingency reference demand; disconnected loads counted at full "
            "reference MW; connected island deficits allocated proportionally; "
            "negative reference loads treated as external injections"
        ),
        "is_exact_grid2op_load_shedding_measurement": False,
    }


def classify_trip_indicator(n_additional_trips: int, termination: str = "") -> int:
    """V2-compatible line severity: 0 trips=safe, 1=warning, >=2=emergency.

    V2 terminal islanding and AC non-convergence events are also emergency.
    """
    reason = str(termination)
    if reason in TRIP_EMERGENCY_TERMINATIONS or int(n_additional_trips) >= 2:
        return 2
    return 1 if int(n_additional_trips) == 1 else 0


def classify_total_load_loss(
    fraction: float | None,
    *,
    emergency_threshold: float = TOTAL_LOAD_EMERGENCY_FRACTION,
    zero_tolerance: float = ZERO_LOSS_TOLERANCE,
) -> int | None:
    """0=safe (zero), 1=warning (0-5%), 2=emergency (>=5%)."""
    if fraction is None or not np.isfinite(fraction):
        return None
    if not 0.0 < emergency_threshold <= 1.0:
        raise ValueError("emergency_threshold must be in (0,1]")
    value = max(0.0, float(fraction))
    if value <= zero_tolerance:
        return 0
    return 1 if value < emergency_threshold else 2


def combine_indicator_classes(
    classes: list[int] | tuple[int, ...] | np.ndarray,
    valid: list[bool] | tuple[bool, ...] | np.ndarray,
) -> tuple[int, int]:
    """OR aggregation (max severity); unknown indicators remain explicitly unknown.

    Any *known* emergency is sufficient to confirm final emergency. Otherwise,
    all three indicators must be valid before safe/warning can be assigned.
    """
    cls = np.asarray(classes, dtype=int).reshape(-1)
    ok = np.asarray(valid, dtype=bool).reshape(-1)
    if cls.shape != (3,) or ok.shape != (3,):
        raise ValueError("Exactly three indicator classes/valid flags are required")
    known = cls[ok]
    if np.any(known == 2):
        return 2, 1
    if bool(ok.all()):
        return int(np.max(cls)), 1
    return -1, 0


def evaluate_risk_path(
    env,
    terminal_obs,
    reference_obs,
    failed_line_ids,
    n_additional_trips: int,
    critical_weights: dict[int, float],
    *,
    termination: str = "no_overload",
    total_load_emergency_threshold: float = TOTAL_LOAD_EMERGENCY_FRACTION,
) -> dict[str, Any]:
    """Evaluate three independent indicators and their non-compensatory OR."""
    load = estimate_unserved_load(
        env, terminal_obs, reference_obs, failed_line_ids, critical_weights
    )
    indicator_classes = np.asarray([
        classify_trip_indicator(n_additional_trips, termination),
        classify_total_load_loss(
            load["total_load_loss_fraction"],
            emergency_threshold=total_load_emergency_threshold,
        ),
        load["critical_load_indicator_class"],
    ], dtype=object)
    classes = np.asarray([
        -1 if value is None else int(value) for value in indicator_classes
    ], dtype=np.int8)
    valid = np.asarray([value is not None for value in indicator_classes], dtype=np.uint8)
    final_class, final_valid = combine_indicator_classes(classes, valid)
    load.update({
        "additional_trip_count": int(n_additional_trips),
        "termination": str(termination),
        "indicator_names": ["line_trip", "total_load_loss", "critical_load_loss"],
        "indicator_classes": classes,
        "indicator_class_valid": valid,
        "final_risk_class": int(final_class),
        "final_class_valid": int(final_valid),
    })
    return load
