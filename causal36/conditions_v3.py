"""V3 feasibility scan for controlled load x renewable condition matrices.

In addition to marginal cell feasibility, this version records snapshot-level
feasibility so that a paired factorial matrix can be selected without assuming
that independently feasible cells are jointly feasible on the same snapshots.
"""
from __future__ import annotations

import csv
import itertools
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from .common import create_env, reset_env, validate_grid
from .gnn_data_v2 import _set_chronics_filter
from .chronics_split import load_chronics_split
from .sampling import controlled_injections


def _ratio_record(successes: int, attempted: int, threshold: float) -> dict[str, Any]:
    ratio = float(successes / attempted) if attempted else 0.0
    return {
        "attempted": int(attempted),
        "feasible": int(successes),
        "ratio": ratio,
        "meets_threshold": bool(attempted > 0 and ratio >= threshold),
    }


def summarize_joint_feasibility(
    conditions,
    snapshot_records,
    load_factors,
    renewable_shares,
    threshold: float,
) -> dict[str, Any]:
    """Summarize same-snapshot feasibility for complete paired factorial subsets.

    A condition is feasible for a snapshot only if its injection adjustment and
    AC power-flow simulation both succeed. A paired matrix is feasible only if
    every selected (load_factor, renewable_share) cell succeeds on that same
    snapshot.
    """
    conditions = [(float(lf), float(rs)) for lf, rs in conditions]
    load_factors = [float(x) for x in load_factors]
    renewable_shares = sorted(float(x) for x in renewable_shares)
    attempted = len(snapshot_records)

    def count_for(selected_conditions):
        selected_conditions = [(float(lf), float(rs)) for lf, rs in selected_conditions]
        successes = 0
        for record in snapshot_records:
            status = record["feasible"]
            if all(bool(status.get(pair, False)) for pair in selected_conditions):
                successes += 1
        return successes

    all_record = _ratio_record(count_for(conditions), attempted, threshold)

    by_load_factor = {}
    for lf in load_factors:
        subset = [(lf, rs) for rs in renewable_shares]
        by_load_factor[f"{lf:g}"] = _ratio_record(
            count_for(subset), attempted, threshold
        )

    by_renewable_share = {}
    for rs in renewable_shares:
        subset = [(lf, rs) for lf in load_factors]
        by_renewable_share[f"{rs:g}"] = _ratio_record(
            count_for(subset), attempted, threshold
        )

    candidates = []
    for n_shares in range(len(renewable_shares), 0, -1):
        for subset_shares in itertools.combinations(renewable_shares, n_shares):
            subset_conditions = [
                (lf, rs) for lf in load_factors for rs in subset_shares
            ]
            result = _ratio_record(
                count_for(subset_conditions), attempted, threshold
            )
            candidates.append({
                "renewable_shares": [float(x) for x in subset_shares],
                "n_conditions": len(subset_conditions),
                **result,
            })

    passing = [item for item in candidates if item["meets_threshold"]]
    # Prefer the largest factorial matrix; among equal-size subsets, prefer the
    # subset with the highest same-snapshot retention ratio. The full candidate
    # table is retained so the choice is auditable rather than hidden.
    passing.sort(key=lambda item: (
        -len(item["renewable_shares"]), -item["ratio"], item["renewable_shares"]
    ))
    recommended_shares = passing[0]["renewable_shares"] if passing else []
    recommended_matrix = [
        {"load_factor": float(lf), "renewable_target": float(rs)}
        for lf in load_factors for rs in recommended_shares
    ]

    return {
        "attempted_snapshots": int(attempted),
        "threshold": float(threshold),
        "all_requested_conditions": all_record,
        "by_load_factor_all_renewable_levels": by_load_factor,
        "by_renewable_share_all_load_factors": by_renewable_share,
        "paired_factorial_candidates": candidates,
        "recommended_paired_renewable_shares": [float(x) for x in recommended_shares],
        "recommended_paired_condition_matrix": recommended_matrix,
        "recommendation_rule": (
            "Among renewable-share subsets whose complete load_factor x renewable_share "
            "matrix reaches the joint same-snapshot AC-feasibility threshold, select the "
            "subset with the most renewable levels; break ties by the highest joint ratio."
        ),
    }


def _condition_column(load_factor: float, renewable_share: float) -> str:
    def safe(value: float) -> str:
        return f"{value:g}".replace("-", "m").replace(".", "p")
    return f"lf_{safe(load_factor)}_res_{safe(renewable_share)}_feasible"


def scan_condition_feasibility(
    outdir: Path,
    *,
    env_name: str,
    split_file: Path,
    split: str = "train",
    load_factors=(0.8, 1.0, 1.2),
    renewable_shares=(0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5),
    max_chronics: int = 30,
    snapshots_per_chronics: int = 3,
    stride: int = 4,
    seed: int = 2027,
    min_feasibility_ratio: float = 0.70,
) -> dict[str, Any]:
    """Scan marginal and joint feasibility on identical Chronics snapshots."""
    if split not in {"train", "test"}:
        raise ValueError("split must be train or test")
    if max_chronics < 1 or snapshots_per_chronics < 1 or stride < 1:
        raise ValueError("max_chronics, snapshots_per_chronics and stride must be positive")
    if not 0 < min_feasibility_ratio <= 1:
        raise ValueError("min_feasibility_ratio must be in (0,1]")
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    split_file = Path(split_file)
    ids, split_payload = load_chronics_split(split_file, split)
    rng = np.random.default_rng(seed)
    selected_ids = list(ids)
    rng.shuffle(selected_ids)
    selected_ids = selected_ids[:min(max_chronics, len(selected_ids))]
    conditions = [(float(lf), float(rs)) for lf in load_factors for rs in renewable_shares]
    counts = {
        pair: {"attempted": 0, "injection_feasible": 0, "ac_converged": 0,
              "ac_nonconverged": 0, "invalid_base_topology": 0, "errors": 0}
        for pair in conditions
    }
    snapshot_records = []
    error_examples = []
    started = time.monotonic()
    env = create_env(env_name)
    try:
        validate_grid(env, 36, 59)
        _set_chronics_filter(env, chronics_ids=selected_ids)
        no_op = env.action_space()
        total_snapshots = 0
        for ci, chronic_id in enumerate(selected_ids):
            obs = reset_env(env, seed + ci, chronic_id)
            for si in range(snapshots_per_chronics):
                snapshot_ok = {pair: False for pair in conditions}
                lines_connected = bool(np.asarray(obs.line_status, dtype=bool).all())
                if not lines_connected:
                    for pair in conditions:
                        counts[pair]["attempted"] += 1
                        counts[pair]["invalid_base_topology"] += 1
                else:
                    root = obs.get_simulator()
                    try:
                        for pair in conditions:
                            lf, rs = pair
                            counts[pair]["attempted"] += 1
                            try:
                                injections = controlled_injections(env, obs, lf, rs)
                                if injections is None:
                                    continue
                                counts[pair]["injection_feasible"] += 1
                                sim = root.predict(no_op, **injections)
                                try:
                                    if bool(getattr(sim, "converged", False)):
                                        counts[pair]["ac_converged"] += 1
                                        snapshot_ok[pair] = True
                                    else:
                                        counts[pair]["ac_nonconverged"] += 1
                                finally:
                                    sim.close()
                            except Exception as exc:
                                counts[pair]["errors"] += 1
                                if len(error_examples) < 30:
                                    error_examples.append({
                                        "chronics_id": str(chronic_id),
                                        "snapshot_index": int(si),
                                        "load_factor": float(lf),
                                        "renewable_target": float(rs),
                                        "exception_type": type(exc).__name__,
                                        "message": str(exc)[:500],
                                    })
                    finally:
                        root.close()

                snapshot_records.append({
                    "chronics_id": str(chronic_id),
                    "snapshot_index": int(si),
                    "lines_connected": bool(lines_connected),
                    "feasible": snapshot_ok,
                })
                total_snapshots += 1
                for _ in range(stride):
                    obs, _, done, _ = env.step(no_op)
                    if done:
                        break
                if done:
                    break
            print(
                f"[v3-condition-scan] Chronics {ci+1}/{len(selected_ids)} "
                f"{chronic_id}; snapshots={total_snapshots}; "
                f"elapsed={(time.monotonic()-started)/60:.1f} min",
                flush=True,
            )
    finally:
        env.close()

    rows = []
    for lf, rs in conditions:
        item = counts[(lf, rs)]
        attempted = max(item["attempted"], 1)
        feasible_ratio = item["ac_converged"] / attempted
        injection_ratio = item["injection_feasible"] / attempted
        rows.append({
            "load_factor": lf,
            "renewable_target": rs,
            **item,
            "injection_feasibility_ratio": injection_ratio,
            "ac_convergence_ratio": feasible_ratio,
            "recommended": bool(feasible_ratio >= min_feasibility_ratio),
        })

    # Preserve the marginal common-share field for compatibility and reporting.
    common_shares = []
    for rs in renewable_shares:
        matching = [r for r in rows if np.isclose(r["renewable_target"], float(rs))]
        if len(matching) == len(load_factors) and all(
            r["ac_convergence_ratio"] >= min_feasibility_ratio for r in matching
        ):
            common_shares.append(float(rs))

    joint = summarize_joint_feasibility(
        conditions, snapshot_records, load_factors, renewable_shares,
        min_feasibility_ratio,
    )
    snapshot_csv = outdir / "condition_snapshot_feasibility_v3.csv"
    snapshot_fields = [
        "chronics_id", "snapshot_index", "lines_connected", "all_requested_conditions_feasible"
    ] + [_condition_column(lf, rs) for lf, rs in conditions]
    with snapshot_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=snapshot_fields)
        writer.writeheader()
        for record in snapshot_records:
            feasible = record["feasible"]
            row = {
                "chronics_id": record["chronics_id"],
                "snapshot_index": record["snapshot_index"],
                "lines_connected": int(record["lines_connected"]),
                "all_requested_conditions_feasible": int(all(feasible.values())),
            }
            for lf, rs in conditions:
                row[_condition_column(lf, rs)] = int(feasible[(lf, rs)])
            writer.writerow(row)

    payload = {
        "schema_version": 2,
        "env_name": env_name,
        "split_file": str(split_file),
        "split": split,
        "split_seed": split_payload.get("seed"),
        "n_chronics_scanned": len(selected_ids),
        "chronics_ids_scanned": selected_ids,
        "snapshots_per_chronics_requested": snapshots_per_chronics,
        "n_snapshots_scanned": total_snapshots,
        "load_factors": [float(x) for x in load_factors],
        "renewable_shares_scanned": [float(x) for x in renewable_shares],
        "minimum_ac_feasibility_ratio": float(min_feasibility_ratio),
        "common_feasible_renewable_shares": common_shares,
        "joint_feasibility": joint,
        "recommended_condition_matrix": joint["recommended_paired_condition_matrix"],
        "error_examples": error_examples,
        "snapshot_feasibility_csv": str(snapshot_csv),
        "rows": rows,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "interpretation": (
            "Marginal cell feasibility counts each condition independently. Joint feasibility "
            "requires every selected condition to pass injection feasibility and AC convergence "
            "on the same sampled Chronics snapshot. Controlled paired dataset generation keeps "
            "a snapshot only when every selected condition succeeds."
        ),
    }
    json_path = outdir / "condition_feasibility_v3.json"
    csv_path = outdir / "condition_feasibility_v3.csv"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    joint_all = joint["all_requested_conditions"]
    print(
        f"[v3-condition-scan] finished: snapshots={total_snapshots}, "
        f"marginal recommended cells={sum(r['recommended'] for r in rows)}/{len(rows)}, "
        f"joint all-condition={joint_all['feasible']}/{joint_all['attempted']} "
        f"({joint_all['ratio']:.3%}), "
        f"recommended paired RES shares={joint['recommended_paired_renewable_shares']}",
        flush=True,
    )
    print(f"[v3-condition-scan] report={json_path}", flush=True)
    print(f"[v3-condition-scan] snapshot detail={snapshot_csv}", flush=True)
    return payload
