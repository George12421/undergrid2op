#!/usr/bin/env python3
"""Paired fault/no-fault audit for V3 Chronics load-loss labels.

Run from the V3 project root after extracting this patch:
  python tools/audit_chronics_load_loss_v3.py \
    --dataset output/gnn_train_raw_chronics_v3_fixed.npz \
    --report output/gnn_train_raw_chronics_v3_fixed_report.json \
    --critical-loads output/critical_loads.csv \
    --outdir output/load_loss_audit_train

This script does NOT rewrite NPZ labels. It replays selected saved samples and
compares the faulted branch with a no-fault branch at the same Chronics time.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from causal36.common import (  # noqa: E402
    action_disconnect,
    create_env,
    reset_env,
    validate_grid,
)
from causal36.gnn_data import (  # noqa: E402
    _is_early_terminal,
    _max_episode_duration,
    _obs_step,
)
from causal36.gnn_data_v2 import _set_chronics_filter  # noqa: E402
from causal36.risk_v3 import estimate_unserved_load  # noqa: E402


def _scalar(npz: Any, key: str, default: Any = None) -> Any:
    if key not in npz.files:
        return default
    value = np.asarray(npz[key])
    if value.ndim == 0:
        return value.item()
    if value.size == 1:
        return value.reshape(-1)[0].item()
    return value


def _load_json(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_critical_weights(path: Path | None) -> dict[int, float]:
    if path is None:
        return {}
    if not path.exists():
        raise FileNotFoundError(f"critical-loads file not found: {path}")
    result: dict[int, float] = {}
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {"load_id", "is_critical", "critical_weight"}
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(f"{path} must contain columns {sorted(required)}")
        for row in reader:
            selected = str(row.get("is_critical", "0")).strip().lower() in {
                "1", "true", "yes", "y"
            }
            if selected:
                load_id = int(row["load_id"])
                weight = float(row["critical_weight"])
                if not math.isfinite(weight) or weight <= 0:
                    raise ValueError(f"critical load {load_id} has invalid weight {weight}")
                result[load_id] = weight
    return result


def _positive(values: Any) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return np.maximum(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0), 0.0)


def paired_load_loss(
    control_obs: Any,
    fault_obs: Any,
    critical_weights: dict[int, float],
) -> dict[str, Any]:
    """Estimate lost demand against a time-aligned no-fault control observation.

    For a load that is connected in the control branch but disconnected in the
    fault branch, use the control-branch P as the lost amount. For connected
    loads, use any positive reduction in observed P. This is an observation-based
    paired proxy, not an OPF-derived or universally exact load-shedding measure.
    """
    if not hasattr(control_obs, "load_p") or not hasattr(fault_obs, "load_p"):
        raise AttributeError("Both observations must expose load_p")
    control_p = _positive(control_obs.load_p)
    fault_p = _positive(fault_obs.load_p)
    if control_p.shape != fault_p.shape:
        raise ValueError("control/fault load_p arrays have different shapes")

    has_load_bus = hasattr(control_obs, "load_bus") and hasattr(fault_obs, "load_bus")
    if has_load_bus:
        control_bus = np.asarray(control_obs.load_bus, dtype=int)
        fault_bus = np.asarray(fault_obs.load_bus, dtype=int)
        if control_bus.shape != control_p.shape or fault_bus.shape != control_p.shape:
            raise ValueError("load_bus arrays do not match load_p dimensions")
        control_connected = control_bus > 0
        fault_connected = fault_bus > 0
        disconnected_by_fault = control_connected & ~fault_connected
    else:
        control_bus = np.full(control_p.shape, np.nan)
        fault_bus = np.full(fault_p.shape, np.nan)
        control_connected = np.ones(control_p.shape, dtype=bool)
        fault_connected = np.ones(fault_p.shape, dtype=bool)
        disconnected_by_fault = np.zeros(control_p.shape, dtype=bool)

    reduction = np.maximum(control_p - fault_p, 0.0)
    per_load_loss = reduction.copy()
    # A disconnected load's terminal load_p can be zero; use the matched
    # no-fault demand rather than multiplying the terminal zero by the mask.
    per_load_loss[disconnected_by_fault] = control_p[disconnected_by_fault]

    total_demand = float(control_p.sum())
    total_loss = float(per_load_loss.sum())
    total_fraction = min(1.0, total_loss / total_demand) if total_demand > 1e-9 else None

    critical_ids = sorted(int(i) for i in critical_weights)
    weighted_demand = 0.0
    weighted_loss = 0.0
    critical_loss_mw = 0.0
    valid_critical_ids = []
    for load_id in critical_ids:
        if not 0 <= load_id < len(control_p):
            continue
        weight = float(critical_weights[load_id])
        weighted_demand += weight * float(control_p[load_id])
        weighted_loss += weight * float(per_load_loss[load_id])
        critical_loss_mw += float(per_load_loss[load_id])
        valid_critical_ids.append(load_id)
    critical_fraction = (
        min(1.0, weighted_loss / weighted_demand)
        if weighted_demand > 1e-9 and valid_critical_ids else None
    )

    return {
        "paired_total_load_loss_mw": total_loss,
        "paired_total_load_loss_fraction": total_fraction,
        "paired_critical_load_loss_mw": critical_loss_mw if valid_critical_ids else None,
        "paired_critical_load_loss_fraction": critical_fraction,
        "paired_control_positive_load_mw": total_demand,
        "paired_disconnected_load_count": int(disconnected_by_fault.sum()),
        "paired_load_p_reduction_mw": float(reduction.sum()),
        "paired_load_bus_available": bool(has_load_bus),
        "per_load_loss_mw": per_load_loss,
        "control_load_p_positive": control_p,
        "fault_load_p_positive": fault_p,
        "control_load_bus": control_bus,
        "fault_load_bus": fault_bus,
        "disconnected_by_fault": disconnected_by_fault,
        "control_connected": control_connected,
        "fault_connected": fault_connected,
    }


def select_sample_indices(npz: Any, max_cases: int, seed: int = 2027) -> list[int]:
    """Select informative rows: highest trip counts, early terminals, and controls."""
    n = int(np.asarray(npz["y_targets"]).shape[0])
    trip = np.asarray(npz["chronics_trip_events"], dtype=int)
    early = np.asarray(npz["chronics_early_game_over"], dtype=int)
    complete = np.asarray(npz["chronics_horizon_complete"], dtype=int)
    rng = np.random.default_rng(seed)
    selected: list[int] = []

    def add_order(indices: np.ndarray, target_count: int) -> None:
        for idx in indices.tolist():
            idx = int(idx)
            if idx not in selected:
                selected.append(idx)
            if len(selected) >= target_count:
                return

    # Reserve room for three useful groups so the audit includes controls too.
    early_quota = max(1, max_cases // 2)
    positive_quota = max(1, int(max_cases * 0.30)) if max_cases >= 3 else 0
    early_rows = np.flatnonzero(early > 0)
    early_rows = early_rows[np.argsort(trip[early_rows])[::-1]]
    add_order(early_rows, min(max_cases, early_quota))

    if len(selected) < max_cases and positive_quota:
        positive_complete = np.flatnonzero((trip > 0) & (complete > 0))
        positive_complete = positive_complete[np.argsort(trip[positive_complete])[::-1]]
        add_order(positive_complete, min(max_cases, len(selected) + positive_quota))
    if len(selected) < max_cases:
        zero_complete = np.flatnonzero((trip == 0) & (complete > 0))
        if len(zero_complete):
            add_order(rng.permutation(zero_complete), max_cases)
    if len(selected) < max_cases:
        add_order(rng.permutation(np.arange(n)), max_cases)
    return selected[:max_cases]


def _advance_to_step(branch: Any, start_obs: Any, target_step: int) -> tuple[Any, bool, str]:
    """Advance a no-fault branch to a saved Grid2Op current_step."""
    obs = start_obs
    last_valid = obs
    while _obs_step(obs) < int(target_step):
        obs, _, done, _ = branch.step(branch.action_space())
        if done and _is_early_terminal(True, _obs_step(obs), _max_episode_duration(branch)):
            return last_valid, False, "control_branch_early_game_over_before_alignment"
        last_valid = obs
        if done and _obs_step(obs) < int(target_step):
            return last_valid, False, "control_chronics_ended_before_alignment"
    ok = _obs_step(obs) == int(target_step)
    return last_valid, ok, "ok" if ok else "control_step_overshot_target"


def replay_case(
    *,
    env_name: str,
    chronic_id: str,
    episode_id: int,
    timestamp_step: int,
    fault_id: int,
    seed: int,
    horizon: int,
    critical_weights: dict[int, float],
    saved_trip_events: int,
    saved_early_game_over: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    env = create_env(env_name)
    fault_branch = control_branch = None
    try:
        validate_grid(env, 36, 59)
        _set_chronics_filter(env, chronics_ids=[str(chronic_id)])
        base_obs = reset_env(env, int(seed) + int(episode_id), str(chronic_id))
        while _obs_step(base_obs) < int(timestamp_step):
            base_obs, _, done, _ = env.step(env.action_space())
            if done:
                raise RuntimeError(
                    f"Chronics ended before saved timestamp_step={timestamp_step}; "
                    f"current_step={_obs_step(base_obs)}"
                )
        if _obs_step(base_obs) != int(timestamp_step):
            raise RuntimeError(
                f"replay reached step {_obs_step(base_obs)}, expected {timestamp_step}"
            )

        # Clone the exact same pre-fault Chronics state into paired branches.
        fault_branch = env.copy()
        control_branch = env.copy()
        initial_obs, _, fault_done, _ = fault_branch.step(
            action_disconnect(fault_branch, int(fault_id))
        )
        initial_early = bool(
            fault_done and _is_early_terminal(
                True, _obs_step(initial_obs), _max_episode_duration(fault_branch)
            )
        )
        trip_events = 0
        previous_status = np.asarray(base_obs.line_status, dtype=bool)
        if initial_early:
            last_valid_fault_obs = base_obs
            early_game_over = True
        else:
            last_valid_fault_obs = initial_obs
            current_status = np.asarray(initial_obs.line_status, dtype=bool)
            new = previous_status & ~current_status
            new[int(fault_id)] = False
            trip_events += int(new.sum())
            previous_status = current_status.copy()
            early_game_over = False

            if not fault_done:
                for _ in range(int(horizon)):
                    next_obs, _, done, _ = fault_branch.step(fault_branch.action_space())
                    step_early = bool(
                        done and _is_early_terminal(
                            True, _obs_step(next_obs), _max_episode_duration(fault_branch)
                        )
                    )
                    if step_early:
                        early_game_over = True
                        break
                    next_status = np.asarray(next_obs.line_status, dtype=bool)
                    new = previous_status & ~next_status
                    new[int(fault_id)] = False
                    trip_events += int(new.sum())
                    previous_status = next_status.copy()
                    last_valid_fault_obs = next_obs
                    if done:
                        break

        # Match the no-fault branch to the last non-terminal fault observation.
        control_obs, aligned, alignment_note = _advance_to_step(
            control_branch, base_obs, _obs_step(last_valid_fault_obs)
        )
        failed_ids = np.flatnonzero(
            ~np.asarray(last_valid_fault_obs.line_status, dtype=bool)
        ).astype(int).tolist()
        if int(fault_id) not in failed_ids:
            failed_ids.append(int(fault_id))

        legacy = estimate_unserved_load(
            env,
            last_valid_fault_obs,
            base_obs,
            failed_ids,
            critical_weights,
        )
        paired = paired_load_loss(control_obs, last_valid_fault_obs, critical_weights)

        row = {
            "chronic_id": str(chronic_id),
            "episode_id": int(episode_id),
            "timestamp_step": int(timestamp_step),
            "initial_fault": int(fault_id),
            "saved_trip_events": int(saved_trip_events),
            "replayed_trip_events": int(trip_events),
            "trip_count_matches_saved": int(trip_events == int(saved_trip_events)),
            "saved_early_game_over": int(saved_early_game_over),
            "replayed_early_game_over": int(early_game_over),
            "last_valid_fault_step": int(_obs_step(last_valid_fault_obs)),
            "post_fault_observation_available": int(
                _obs_step(last_valid_fault_obs) > _obs_step(base_obs)
            ),
            "control_step": int(_obs_step(control_obs)),
            "control_aligned": int(aligned),
            "control_alignment_note": alignment_note,
            "faulted_n_disconnected_lines": int((~np.asarray(last_valid_fault_obs.line_status, bool)).sum()),
            "faulted_n_disconnected_loads": int(
                ((np.asarray(last_valid_fault_obs.load_bus, int) <= 0).sum())
                if hasattr(last_valid_fault_obs, "load_bus") else -1
            ),
            "legacy_proxy_total_load_loss_mw": float(legacy["total_load_loss_mw"]),
            "legacy_proxy_total_load_loss_fraction": legacy["total_load_loss_fraction"],
            "legacy_proxy_critical_load_loss_mw": legacy["critical_load_loss_mw"],
            "legacy_proxy_critical_load_loss_fraction": legacy["critical_load_loss_fraction"],
            "legacy_proxy_n_islands": int(legacy["n_islands"]),
            "paired_total_load_loss_mw": paired["paired_total_load_loss_mw"],
            "paired_total_load_loss_fraction": paired["paired_total_load_loss_fraction"],
            "paired_critical_load_loss_mw": paired["paired_critical_load_loss_mw"],
            "paired_critical_load_loss_fraction": paired["paired_critical_load_loss_fraction"],
            "paired_disconnected_load_count": paired["paired_disconnected_load_count"],
            "paired_load_p_reduction_mw": paired["paired_load_p_reduction_mw"],
            "paired_load_bus_available": int(paired["paired_load_bus_available"]),
            "legacy_zero_but_paired_positive": int(
                float(legacy["total_load_loss_mw"]) <= 1e-8
                and float(paired["paired_total_load_loss_mw"]) > 1e-6
            ),
            "critical_load_ids": ";".join(str(i) for i in sorted(critical_weights)),
        }

        detail_rows: list[dict[str, Any]] = []
        for load_id in range(len(paired["per_load_loss_mw"])):
            detail_rows.append({
                "chronic_id": str(chronic_id),
                "episode_id": int(episode_id),
                "timestamp_step": int(timestamp_step),
                "initial_fault": int(fault_id),
                "load_id": int(load_id),
                "is_critical": int(load_id in critical_weights),
                "critical_weight": float(critical_weights.get(load_id, 0.0)),
                "base_load_p_mw": float(_positive(base_obs.load_p)[load_id]),
                "control_load_p_mw": float(paired["control_load_p_positive"][load_id]),
                "fault_load_p_mw": float(paired["fault_load_p_positive"][load_id]),
                "control_load_bus": (
                    int(paired["control_load_bus"][load_id])
                    if paired["paired_load_bus_available"] else ""
                ),
                "fault_load_bus": (
                    int(paired["fault_load_bus"][load_id])
                    if paired["paired_load_bus_available"] else ""
                ),
                "disconnected_by_fault": int(paired["disconnected_by_fault"][load_id]),
                "paired_estimated_loss_mw": float(paired["per_load_loss_mw"][load_id]),
            })
        return row, detail_rows
    finally:
        for branch in (fault_branch, control_branch, env):
            if branch is not None:
                try:
                    branch.close()
                except Exception:
                    pass


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path, help="fixed B1 or B2 NPZ")
    parser.add_argument("--report", type=Path, default=None, help="matching JSON report")
    parser.add_argument("--env", default=None, help="Grid2Op environment name/path; defaults to report env_name")
    parser.add_argument("--critical-loads", type=Path, default=None, help="critical_loads.csv")
    parser.add_argument("--outdir", type=Path, default=None)
    parser.add_argument("--max-cases", type=int, default=24)
    parser.add_argument("--seed", type=int, default=None, help="reset seed; defaults to report split_seed")
    parser.add_argument("--horizon", type=int, default=None, help="defaults to NPZ chronics_horizon")
    args = parser.parse_args()

    if args.max_cases < 1:
        parser.error("--max-cases must be >= 1")
    report = _load_json(args.report)
    env_name = args.env or report.get("env_name")
    if not env_name:
        parser.error("--env is required when report does not contain env_name")
    seed = int(args.seed if args.seed is not None else report.get("split_seed", 2027))
    outdir = args.outdir or args.dataset.parent / (args.dataset.stem + "_load_loss_audit")
    outdir.mkdir(parents=True, exist_ok=True)
    critical_weights = load_critical_weights(args.critical_loads)

    npz = np.load(args.dataset, allow_pickle=True)
    horizon = int(args.horizon if args.horizon is not None else _scalar(npz, "chronics_horizon", 10))
    indices = select_sample_indices(npz, args.max_cases, seed=seed)
    print(
        f"[load-loss-audit] dataset={args.dataset}; selected={len(indices)}; "
        f"horizon={horizon}; critical_loads={len(critical_weights)}",
        flush=True,
    )

    rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for n_done, idx in enumerate(indices, start=1):
        try:
            row, details = replay_case(
                env_name=str(env_name),
                chronic_id=str(npz["chronic_id"][idx]),
                episode_id=int(npz["episode_id"][idx]),
                timestamp_step=int(npz["timestamp_step"][idx]),
                fault_id=int(npz["initial_fault"][idx]),
                seed=seed,
                horizon=horizon,
                critical_weights=critical_weights,
                saved_trip_events=int(npz["chronics_trip_events"][idx]),
                saved_early_game_over=int(npz["chronics_early_game_over"][idx]),
            )
            row["dataset_row_index"] = int(idx)
            row["saved_load_loss_fraction"] = float(npz["y_targets"][idx, 1])
            row["saved_critical_loss_fraction"] = float(npz["y_targets"][idx, 2])
            row["saved_cfcrs_score"] = float(npz["y_targets"][idx, 3])
            row["saved_target_censored"] = int(npz["y_target_censored"][idx, 1])
            rows.append(row)
            for detail in details:
                detail["dataset_row_index"] = int(idx)
                detail_rows.append(detail)
            print(
                f"[{n_done}/{len(indices)}] {row['chronic_id']} step={row['timestamp_step']} "
                f"fault={row['initial_fault']} trips={row['replayed_trip_events']} "
                f"legacy_loss={row['legacy_proxy_total_load_loss_mw']:.4f} MW "
                f"paired_loss={row['paired_total_load_loss_mw']:.4f} MW "
                f"aligned={row['control_aligned']}",
                flush=True,
            )
        except Exception as exc:
            errors.append({
                "dataset_row_index": int(idx),
                "chronic_id": str(npz["chronic_id"][idx]),
                "timestamp_step": int(npz["timestamp_step"][idx]),
                "initial_fault": int(npz["initial_fault"][idx]),
                "error": f"{type(exc).__name__}: {exc}",
            })
            print(f"[{n_done}/{len(indices)}] ERROR row={idx}: {type(exc).__name__}: {exc}", flush=True)

    sample_csv = outdir / "load_loss_audit_samples.csv"
    detail_csv = outdir / "load_loss_audit_per_load.csv"
    error_csv = outdir / "load_loss_audit_errors.csv"
    write_csv(sample_csv, rows)
    write_csv(detail_csv, detail_rows)
    write_csv(error_csv, errors)

    valid_pairs = [
        r for r in rows
        if int(r["control_aligned"]) == 1
        and int(r["trip_count_matches_saved"]) == 1
        and int(r["post_fault_observation_available"]) == 1
    ]
    paired_positive = sum(float(r["paired_total_load_loss_mw"]) > 1e-6 for r in valid_pairs)
    legacy_zero_paired_positive = sum(int(r["legacy_zero_but_paired_positive"]) for r in valid_pairs)
    trip_match = sum(int(r["trip_count_matches_saved"]) for r in rows)
    aligned = sum(int(r["control_aligned"]) for r in rows)
    summary = {
        "dataset": str(args.dataset),
        "report": str(args.report) if args.report else None,
        "env_name": str(env_name),
        "seed": seed,
        "horizon": horizon,
        "selected_cases": len(indices),
        "successful_replays": len(rows),
        "failed_replays": len(errors),
        "critical_load_count": len(critical_weights),
        "valid_paired_comparisons": len(valid_pairs),
        "paired_positive_loss_cases": int(paired_positive),
        "legacy_zero_but_paired_positive_cases": int(legacy_zero_paired_positive),
        "trip_count_matches_saved_cases": int(trip_match),
        "control_aligned_cases": int(aligned),
        "interpretation": (
            "Paired loss is an observation-based fault-vs-no-fault counterfactual proxy. "
            "Valid comparisons require control alignment, a post-fault valid observation, "
            "and replayed trip count matching the saved target. It is not an OPF-derived "
            "load-shedding label."
        ),
        "outputs": {
            "samples_csv": str(sample_csv),
            "per_load_csv": str(detail_csv),
            "errors_csv": str(error_csv),
        },
    }
    summary_path = outdir / "load_loss_audit_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n[load-loss-audit] summary")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if rows else 2


if __name__ == "__main__":
    raise SystemExit(main())
