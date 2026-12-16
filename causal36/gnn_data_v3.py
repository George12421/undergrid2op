"""V3 data generation: adaptive 10-round cascades and 10-step Chronics rollouts.

Controlled cascade training and raw-Chronics cascade testing are separate from
natural-Chronics temporal training/testing. This prevents labels from a manually
controlled static operating point being mixed with an unmodified time series.
"""
from __future__ import annotations

import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .cascade import build_tree_adaptive
from .common import (
    create_env, reset_env, validate_grid, create_metadata_files, load_json,
    save_json, line_adjacency, write_csv_no_header, meta_from_env, action_disconnect,
)
from .gnn_data import (
    _get_chronic_id, _obs_step, _extract_features, _add_initial_fault_feature,
    _max_episode_duration, _is_early_terminal,
)
from .gnn_data_v2 import _set_chronics_filter, _load_causal_bank
from .chronics_split import load_chronics_split
from .risk_v3 import (
    load_critical_loads, evaluate_risk_path, export_load_inventory,
    combine_indicator_classes,
)
from .sampling import controlled_injections


TARGETS = ("trip_count", "load_loss_fraction", "critical_loss_fraction")
INDICATOR_NAMES = ("line_trip", "total_load_loss", "critical_load_loss")


def _read_condition_matrix(path: Path | None, load_factors, renewable_shares):
    if path is None:
        return [
            (int(i), float(lf), float(rs))
            for i, (lf, rs) in enumerate(
                ( (lf, rs) for lf in load_factors for rs in renewable_shares )
            )
        ], None
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    # Prefer the snapshot-level joint recommendation when available. The
    # controlled data builder requires every selected condition to pass on the
    # same base snapshot, so marginal cell feasibility is not sufficient.
    joint = payload.get("joint_feasibility")
    if joint is not None:
        common = sorted(float(x) for x in joint.get("recommended_paired_renewable_shares", []))
        if not common:
            raise ValueError(
                f"No paired factorial renewable-share subset reaches the joint feasibility "
                f"threshold in {path}. Inspect joint_feasibility and either increase the "
                f"scan sample, reduce the condition matrix, or revise the threshold."
            )
    else:
        # Backward compatibility for feasibility reports generated before V3.1.
        common = sorted(float(x) for x in payload.get("common_feasible_renewable_shares", []))
    if len(common) > 3:
        # Keep a low / middle / high renewable-penetration design when many
        # levels pass feasibility at every load factor.
        indices = sorted(set([0, len(common) // 2, len(common) - 1]))
        common = [common[i] for i in indices]
    if common:
        rows = [
            {"load_factor": float(lf), "renewable_target": float(rs)}
            for lf in load_factors for rs in common
        ]
    else:
        rows = payload.get("recommended_condition_matrix") or [
            {"load_factor": r["load_factor"], "renewable_target": r["renewable_target"]}
            for r in payload.get("rows", []) if r.get("recommended")
        ]
    if not rows:
        raise ValueError(
            f"No recommended feasible conditions in {path}. "
            "Inspect condition_feasibility_v3.json and adjust the feasibility threshold."
        )
    unique = sorted({
        (float(r["load_factor"]), float(r["renewable_target"])) for r in rows
    })
    return [(i, lf, rs) for i, (lf, rs) in enumerate(unique)], payload


def _classify_path_result(risk: dict[str, Any], *, censored: bool = False):
    """Return three indicator labels/validity and final OR class."""
    classes = np.asarray(risk["indicator_classes"], dtype=np.int8).copy()
    valid = np.asarray(risk["indicator_class_valid"], dtype=np.uint8).copy()
    if censored:
        # A lower bound can confirm emergency, but cannot confirm safe/warning.
        for j in range(3):
            if classes[j] != 2:
                classes[j] = -1
                valid[j] = 0
    final_class, final_valid = combine_indicator_classes(classes, valid)
    return classes, valid, int(final_class), int(final_valid)


def _path_rank(record: dict[str, Any]):
    classes = np.asarray(record["indicator_classes"], dtype=int)
    valid = np.asarray(record["indicator_class_valid"], dtype=bool)
    known = classes[valid]
    known_final = int(known.max()) if len(known) else -1
    critical = int(classes[2]) if valid[2] else -1
    total = int(classes[1]) if valid[1] else -1
    trips = int(classes[0]) if valid[0] else -1
    critical_fraction = record["critical_loss_fraction"]
    total_fraction = record["load_loss_fraction"]
    return (
        known_final,
        critical,
        total,
        trips,
        -1.0 if critical_fraction is None else float(critical_fraction),
        -1.0 if total_fraction is None else float(total_fraction),
        int(record["trip_count"]),
    )


def _cascade_v3_label(
    env, baseline, reference_obs, fault_id: int, critical_weights: dict[int, float],
    *, max_depth: int, initial_max_leaves: int, max_leaves_ceiling: int,
    overload_threshold: float, total_load_emergency_threshold: float = 0.05,
):
    leaves, truncated, used_cap, attempts = build_tree_adaptive(
        env, baseline, int(fault_id), max_depth=max_depth,
        initial_max_leaves=initial_max_leaves,
        max_leaves_ceiling=max_leaves_ceiling,
        overload_threshold=overload_threshold,
        include_terminal_observation=True,
    )
    if not leaves:
        return None

    path_records = []
    for leaf in leaves:
        failed = [int(x) for x in leaf.get("failures", [])]
        reason = str(leaf.get("termination", "unknown"))
        candidate = leaf.get("terminal_candidate_line")
        include_terminal = (
            reason in {"candidate_would_island", "next_AC_nonconvergence"}
            and candidate is not None and int(candidate) not in failed
        )
        all_failed = list(failed)
        if include_terminal:
            all_failed.append(int(candidate))
        n_additional = max(0, len(failed) - 1) + int(include_terminal)
        terminal_obs = leaf.get("_terminal_obs", baseline.current_obs)
        risk = evaluate_risk_path(
            env, terminal_obs, reference_obs, all_failed,
            n_additional, critical_weights,
            termination=reason,
            total_load_emergency_threshold=total_load_emergency_threshold,
        )
        path_records.append({
            "trip_count": int(n_additional),
            "load_loss_fraction": risk["total_load_loss_fraction"],
            "critical_loss_fraction": risk["critical_load_loss_fraction"],
            "load_loss_mw": risk["total_load_loss_mw"],
            "critical_loss_mw": risk["critical_load_loss_mw"],
            "critical_load_details": risk["critical_load_details"],
            "indicator_classes": np.asarray(risk["indicator_classes"], dtype=np.int8),
            "indicator_class_valid": np.asarray(risk["indicator_class_valid"], dtype=np.uint8),
            "failed_lines": all_failed,
            "termination": reason,
            "leaf": leaf,
        })

    reasons = sorted({r["termination"] for r in path_records})
    depth_hit = "max_depth" in reasons
    censored = bool(truncated or depth_hit)
    # Keep one physically coherent terminal path: highest OR severity first;
    # ties prioritize critical-load loss, then total loss, then line trips.
    worst = max(path_records, key=_path_rank)
    indicator_classes, indicator_valid, risk_class, class_valid = _classify_path_result(
        {
            "indicator_classes": worst["indicator_classes"],
            "indicator_class_valid": worst["indicator_class_valid"],
        },
        censored=censored,
    )

    trip_count = int(worst["trip_count"])
    max_trip_count_over_paths = int(max(r["trip_count"] for r in path_records))
    load_loss = worst["load_loss_fraction"]
    critical_loss = worst["critical_loss_fraction"]
    valid = np.asarray([
        1,
        int(load_loss is not None),
        int(critical_loss is not None),
    ], dtype=np.uint8)
    censor = np.asarray([int(censored and bool(valid[j])) for j in range(3)], dtype=np.uint8)
    return {
        "y_targets": np.asarray([
            trip_count,
            float(load_loss) if load_loss is not None else np.nan,
            float(critical_loss) if critical_loss is not None else np.nan,
        ], dtype=np.float32),
        "y_target_valid": valid,
        "y_target_censored": censor,
        "y_indicator_classes": indicator_classes,
        "y_indicator_class_valid": indicator_valid,
        "y_risk_class": int(risk_class),
        "y_class_valid": int(class_valid),
        "n_trip_count_worst_risk_path": trip_count,
        "cascade_max_trip_count_over_paths": max_trip_count_over_paths,
        "cascade_tree_truncated": int(truncated),
        "cascade_max_depth_hit": int(depth_hit),
        "cascade_leaf_count": int(len(leaves)),
        "cascade_search_cap": int(used_cap),
        "cascade_search_attempts": json.dumps(attempts),
        "cascade_termination_reasons": ";".join(reasons),
        "cascade_worst_path_termination": worst["termination"],
        "cascade_worst_path_lines": ";".join(str(x) for x in worst["failed_lines"]),
        "cascade_worst_path_load_loss_mw": (
            float(worst["load_loss_mw"]) if worst["load_loss_mw"] is not None else np.nan
        ),
        "cascade_worst_path_critical_loss_mw": (
            float(worst["critical_loss_mw"]) if worst["critical_loss_mw"] is not None else np.nan
        ),
        "cascade_worst_path_critical_load_states": json.dumps(
            worst["critical_load_details"], ensure_ascii=False
        ),
        "cascade_censored": int(censored),
    }


def _chronics_v3_label(
    env, reference_obs, fault_id: int, critical_weights: dict[int, float],
    *, horizon: int, total_load_emergency_threshold: float = 0.05,
):
    """Apply an initial fault and retain only physically valid observations.

    Grid2Op may return a synthetic terminal observation on game over (for
    example, every line marked disconnected). Such a terminal payload is not
    interpreted as a set of real line trips or as a physical load state.
    """
    if not hasattr(env, "copy"):
        raise RuntimeError(
            "This Grid2Op version does not expose env.copy(); upgrade Grid2Op to use "
            "the V3 Chronics-horizon task."
        )
    branch = env.copy()
    try:
        initial_obs, _, done, info = branch.step(action_disconnect(branch, int(fault_id)))
        initial_status = np.asarray(reference_obs.line_status, dtype=bool)
        initial_step = _obs_step(initial_obs)
        duration = _max_episode_duration(branch)
        early_game_over = bool(done and _is_early_terminal(True, initial_step, duration))

        # If the initial action itself terminates the episode, do not trust
        # the returned terminal observation for trips, topology, or load state.
        if early_game_over:
            terminal_obs = reference_obs
            trip_events = 0
            previous_status = initial_status.copy()
            steps_observed = 0
        else:
            current_status = np.asarray(initial_obs.line_status, dtype=bool)
            initial_trip_mask = initial_status & ~current_status
            initial_trip_mask[int(fault_id)] = False
            trip_events = int(initial_trip_mask.sum())
            previous_status = current_status.copy()
            terminal_obs = initial_obs
            steps_observed = 0

        if not done:
            for _ in range(horizon):
                next_obs, _, done, info = branch.step(branch.action_space())
                next_step = _obs_step(next_obs)
                is_early_terminal = bool(
                    done and _is_early_terminal(True, next_step, _max_episode_duration(branch))
                )
                # A synthetic early-terminal observation must not contribute
                # trip events or replace the last valid physical observation.
                if is_early_terminal:
                    early_game_over = True
                    break

                next_status = np.asarray(next_obs.line_status, dtype=bool)
                new_trips = previous_status & ~next_status
                new_trips[int(fault_id)] = False
                trip_events += int(new_trips.sum())
                previous_status = next_status.copy()
                terminal_obs = next_obs
                steps_observed += 1
                if done:
                    break

        complete = steps_observed == horizon and not early_game_over
        censored = not complete
        failed_ids = np.flatnonzero(~np.asarray(terminal_obs.line_status, dtype=bool)).tolist()
        if int(fault_id) not in failed_ids:
            failed_ids.append(int(fault_id))
        termination = "chronics_early_game_over" if early_game_over else "chronics_horizon_complete"
        risk = evaluate_risk_path(
            branch, terminal_obs, reference_obs, failed_ids, trip_events,
            critical_weights, termination=termination,
            total_load_emergency_threshold=total_load_emergency_threshold,
        )
        indicator_classes, indicator_valid, risk_class, class_valid = _classify_path_result(
            risk, censored=censored
        )
        valid = np.asarray([
            1, int(risk["total_load_loss_fraction"] is not None),
            int(risk["critical_load_loss_fraction"] is not None),
        ], dtype=np.uint8)
        censor = np.asarray([int(censored and bool(valid[j])) for j in range(3)], dtype=np.uint8)
        return {
            "y_targets": np.asarray([
                trip_events,
                float(risk["total_load_loss_fraction"])
                if risk["total_load_loss_fraction"] is not None else np.nan,
                float(risk["critical_load_loss_fraction"])
                if risk["critical_load_loss_fraction"] is not None else np.nan,
            ], dtype=np.float32),
            "y_target_valid": valid,
            "y_target_censored": censor,
            "y_indicator_classes": indicator_classes,
            "y_indicator_class_valid": indicator_valid,
            "y_risk_class": int(risk_class),
            "y_class_valid": int(class_valid),
            "chronics_steps_observed": int(steps_observed),
            "chronics_horizon_complete": int(complete),
            "chronics_early_game_over": int(early_game_over),
            "chronics_trip_events": int(trip_events),
            "chronics_terminal_load_loss_mw": float(risk["total_load_loss_mw"]),
            "chronics_terminal_critical_loss_mw": (
                float(risk["critical_load_loss_mw"])
                if risk["critical_load_loss_mw"] is not None else np.nan
            ),
            "chronics_n_islands": int(risk["n_islands"]),
            "chronics_critical_load_states": json.dumps(
                risk["critical_load_details"], ensure_ascii=False
            ),
            "chronics_censored": int(censored),
        }
    finally:
        branch.close()

def _feature_observation_for_condition(task, raw_obs, baselines, condition_id):
    """Return the pre-fault observation matching the label's operating point."""
    if str(task).lower() == "cascade":
        return baselines[int(condition_id)].current_obs
    return raw_obs


def build_gnn_dataset_v3(
    outdir: Path,
    *,
    task: str,
    mode: str,
    env_name: str,
    split_file: Path,
    split: str,
    samples: int,
    episodes: int = 0,
    seed: int = 2027,
    stride: int = 4,
    faults_per_snapshot: int = 8,
    all_faults: bool = False,
    load_factors=(0.8, 1.0, 1.2),
    renewable_shares=(0.1, 0.2, 0.3),
    condition_file: Path | None = None,
    min_feasibility_ratio: float = 0.70,
    mask: float = 0.5,
    causal_topk: int = 8,
    max_depth: int = 11,
    initial_max_leaves: int = 100,
    max_leaves_ceiling: int = 3000,
    overload_threshold: float = 1.0,
    horizon: int = 10,
    critical_loads_file: Path | None = None,
    trip_reference: float = 10.0,  # deprecated compatibility argument; unused
    total_load_emergency_threshold: float = 0.05,
    max_faults: int | None = None,
    dataset_name: str | None = None,
) -> dict[str, Any]:
    """Build a V3 dataset for either ten-round cascade or ten-step Chronics task."""
    task = str(task).lower()
    mode = str(mode).lower()
    if task not in {"cascade", "chronics"}:
        raise ValueError("task must be 'cascade' or 'chronics'")
    if mode not in {"controlled", "raw"}:
        raise ValueError("mode must be 'controlled' or 'raw'")
    if task == "chronics" and mode != "raw":
        raise ValueError("The ten-step Chronics task must use mode='raw'; controlled static injections cannot be advanced as real Chronics.")
    if samples < 1 or stride < 1 or faults_per_snapshot < 1 or horizon < 1:
        raise ValueError("samples, stride, faults_per_snapshot and horizon must be positive")
    if task == "cascade" and max_depth < 2:
        raise ValueError("For ten additional cascade rounds, max_depth_including_initial_fault must be >= 11")
    if task == "cascade" and max_depth < 11:
        raise ValueError("Set max_depth=11 to represent the initial outage plus ten cascade rounds")
    if max_leaves_ceiling < initial_max_leaves:
        raise ValueError("max_leaves_ceiling must be >= initial_max_leaves")

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    split_file = Path(split_file)
    chronics_ids, split_payload = load_chronics_split(split_file, split)
    other_split_name = "test" if split == "train" else "train"
    other_chronics_ids, _ = load_chronics_split(split_file, other_split_name)
    split_id_overlap = set(chronics_ids) & set(other_chronics_ids)
    if split_id_overlap:
        raise ValueError(f"Chronics split file contains overlap: {sorted(split_id_overlap)[:10]}")
    if episodes and episodes > 0:
        chronics_ids = chronics_ids[:min(int(episodes), len(chronics_ids))]
    if not chronics_ids:
        raise ValueError(f"No Chronics IDs selected from split={split}")

    if mode == "controlled":
        conditions, condition_report = _read_condition_matrix(
            condition_file, load_factors, renewable_shares
        )
        if not conditions:
            raise ValueError("No controlled conditions selected")
    else:
        conditions = [(-1, -1.0, -1.0)]
        condition_report = None

    env = create_env(env_name)
    started = time.monotonic()
    rows_X, rows_status = [], []
    rows_targets, rows_target_valid, rows_target_censored = [], [], []
    rows_class, rows_class_valid = [], []
    rows_indicator_classes, rows_indicator_class_valid = [], []
    rows_group, rows_episode, rows_chronic = [], [], []
    rows_scenario, rows_step, rows_fault, rows_causal = [], [], [], []
    rows_condition, rows_load_factor, rows_renew_target, rows_renew_actual = [], [], [], []
    extra_meta: dict[str, list] = {
        "cascade_tree_truncated": [], "cascade_max_depth_hit": [],
        "cascade_leaf_count": [], "cascade_search_cap": [],
        "cascade_search_attempts": [], "cascade_termination_reasons": [],
        "cascade_worst_path_termination": [], "cascade_worst_path_lines": [],
        "cascade_worst_path_critical_load_states": [],
        "chronics_critical_load_states": [],
        "cascade_worst_path_load_loss_mw": [], "cascade_worst_path_critical_loss_mw": [],
        "cascade_max_trip_count_over_paths": [],
        "chronics_steps_observed": [], "chronics_horizon_complete": [],
        "chronics_early_game_over": [], "chronics_trip_events": [],
        "chronics_terminal_load_loss_mw": [], "chronics_terminal_critical_loss_mw": [],
        "chronics_n_islands": [], "cascade_censored": [], "chronics_censored": [],
    }
    skip_counts = Counter()
    per_condition = Counter()
    per_fault = Counter()
    episode_records = []
    chronic_ids_seen = set()
    rng = np.random.default_rng(seed + 73021)
    no_op = None
    current_group_id = 0
    accepted_snapshots = 0
    target_episodes = len(chronics_ids)
    if mode == "controlled" and condition_report is not None:
        print(
            f"[gnn-data-v3] using {len(conditions)} scanned feasible conditions "
            f"from {condition_file}",
            flush=True,
        )
    print(
        f"[gnn-data-v3] task={task}; mode={mode}; chronics={target_episodes}; "
        f"base_snapshots={samples}; horizon={horizon}; cascade_depth={max_depth}; "
        f"leaf_caps={initial_max_leaves}->{max_leaves_ceiling}; conditions={len(conditions)}",
        flush=True,
    )

    try:
        validate_grid(env, 36, 59)
        from .gnn_data_v2 import _set_chronics_filter, _load_causal_bank
        _set_chronics_filter(env, chronics_ids=chronics_ids)
        initial_obs = reset_env(env, seed, chronics_ids[0])
        metadata = meta_from_env(env, initial_obs)
        metadata_path = outdir / "grid_metadata.json"
        if metadata_path.exists():
            existing = load_json(metadata_path)
            for field in ("n_sub", "n_line", "line_names", "line_or_to_subid", "line_ex_to_subid"):
                if existing.get(field) != metadata.get(field):
                    raise ValueError(f"Grid metadata mismatch in {field}; refusing V3 artifact reuse")
            metadata = existing
        else:
            create_metadata_files(outdir, env, initial_obs)
        inventory_path, template_path = export_load_inventory(env, initial_obs, outdir)
        critical_path = Path(critical_loads_file) if critical_loads_file else outdir / "critical_loads.csv"
        critical_weights = load_critical_loads(critical_path, int(env.n_load))
        critical_configured = bool(critical_weights)
        if not critical_configured:
            print(
                f"[gnn-data-v3][warn] no critical loads configured in {critical_path}; "
                "critical-load indicator labels will be marked invalid; final OR class may be unknown.",
                flush=True,
            )

        causal_fault_ids, causal_bank, causal_report = _load_causal_bank(
            outdir, int(env.n_line), mask, causal_topk
        )
        eligible_topology = set(int(x) for x in metadata["valid_non_islanding_faults"])
        eligible = np.asarray(sorted(eligible_topology & set(causal_fault_ids.tolist())), dtype=np.int64)
        if max_faults is not None:
            eligible = eligible[:int(max_faults)]
        if not len(eligible):
            raise RuntimeError("No initial fault has both valid topology and a fault-specific B matrix")
        fault_to_index = {int(fid): i for i, fid in enumerate(causal_fault_ids.tolist())}
        A_phys = np.asarray(line_adjacency(metadata), dtype=np.float32)
        write_csv_no_header(outdir / "physical_line_topology.csv", A_phys)
        no_op = env.action_space()

        for episode_idx, chronic_id in enumerate(chronics_ids):
            obs = reset_env(env, seed + episode_idx, chronic_id)
            detected = _get_chronic_id(env)
            chronic_label = str(chronic_id) if chronic_id is not None else (
                str(detected) if detected is not None else f"unverified_{seed+episode_idx}"
            )
            if chronic_label in chronic_ids_seen:
                skip_counts["duplicate_chronics_id"] += 1
                continue
            chronic_ids_seen.add(chronic_label)
            group_id = current_group_id
            current_group_id += 1
            remaining = samples - accepted_snapshots
            slots = max(1, target_episodes - episode_idx)
            target_local = max(1, int(math.ceil(remaining / slots)))
            local_valid = 0
            local_attempts = 0
            max_attempts_local = max(target_local * 40, target_local + 200)
            local_start = len(rows_X)
            episode_ended = False

            while local_valid < target_local and local_attempts < max_attempts_local:
                if accepted_snapshots >= samples:
                    break
                local_attempts += 1
                current_step = _obs_step(obs)
                status = np.asarray(obs.line_status, dtype=bool)
                if not bool(status.all()):
                    skip_counts["base_state_has_disconnected_line"] += 1
                else:
                    baselines = {}
                    try:
                        chosen_faults = (
                            eligible.copy() if all_faults else np.sort(rng.choice(
                                eligible, size=min(faults_per_snapshot, len(eligible)),
                                replace=False,
                            ))
                        )
                        snapshot_actual = {}
                        paired_ok = True
                        if task == "cascade":
                            root = obs.get_simulator()
                            try:
                                for condition_id, load_factor, renew_target in conditions:
                                    injections = None
                                    if mode == "controlled":
                                        injections = controlled_injections(
                                            env, obs, load_factor, renew_target
                                        )
                                        if injections is None:
                                            paired_ok = False
                                            skip_counts["infeasible_condition_snapshot"] += 1
                                            break
                                    sim = root.predict(no_op, **(injections or {}))
                                    if not bool(getattr(sim, "converged", False)):
                                        sim.close()
                                        paired_ok = False
                                        skip_counts["condition_ac_nonconverged_snapshot"] += 1
                                        break
                                    baselines[int(condition_id)] = sim
                                    actual = (
                                        float(np.asarray(sim.current_obs.gen_p)[np.asarray(env.gen_renewable, bool)].sum())
                                        / max(float(np.maximum(sim.current_obs.load_p, 0.0).sum()), 1e-9)
                                    )
                                    snapshot_actual[int(condition_id)] = actual
                            finally:
                                root.close()
                        else:
                            paired_ok = True
                        if not paired_ok:
                            for sim in baselines.values():
                                sim.close()
                            baselines.clear()
                        else:
                            examples_before = len(rows_X)
                            for condition_id, load_factor, renew_target in conditions:
                                # Inputs must describe the same controlled/raw operating point
                                # from which the cascade labels are simulated. Previously the
                                # unmodified Chronics observation was reused for every controlled
                                # condition, causing a feature/label operating-point mismatch.
                                feature_obs = _feature_observation_for_condition(
                                    task, obs, baselines, condition_id
                                )
                                X_condition, status_condition = _extract_features(feature_obs)
                                for fault_id in chosen_faults:
                                    if task == "cascade":
                                        label = _cascade_v3_label(
                                            env, baselines[int(condition_id)], baselines[int(condition_id)].current_obs,
                                            int(fault_id), critical_weights,
                                            max_depth=max_depth,
                                            initial_max_leaves=initial_max_leaves,
                                            max_leaves_ceiling=max_leaves_ceiling,
                                            overload_threshold=overload_threshold,
                                            total_load_emergency_threshold=total_load_emergency_threshold,
                                        )
                                        if label is None:
                                            skip_counts["empty_cascade_tree"] += 1
                                            continue
                                    else:
                                        label = _chronics_v3_label(
                                            env, obs, int(fault_id), critical_weights,
                                            horizon=horizon,
                                            total_load_emergency_threshold=total_load_emergency_threshold,
                                        )
                                    X = _add_initial_fault_feature(X_condition, int(fault_id))
                                    rows_X.append(X)
                                    rows_status.append(np.asarray(status_condition, dtype=np.uint8))
                                    rows_targets.append(label["y_targets"])
                                    rows_target_valid.append(label["y_target_valid"])
                                    rows_target_censored.append(label["y_target_censored"])
                                    rows_class.append(label["y_risk_class"])
                                    rows_class_valid.append(label["y_class_valid"])
                                    rows_indicator_classes.append(label["y_indicator_classes"])
                                    rows_indicator_class_valid.append(label["y_indicator_class_valid"])
                                    rows_group.append(group_id)
                                    rows_episode.append(episode_idx)
                                    rows_chronic.append(chronic_label)
                                    rows_scenario.append(accepted_snapshots)
                                    rows_step.append(current_step)
                                    rows_fault.append(int(fault_id))
                                    rows_causal.append(fault_to_index[int(fault_id)])
                                    rows_condition.append(int(condition_id))
                                    rows_load_factor.append(float(load_factor))
                                    rows_renew_target.append(float(renew_target))
                                    if mode == "controlled" and task == "cascade":
                                        actual = snapshot_actual[int(condition_id)]
                                    else:
                                        renewable_mask = np.asarray(
                                            getattr(env, "gen_renewable", np.zeros(int(env.n_gen), bool)),
                                            dtype=bool,
                                        )
                                        actual = float(np.asarray(obs.gen_p)[renewable_mask].sum()) / max(
                                            float(np.maximum(obs.load_p, 0.0).sum()), 1e-9
                                        )
                                    rows_renew_actual.append(actual)
                                    per_condition[
                                        f"load={load_factor:g}|renew={renew_target:g}"
                                        if mode == "controlled" else "raw_chronics"
                                    ] += 1
                                    per_fault[int(fault_id)] += 1
                                    for key in extra_meta:
                                        extra_meta[key].append(label.get(key, 0))
                            for sim in baselines.values():
                                sim.close()
                            baselines.clear()
                            if len(rows_X) > examples_before:
                                local_valid += 1
                                accepted_snapshots += 1
                            else:
                                skip_counts["snapshot_without_valid_examples"] += 1
                    except Exception as exc:
                        for sim in baselines.values():
                            try:
                                sim.close()
                            except Exception:
                                pass
                        baselines.clear()
                        skip_counts["snapshot_simulation_error"] += 1
                        print(
                            f"[gnn-data-v3] skip chronic={chronic_label} step={current_step}: "
                            f"{type(exc).__name__}: {exc}",
                            flush=True,
                        )

                for _ in range(stride):
                    obs, _, done, _ = env.step(no_op)
                    if done:
                        episode_ended = True
                        break
                if local_attempts % 10 == 0:
                    print(
                        f"[gnn-data-v3] chronic={episode_idx+1}/{target_episodes} "
                        f"snapshots={accepted_snapshots}/{samples}; local={local_valid}/{target_local}; "
                        f"rows={len(rows_X)}; skipped={sum(skip_counts.values())}; "
                        f"elapsed={(time.monotonic()-started)/60:.1f} min",
                        flush=True,
                    )
                if episode_ended:
                    break

            episode_records.append({
                "episode_id": int(episode_idx), "group_id": int(group_id),
                "chronic_id": chronic_label, "valid_snapshots": int(local_valid),
                "examples": int(len(rows_X) - local_start),
                "attempted_snapshots": int(local_attempts), "episode_ended": bool(episode_ended),
            })
            print(
                f"[gnn-data-v3] completed chronic={chronic_label}; "
                f"snapshots={local_valid}/{target_local}; rows={len(rows_X)}; "
                f"elapsed={(time.monotonic()-started)/60:.1f} min",
                flush=True,
            )
            if accepted_snapshots >= samples:
                break

        if not rows_X:
            raise RuntimeError("No V3 samples generated; inspect feasibility, Chronics and cascade logs")

        X_all = np.stack(rows_X).astype(np.float32)
        target_all = np.stack(rows_targets).astype(np.float32)
        target_valid_all = np.stack(rows_target_valid).astype(np.uint8)
        target_censored_all = np.stack(rows_target_censored).astype(np.uint8)
        dataset_name = dataset_name or (
            f"gnn_{'train' if split == 'train' else 'test'}_{mode}_{task}_v3_4.npz"
        )
        dataset_path = outdir / dataset_name
        target_names = np.asarray(TARGETS, dtype=str)
        np.savez_compressed(
            dataset_path,
            X=X_all,
            line_status=np.stack(rows_status).astype(np.uint8),
            y_targets=target_all,
            y_target_valid=target_valid_all,
            y_target_censored=target_censored_all,
            y_risk_class=np.asarray(rows_class, dtype=np.int64),
            y_class_valid=np.asarray(rows_class_valid, dtype=np.uint8),
            y_indicator_classes=np.asarray(rows_indicator_classes, dtype=np.int8),
            y_indicator_class_valid=np.asarray(rows_indicator_class_valid, dtype=np.uint8),
            group_id=np.asarray(rows_group, dtype=np.int64),
            episode_id=np.asarray(rows_episode, dtype=np.int64),
            chronic_id=np.asarray(rows_chronic, dtype=str),
            scenario_id=np.asarray(rows_scenario, dtype=np.int64),
            timestamp_step=np.asarray(rows_step, dtype=np.int64),
            initial_fault=np.asarray(rows_fault, dtype=np.int64),
            causal_index=np.asarray(rows_causal, dtype=np.int64),
            condition_id=np.asarray(rows_condition, dtype=np.int64),
            load_factor=np.asarray(rows_load_factor, dtype=np.float32),
            renewable_penetration_target=np.asarray(rows_renew_target, dtype=np.float32),
            renewable_penetration_actual=np.asarray(rows_renew_actual, dtype=np.float32),
            A_phys=A_phys.astype(np.float32),
            A_causal_bank=causal_bank.astype(np.float32),
            causal_fault_ids=causal_fault_ids.astype(np.int64),
            feature_names=np.asarray([
                "P_or_MW", "Q_or_Mvar", "V_or_kV", "theta_or_deg",
                "I_margin", "initial_fault",
            ]),
            target_names=target_names,
            task=np.asarray(task),
            dataset_mode=np.asarray(mode),
            target_schema_version=np.asarray(4, dtype=np.int64),
            grouping_unit=np.asarray("whole_chronics_id"),
            critical_loads_configured=np.asarray(critical_configured, dtype=np.uint8),
            critical_loads_file=np.asarray(str(critical_path)),
            total_load_emergency_threshold=np.asarray(float(total_load_emergency_threshold), dtype=np.float32),
            critical_load_full_loss_threshold=np.asarray(0.95, dtype=np.float32),
            zero_loss_tolerance=np.asarray(1e-6, dtype=np.float32),
            cascade_max_depth_including_initial=np.asarray(int(max_depth), dtype=np.int64),
            chronics_horizon=np.asarray(int(horizon), dtype=np.int64),
            **{k: np.asarray(v) for k, v in extra_meta.items()},
        )
        class_counts = {
            str(int(k)): int(v) for k, v in zip(*np.unique(
                np.asarray(rows_class)[np.asarray(rows_class_valid, dtype=bool)],
                return_counts=True,
            ))
        }
        indicator_class_counts = {}
        indicator_class_valid_all = np.asarray(rows_indicator_class_valid, dtype=bool)
        indicator_classes_all = np.asarray(rows_indicator_classes, dtype=np.int8)
        for j, indicator_name in enumerate(INDICATOR_NAMES):
            mask_j = indicator_class_valid_all[:, j] & (indicator_classes_all[:, j] >= 0)
            indicator_class_counts[indicator_name] = {
                str(int(k)): int(v) for k, v in zip(*np.unique(
                    indicator_classes_all[mask_j, j], return_counts=True
                ))
            }
        exact_counts = (target_valid_all.astype(bool) & ~target_censored_all.astype(bool)).sum(axis=0)
        censored_counts = (target_valid_all.astype(bool) & target_censored_all.astype(bool)).sum(axis=0)
        report = {
            "schema_version": 4,
            "dataset": str(dataset_path),
            "task": task,
            "mode": mode,
            "env_name": env_name,
            "split": split,
            "split_file": str(split_file),
            "split_seed": split_payload.get("seed"),
            "n_examples": int(len(X_all)),
            "n_base_snapshots": int(accepted_snapshots),
            "n_unique_chronics": int(len(set(rows_chronic))),
            "chronics_ids": sorted(set(rows_chronic)),
            "independent_chronics_verified": bool(
                not split_id_overlap
                and set(rows_chronic).issubset(set(chronics_ids))
            ),
            "other_split": other_split_name,
            "other_split_chronics_count": int(len(other_chronics_ids)),
            "split_id_overlap_count": int(len(split_id_overlap)),
            "timestamp_step_min": int(min(rows_step)),
            "timestamp_step_max": int(max(rows_step)),
            "timestamp_step_unique_count": int(len(set(rows_step))),
            "episodes": episode_records,
            "condition_matrix": [
                {"condition_id": int(cid), "load_factor": float(lf), "renewable_target": float(rs)}
                for cid, lf, rs in conditions
            ],
            "condition_feasibility_source": str(condition_file) if condition_file else None,
            "examples_per_condition": dict(per_condition),
            "examples_per_initial_fault": {str(k): int(v) for k, v in sorted(per_fault.items())},
            "skip_counts": dict(skip_counts),
            "target_names": list(TARGETS),
            "target_valid_counts": {
                name: int(target_valid_all[:, i].sum()) for i, name in enumerate(TARGETS)
            },
            "target_exact_counts": {
                name: int(exact_counts[i]) for i, name in enumerate(TARGETS)
            },
            "target_censored_counts": {
                name: int(censored_counts[i]) for i, name in enumerate(TARGETS)
            },
            "risk_class_counts": class_counts,
            "class_valid_count": int(np.sum(rows_class_valid)),
            "critical_loads_configured": critical_configured,
            "critical_loads": {str(k): float(v) for k, v in critical_weights.items()},
            "load_inventory_file": str(inventory_path),
            "critical_load_template_file": str(template_path),
            "risk_definition": {
                "name": "three_indicator_non_compensatory_risk",
                "aggregation": "logical OR; final class is max(line_trip_class, total_load_loss_class, critical_load_loss_class)",
                "classes": {"0": "safe", "1": "warning", "2": "emergency"},
                "indicators": {
                    "line_trip": {"safe": "0 additional trips", "warning": "1 additional trip", "emergency": ">=2 additional trips or V2 emergency termination (islanding/AC non-convergence)"},
                    "total_load_loss": {"safe": "<=1e-6 of reference positive load", "warning": ">1e-6 and <5%", "emergency": ">=5%"},
                    "critical_load_loss": {"safe": "all configured critical loads supplied", "warning": "at least one partially unserved critical load", "emergency": "at least one critical load disconnected or >=95% unserved"},
                },
                "total_load_emergency_threshold": float(total_load_emergency_threshold),
                "critical_load_full_loss_threshold": 0.95,
                "zero_loss_tolerance": 1e-6,
                "indicator_class_counts": indicator_class_counts,
                "censor_rule": "for incomplete cascade search/horizon, only an observed emergency indicator is class-valid; otherwise safe/warning is unknown",
                "caveat": "Load loss is a pre-contingency-reference component active-power-balance estimate, not an exact Grid2Op load-shedding measurement. Critical loads are the configured Top-6 high-load-substation proxy set.",
            },
            "cascade_search": {
                "max_depth_including_initial": int(max_depth),
                "initial_max_leaves": int(initial_max_leaves),
                "max_leaves_ceiling": int(max_leaves_ceiling),
                "adaptive_caps": "100 -> 300 -> 900 -> 2700 -> ceiling (geometric factor 3)",
                "truncated_samples": int(np.sum(extra_meta["cascade_tree_truncated"])),
                "max_depth_censored_samples": int(np.sum(extra_meta["cascade_max_depth_hit"])),
            } if task == "cascade" else None,
            "chronics_horizon": {
                "steps": int(horizon),
                "complete_samples": int(np.sum(extra_meta["chronics_horizon_complete"])),
                "early_game_over_samples": int(np.sum(extra_meta["chronics_early_game_over"])),
                "censored_samples": int(np.sum(extra_meta["chronics_censored"])),
            } if task == "chronics" else None,
            "causal_graph": causal_report,
            "physical_graph": "59x59 shared-substation line adjacency; not Ybus-weighted",
            "input_timing": (
                "pre-initial-fault observation at the matching operating point; controlled cascade "
                "features are extracted after load/renewable injection adjustment, raw cascade and "
                "Chronics features use their unmodified pre-fault observation; append one-hot initial fault line"
            ),
            "elapsed_seconds": round(time.monotonic() - started, 2),
        }
        report_path = outdir / f"{dataset_path.stem}_report.json"
        save_json(report_path, report)
        print(
            f"[gnn-data-v3] saved {len(X_all)} samples -> {dataset_path}; "
            f"base_snapshots={accepted_snapshots}; exact={exact_counts.tolist()}; "
            f"censored={censored_counts.tolist()}; class_valid={int(np.sum(rows_class_valid))}",
            flush=True,
        )
        print(f"[gnn-data-v3] report={report_path}", flush=True)
        return report
    finally:
        env.close()
