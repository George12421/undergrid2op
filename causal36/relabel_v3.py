"""Recompute V3.4 cascade labels while preserving existing X and graph arrays.

This is a label-only replay: it does not resample Chronics snapshots, faults,
features, physical topology, or causal matrices. It replays each stored
(Chronics, timestamp, operating-condition) group and re-runs the cascade tree
for the already stored initial faults.
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .common import DEFAULT_ENV, create_env, reset_env, validate_grid
from .gnn_data import _obs_step, _extract_features, _add_initial_fault_feature
from .gnn_data_v2 import _set_chronics_filter
from .gnn_data_v3 import TARGETS, INDICATOR_NAMES, _cascade_v3_label
from .risk_v3 import load_critical_loads
from .sampling import controlled_injections


def _class_counts(values: np.ndarray, valid: np.ndarray) -> dict[str, int]:
    mask = np.asarray(valid, dtype=bool) & (np.asarray(values) >= 0)
    if not np.any(mask):
        return {}
    keys, counts = np.unique(np.asarray(values)[mask], return_counts=True)
    return {str(int(k)): int(v) for k, v in zip(keys, counts)}


def relabel_cascade_dataset(
    input_dataset: str | Path,
    output_dataset: str | Path,
    *,
    env_name: str = DEFAULT_ENV,
    critical_loads_file: str | Path,
    seed: int = 2027,
    max_depth: int = 11,
    initial_max_leaves: int = 100,
    max_leaves_ceiling: int = 3000,
    overload_threshold: float = 1.0,
    total_load_emergency_threshold: float = 0.05,
    verify_features: bool = True,
    feature_atol: float = 2e-3,
    progress_every: int = 100,
) -> dict[str, Any]:
    input_dataset = Path(input_dataset)
    output_dataset = Path(output_dataset)
    if not input_dataset.is_file():
        raise FileNotFoundError(input_dataset)
    output_dataset.parent.mkdir(parents=True, exist_ok=True)

    with np.load(input_dataset, allow_pickle=False) as z:
        data = {k: np.asarray(z[k]).copy() for k in z.files}
    required = {
        "X", "line_status", "task", "dataset_mode", "chronic_id", "episode_id",
        "timestamp_step", "condition_id", "load_factor", "renewable_penetration_target",
        "initial_fault", "A_phys", "A_causal_bank", "causal_fault_ids",
    }
    missing = required - set(data)
    if missing:
        raise ValueError(f"Input dataset missing required arrays: {sorted(missing)}")
    if str(data["task"].item()) != "cascade":
        raise ValueError("v3-relabel-cascade only accepts task='cascade' datasets")
    mode = str(data["dataset_mode"].item())
    if mode not in {"controlled", "raw"}:
        raise ValueError(f"Unsupported cascade dataset mode: {mode}")

    n = len(data["X"])
    if data["X"].shape[1:] != (59, 6):
        raise ValueError(f"Expected X shape [N,59,6], got {data['X'].shape}")
    chronic_ids = np.asarray(data["chronic_id"]).astype(str)
    episode_ids = np.asarray(data["episode_id"], dtype=int)
    steps = np.asarray(data["timestamp_step"], dtype=int)
    conditions = np.asarray(data["condition_id"], dtype=int)
    load_factors = np.asarray(data["load_factor"], dtype=float)
    renew_targets = np.asarray(data["renewable_penetration_target"], dtype=float)
    faults = np.asarray(data["initial_fault"], dtype=int)

    # Stable grouping: one baseline simulator per stored snapshot-condition,
    # then reuse it for all stored initial faults at that operating point.
    grouped: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for i in range(n):
        grouped[(int(episode_ids[i]), int(steps[i]), int(conditions[i]))].append(i)
    by_episode: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
    for key in grouped:
        by_episode[key[0]].append(key)
    for episode in by_episode:
        by_episode[episode].sort(key=lambda x: (x[1], x[2]))

    y_targets = np.full((n, 3), np.nan, dtype=np.float32)
    y_target_valid = np.zeros((n, 3), dtype=np.uint8)
    y_target_censored = np.zeros((n, 3), dtype=np.uint8)
    y_indicator_classes = np.full((n, 3), -1, dtype=np.int8)
    y_indicator_class_valid = np.zeros((n, 3), dtype=np.uint8)
    y_risk_class = np.full(n, -1, dtype=np.int64)
    y_class_valid = np.zeros(n, dtype=np.uint8)

    meta_keys = [
        "cascade_tree_truncated", "cascade_max_depth_hit", "cascade_leaf_count",
        "cascade_search_cap", "cascade_search_attempts", "cascade_termination_reasons",
        "cascade_worst_path_termination", "cascade_worst_path_lines",
        "cascade_worst_path_load_loss_mw", "cascade_worst_path_critical_loss_mw",
        "cascade_worst_path_critical_load_states", "cascade_max_trip_count_over_paths",
        "cascade_censored",
    ]
    meta = {k: np.zeros(n, dtype=np.int64) for k in meta_keys}
    for k in ("cascade_search_attempts", "cascade_termination_reasons",
              "cascade_worst_path_termination", "cascade_worst_path_lines",
              "cascade_worst_path_critical_load_states"):
        meta[k] = np.full(n, "", dtype="U4096")

    env = create_env(env_name)
    started = time.monotonic()
    completed = 0
    feature_max_abs_diff = 0.0
    errors: list[dict[str, Any]] = []
    try:
        validate_grid(env, 36, 59)
        critical_weights = load_critical_loads(critical_loads_file, int(env.n_load))
        if not critical_weights:
            raise ValueError("No critical loads configured; the three-indicator OR class cannot be fully evaluated")
        all_chronics = sorted(set(chronic_ids.tolist()))
        _set_chronics_filter(env, chronics_ids=all_chronics)
        no_op = env.action_space()

        for episode_id in sorted(by_episode):
            episode_rows = [idx for key in by_episode[episode_id] for idx in grouped[key]]
            episode_chronics = sorted(set(chronic_ids[episode_rows].tolist()))
            if len(episode_chronics) != 1:
                raise ValueError(
                    f"episode_id={episode_id} maps to multiple Chronics IDs: {episode_chronics}"
                )
            chronic_id = episode_chronics[0]
            obs = reset_env(env, int(seed) + int(episode_id), chronic_id)
            if not bool(np.asarray(obs.line_status, dtype=bool).all()):
                raise RuntimeError(
                    f"Replayed base state begins with disconnected lines: {chronic_id}, "
                    f"episode_id={episode_id}"
                )

            for _, target_step, condition_id in by_episode[episode_id]:
                current_step = _obs_step(obs)
                while current_step < target_step:
                    obs, _, done, _ = env.step(no_op)
                    if done:
                        raise RuntimeError(
                            f"Chronics ended before stored timestamp: {chronic_id} step={target_step}"
                        )
                    current_step = _obs_step(obs)
                if current_step != target_step:
                    raise RuntimeError(
                        f"Cannot align stored timestamp for {chronic_id}: "
                        f"stored={target_step}, replay={current_step}"
                    )

                indices = grouped[(int(episode_id), int(target_step), int(condition_id))]
                representative = indices[0]
                if mode == "controlled":
                    lf = float(load_factors[representative])
                    rs = float(renew_targets[representative])
                    injections = controlled_injections(env, obs, lf, rs)
                    if injections is None:
                        raise RuntimeError(
                            f"Stored controlled condition is no longer feasible: "
                            f"{chronic_id} step={target_step} load={lf} renew={rs}"
                        )
                else:
                    injections = None

                root = obs.get_simulator()
                try:
                    baseline = root.predict(no_op, **(injections or {}))
                finally:
                    root.close()
                try:
                    if not bool(getattr(baseline, "converged", False)):
                        raise RuntimeError(
                            f"Replayed baseline AC non-convergent: {chronic_id} "
                            f"step={target_step} condition={condition_id}"
                        )
                    feature_obs = baseline.current_obs
                    X_condition, status_condition = _extract_features(feature_obs)
                    for idx in indices:
                        fault_id = int(faults[idx])
                        if verify_features:
                            x_check = _add_initial_fault_feature(X_condition, fault_id)
                            diff = float(np.max(np.abs(x_check - data["X"][idx])))
                            feature_max_abs_diff = max(feature_max_abs_diff, diff)
                            if diff > feature_atol:
                                raise RuntimeError(
                                    f"Feature replay mismatch at sample={idx}: max_abs_diff={diff:.6g}. "
                                    "Check the original data-generation seed, Grid2Op version, "
                                    "environment path and source code before accepting relabelled data."
                                )
                            if not np.array_equal(
                                np.asarray(status_condition, dtype=np.uint8),
                                np.asarray(data["line_status"][idx], dtype=np.uint8),
                            ):
                                raise RuntimeError(f"line_status replay mismatch at sample={idx}")

                        label = _cascade_v3_label(
                            env, baseline, baseline.current_obs, fault_id, critical_weights,
                            max_depth=int(max_depth),
                            initial_max_leaves=int(initial_max_leaves),
                            max_leaves_ceiling=int(max_leaves_ceiling),
                            overload_threshold=float(overload_threshold),
                            total_load_emergency_threshold=float(total_load_emergency_threshold),
                        )
                        if label is None:
                            raise RuntimeError(f"Empty cascade tree at sample={idx}")
                        y_targets[idx] = label["y_targets"]
                        y_target_valid[idx] = label["y_target_valid"]
                        y_target_censored[idx] = label["y_target_censored"]
                        y_indicator_classes[idx] = label["y_indicator_classes"]
                        y_indicator_class_valid[idx] = label["y_indicator_class_valid"]
                        y_risk_class[idx] = label["y_risk_class"]
                        y_class_valid[idx] = label["y_class_valid"]
                        for key in meta_keys:
                            value = label.get(key, "" if meta[key].dtype.kind in "US" else 0)
                            if meta[key].dtype.kind in "US":
                                meta[key][idx] = str(value)
                            else:
                                meta[key][idx] = value
                        completed += 1
                        if progress_every > 0 and completed % progress_every == 0:
                            elapsed = time.monotonic() - started
                            print(
                                f"[v3-relabel] {completed}/{n} samples; "
                                f"elapsed={elapsed/60:.1f} min; "
                                f"feature_max_abs_diff={feature_max_abs_diff:.6g}",
                                flush=True,
                            )
                finally:
                    baseline.close()

        if completed != n:
            raise RuntimeError(f"Only relabelled {completed}/{n} samples")
    except Exception as exc:
        errors.append({"type": type(exc).__name__, "message": str(exc)})
        raise
    finally:
        env.close()

    updated = dict(data)
    updated.update({
        "y_targets": y_targets,
        "y_target_valid": y_target_valid,
        "y_target_censored": y_target_censored,
        "y_indicator_classes": y_indicator_classes,
        "y_indicator_class_valid": y_indicator_class_valid,
        "y_risk_class": y_risk_class,
        "y_class_valid": y_class_valid,
        "target_names": np.asarray(TARGETS, dtype=str),
        "target_schema_version": np.asarray(4, dtype=np.int64),
        "total_load_emergency_threshold": np.asarray(total_load_emergency_threshold, dtype=np.float32),
        "critical_load_full_loss_threshold": np.asarray(0.95, dtype=np.float32),
        "zero_loss_tolerance": np.asarray(1e-6, dtype=np.float32),
    })
    updated.pop("risk_weights", None)
    updated.pop("trip_reference", None)
    updated.update(meta)
    np.savez_compressed(output_dataset, **updated)

    final_counts = _class_counts(y_risk_class, y_class_valid)
    indicator_counts = {
        INDICATOR_NAMES[j]: _class_counts(y_indicator_classes[:, j], y_indicator_class_valid[:, j])
        for j in range(3)
    }
    exact_counts = (y_target_valid.astype(bool) & ~y_target_censored.astype(bool)).sum(axis=0)
    censored_counts = (y_target_valid.astype(bool) & y_target_censored.astype(bool)).sum(axis=0)
    summary = {
        "schema_version": 4,
        "risk_schema": "three_indicator_non_compensatory_v1",
        "source_dataset": str(input_dataset),
        "dataset": str(output_dataset),
        "task": "cascade",
        "mode": mode,
        "n_examples": int(n),
        "n_relabelled": int(completed),
        "feature_and_graph_arrays_preserved": True,
        "feature_verification_enabled": bool(verify_features),
        "feature_max_abs_diff": float(feature_max_abs_diff) if verify_features else None,
        "target_names": list(TARGETS),
        "target_valid_counts": {name: int(y_target_valid[:, j].sum()) for j, name in enumerate(TARGETS)},
        "target_exact_counts": {name: int(exact_counts[j]) for j, name in enumerate(TARGETS)},
        "target_censored_counts": {name: int(censored_counts[j]) for j, name in enumerate(TARGETS)},
        "risk_class_counts": final_counts,
        "indicator_class_counts": indicator_counts,
        "class_valid_count": int(y_class_valid.sum()),
        "critical_loads": {str(k): float(v) for k, v in critical_weights.items()},
        "risk_definition": {
            "name": "three_indicator_non_compensatory_risk",
            "aggregation": "logical OR; final class=max(indicator classes)",
            "line_trip": "0 additional trips=safe; 1=warning; >=2 or V2 islanding/AC non-convergence termination=emergency",
            "total_load_loss": "<=1e-6=safe; >1e-6 and <5%=warning; >=5%=emergency",
            "critical_load_loss": "all configured loads supplied=safe; any partial loss=warning; any one disconnected or >=95% unserved=emergency",
            "censor_rule": "on incomplete tree, only an observed emergency indicator is class-valid; otherwise safe/warning is unknown",
            "load_loss_method": "pre-contingency reference demand plus component active-power-balance estimate; not an exact Grid2Op load-shedding measurement",
        },
        "cascade_search": {
            "max_depth_including_initial": int(max_depth),
            "initial_max_leaves": int(initial_max_leaves),
            "max_leaves_ceiling": int(max_leaves_ceiling),
            "overload_threshold_rho": float(overload_threshold),
            "truncated_samples": int(np.sum(meta["cascade_tree_truncated"])),
            "max_depth_censored_samples": int(np.sum(meta["cascade_max_depth_hit"])),
        },
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "errors": errors,
    }
    input_report_path = input_dataset.with_name(f"{input_dataset.stem}_report.json")
    if input_report_path.is_file():
        original_report = json.loads(input_report_path.read_text(encoding="utf-8"))
        original_report.update(summary)
        original_report["source_report"] = str(input_report_path)
        original_report["schema_version"] = 4
        summary = original_report
    report_path = output_dataset.with_name(f"{output_dataset.stem}_report.json")
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
