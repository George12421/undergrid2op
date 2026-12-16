"""Build a line-level GNN dataset from Grid2Op chronological rollouts.

The ``samples`` argument is the target number of *successfully collected base
snapshots*, not the number of attempts. For strict evaluation, snapshots are
grouped by the underlying chronics ID, so one chronics trajectory cannot leak
across train/validation/test partitions.

The model input is the pre-contingency grid observation plus a one-hot feature
marking the selected initial-fault line. This avoids using post-fault/Game-Over
observations as predictive input.

Targets count DISTINCT additional lines (excluding the initial-fault line) that
transition from connected to disconnected during the initial fault action and
at least once in the next ``horizon`` Grid2Op steps. The count is uncapped.
If the initial fault immediately terminates the simulation, the pre-fault state
and explicit fault marker remain the input; the event is classified as emergency
but is excluded from full-horizon regression loss/metrics.
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from .common import (
    create_env, reset_env, validate_grid, create_metadata_files, load_json,
    read_square_matrix, save_json, line_adjacency, action_disconnect, meta_from_env,
    write_csv_no_header,
)

FEATURE_NAMES = ["P_or_MW", "Q_or_Mvar", "V_or_kV", "theta_or_deg", "I_margin", "initial_fault"]


def _obs_step(obs) -> int:
    value = getattr(obs, "current_step", 0)
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _max_episode_duration(env) -> int | None:
    """Best-effort duration lookup across common Grid2Op versions."""
    candidates = [
        env,
        getattr(env, "chronics_handler", None),
        getattr(getattr(env, "chronics_handler", None), "real_data", None),
    ]
    for owner in candidates:
        if owner is None:
            continue
        for name in ("max_episode_duration", "max_timestep"):
            value = getattr(owner, name, None)
            try:
                value = value() if callable(value) else value
                if value is not None and int(value) > 0:
                    return int(value)
            except Exception:
                continue
    return None


def _get_chronic_id(env) -> str | None:
    """Return the active chronics identifier if exposed by this Grid2Op version."""
    handler = getattr(env, "chronics_handler", None)
    candidates = [
        handler,
        getattr(handler, "real_data", None) if handler is not None else None,
    ]
    for owner in candidates:
        if owner is None:
            continue
        for name in ("get_id", "get_current_id", "current_id", "current_id_str", "id"):
            try:
                value = getattr(owner, name, None)
                value = value() if callable(value) else value
            except Exception:
                continue
            if isinstance(value, (str, int, np.integer)):
                text = str(value).strip()
                if text and text.lower() not in {"none", "unknown"}:
                    return text
    return None


def _extract_features(obs) -> tuple[np.ndarray, np.ndarray]:
    """Return X[line, 5] and a separate line_status bit vector."""
    status = np.asarray(obs.line_status, dtype=bool)
    p = np.asarray(obs.p_or, dtype=np.float64)
    q = np.asarray(obs.q_or, dtype=np.float64)
    v = np.asarray(obs.v_or, dtype=np.float64)
    if not hasattr(obs, "theta_or"):
        raise AttributeError(
            "This Grid2Op Observation has no theta_or attribute; check your Grid2Op version."
        )
    theta = np.asarray(obs.theta_or, dtype=np.float64)
    rho = np.asarray(obs.rho, dtype=np.float64)
    arrays = [p, q, v, theta, rho, status.astype(np.float64)]
    if any(a.ndim != 1 or len(a) != len(status) for a in arrays):
        raise ValueError("Grid2Op observation attributes do not match n_line")

    margin = 1.0 - rho
    margin[~status] = 0.0
    X = np.column_stack([p, q, v, theta, margin])
    # Disconnected-line electrical values are undefined/uninformative.
    X[~status, :] = np.nan_to_num(X[~status, :], nan=0.0, posinf=0.0, neginf=0.0)
    X[~status, :4] = 0.0
    if not np.isfinite(X).all():
        raise ValueError("Non-finite features on a connected line")
    return X.astype(np.float32), status.astype(np.uint8)


def _add_initial_fault_feature(X_base: np.ndarray, fault_id: int) -> np.ndarray:
    """Append a one-hot marker for the initial-fault line to pre-fault features."""
    X_base = np.asarray(X_base, dtype=np.float32)
    if X_base.ndim != 2:
        raise ValueError("X_base must have shape [n_line, n_features]")
    if fault_id < 0 or fault_id >= X_base.shape[0]:
        raise ValueError(f"initial fault line index {fault_id} is outside [0, {X_base.shape[0]})")
    marker = np.zeros((X_base.shape[0], 1), dtype=np.float32)
    marker[fault_id, 0] = 1.0
    return np.concatenate([X_base, marker], axis=1)


def _update_failed_line_mask(
    ever_failed: np.ndarray, previous_status: np.ndarray, next_status: np.ndarray
) -> np.ndarray:
    """Mark each line that first transitions connected -> disconnected."""
    ever_failed |= np.asarray(previous_status, bool) & ~np.asarray(next_status, bool)
    return ever_failed


def _aggregate_causal_graph(outdir: Path, n_line: int, mask: float,
                            topk: int = 8) -> tuple[np.ndarray, dict[str, Any]]:
    folder = outdir / "causal_results_csv" / f"mask_{mask:g}"
    files = sorted(folder.glob("causal_B_anomaly_F*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No causal matrices found under {folder}. Run `fit --masks {mask:g}` first."
        )
    mats = []
    skipped = []
    for path in files:
        try:
            mats.append(read_square_matrix(path, n_line))
        except (ValueError, OSError) as exc:
            skipped.append({"file": path.name, "reason": str(exc)})
    if not mats:
        raise RuntimeError(f"No valid causal matrices in {folder}")
    A = np.mean(np.stack(mats, axis=0), axis=0)
    np.fill_diagonal(A, 0.0)
    keep_topk = max(1, min(int(topk), n_line - 1))
    for i in range(n_line):
        row = A[i].copy()
        row[i] = 0.0
        keep = np.argsort(np.abs(row))[-keep_topk:]
        keep_mask = np.zeros(n_line, dtype=bool)
        keep_mask[keep] = True
        keep_mask[i] = False
        A[i, ~keep_mask] = 0.0
    np.savetxt(outdir / f"gnn_causal_adjacency_mask_{mask:g}.csv", A,
               delimiter=",", fmt="%.11g")
    report = {
        "mask": float(mask), "source_folder": str(folder),
        "valid_B_matrices": len(mats), "skipped_B_matrices": skipped,
        "topk_per_target_line": keep_topk,
        "aggregation": "mean signed B across initial-fault-specific matrices; retain top-k absolute incoming coefficients per target line",
        "orientation": "A_causal[i,j] means j -> i; B[i,j] means line j causes line i",
        "nonzero_directed_edges": int(np.count_nonzero(A)),
        "mean_abs_weight_nonzero": float(np.mean(np.abs(A[A != 0]))) if np.any(A != 0) else 0.0,
    }
    return A.astype(np.float32), report


def _is_early_terminal(done: bool, current_step: int, max_duration: int | None) -> bool:
    if not done:
        return False
    if max_duration is None:
        return True
    return current_step < max_duration - 1


def build_gnn_dataset(
    outdir: Path, *, env_name: str, expected_sub: int = 36,
    expected_line: int = 59, samples: int = 300, seed: int = 2026,
    chronic_id: str | None = None, stride: int = 4,
    faults_per_snapshot: int = 8, horizon: int = 10,
    mask: float = 0.5, causal_topk: int = 8,
    group_block_size: int = 100, episodes: int = 20,
) -> dict[str, Any]:
    """Collect ``samples`` valid base snapshots across independent chronics.

    ``group_block_size`` is retained for CLI/API backward compatibility, but
    grouping is now by whole chronics ID rather than time blocks. If a fixed
    ``chronic_id`` is supplied, only one chronics group is collected; that data
    is useful for debugging but is insufficient for a strict grouped split.
    """
    if samples < 1 or stride < 1 or faults_per_snapshot < 1 or horizon < 1:
        raise ValueError("samples, stride, faults_per_snapshot and horizon must be positive")
    if episodes < 1:
        raise ValueError("episodes must be positive")
    if group_block_size < 1:
        raise ValueError("group_block_size must be positive")

    outdir.mkdir(parents=True, exist_ok=True)
    env = create_env(env_name)
    started = time.monotonic()

    rows_X: list[np.ndarray] = []
    rows_status: list[np.ndarray] = []
    y_failures: list[int] = []
    y_classes: list[int] = []
    group_ids: list[int] = []
    episode_ids: list[int] = []
    scenario_ids: list[int] = []
    fault_ids_saved: list[int] = []
    chronic_ids_saved: list[str] = []
    timestamp_steps: list[int] = []
    steps_observed_all: list[int] = []
    regression_valid_all: list[int] = []
    terminal_flags: list[int] = []
    skip_counts: dict[str, int] = {}
    per_fault: dict[int, int] = {}
    episode_records: list[dict[str, Any]] = []
    meta = None

    def skipped(reason: str, amount: int = 1):
        skip_counts[reason] = skip_counts.get(reason, 0) + amount

    try:
        validate_grid(env, expected_sub, expected_line)
        initial_obs = reset_env(env, seed, chronic_id)
        current_meta = meta_from_env(env, initial_obs)
        metadata_path = outdir / "grid_metadata.json"
        if metadata_path.exists():
            existing_meta = load_json(metadata_path)
            for field in ("n_sub", "n_line", "line_names",
                          "line_or_to_subid", "line_ex_to_subid"):
                if existing_meta.get(field) != current_meta.get(field):
                    raise ValueError(
                        f"Grid metadata mismatch for {field}. The B matrices were likely "
                        "generated for a different environment or line order; do not reuse them."
                    )
            meta = existing_meta
            if not (outdir / "physical_line_topology.csv").exists():
                write_csv_no_header(outdir / "physical_line_topology.csv",
                                    line_adjacency(current_meta))
        else:
            # The environment has already been reset above; use that observation.
            meta = create_metadata_files(outdir, env, initial_obs)

        n_line = int(env.n_line)
        eligible = np.asarray(meta["valid_non_islanding_faults"], dtype=int)
        if eligible.size == 0:
            raise RuntimeError("No eligible non-islanding initial faults")
        A_phys = np.asarray(
            read_square_matrix(outdir / "physical_line_topology.csv", n_line),
            dtype=np.float32,
        )
        A_causal, causal_report = _aggregate_causal_graph(outdir, n_line, mask, causal_topk)

        target_episodes = 1 if chronic_id is not None else int(episodes)
        if chronic_id is not None and episodes > 1:
            print(
                "[gnn-data] WARNING: --chronic-id fixes one chronics trajectory; "
                "collecting one group only. This dataset is for debugging, not a "
                "strict independent-chronics train/validation/test experiment.",
                flush=True,
            )
        rng = np.random.default_rng(seed + 91009)
        chronic_to_group: dict[str, int] = {}
        duplicate_resets = 0
        reset_attempt = 0
        max_reset_attempts = max(100, target_episodes * 20)
        chronic_id_api_seen = False

        print(
            f"[gnn-data] env={env_name}; target_valid_snapshots={samples}; "
            f"episodes/chronics={target_episodes}; faults/snapshot={faults_per_snapshot}; "
            f"horizon={horizon}; mask={mask:g}",
            flush=True,
        )

        while len(episode_records) < target_episodes and (
            sum(int(ep["valid_snapshots"]) for ep in episode_records) < samples
        ):
            if reset_attempt >= max_reset_attempts:
                print(
                    f"[gnn-data] stopping after {reset_attempt} reset attempts; "
                    "could not find enough distinct chronics IDs.",
                    flush=True,
                )
                break

            obs = reset_env(env, seed + reset_attempt, chronic_id)
            detected_id = str(chronic_id) if chronic_id is not None else _get_chronic_id(env)
            if detected_id is not None:
                chronic_id_api_seen = chronic_id_api_seen or chronic_id is None
                chronic_label = detected_id
                if chronic_label in chronic_to_group:
                    duplicate_resets += 1
                    reset_attempt += 1
                    if duplicate_resets % 10 == 0:
                        print(
                            f"[gnn-data] found {duplicate_resets} duplicate chronics selections; "
                            f"retrying for a new ID ({len(chronic_to_group)}/{target_episodes} unique so far)",
                            flush=True,
                        )
                    continue
            else:
                # We can still run the code, but cannot verify that these episodes
                # use distinct underlying chronics. The report will say so.
                chronic_label = f"unverified_episode_seed_{seed + reset_attempt}"

            group_id = len(chronic_to_group)
            chronic_to_group[chronic_label] = group_id
            episode_id = len(episode_records)
            max_duration = _max_episode_duration(env)
            remaining = samples - sum(int(ep["valid_snapshots"]) for ep in episode_records)
            remaining_episode_slots = max(1, target_episodes - len(episode_records))
            target_local = int(math.ceil(remaining / remaining_episode_slots))
            max_attempts_episode = max(target_local * 20, target_local + 100)
            local_valid = 0
            local_attempts = 0
            local_start_rows = len(rows_X)
            ended_episode = False

            while local_valid < target_local and local_attempts < max_attempts_episode:
                if sum(int(ep["valid_snapshots"]) for ep in episode_records) + local_valid >= samples:
                    break
                local_attempts += 1
                current_step = _obs_step(obs)
                status_base = np.asarray(obs.line_status, dtype=bool)

                if not bool(status_base.all()):
                    skipped("base_state_has_disconnected_line")
                elif max_duration is not None and current_step + horizon + 2 >= max_duration:
                    skipped("near_chronic_end")
                else:
                    before_rows = len(rows_X)
                    # IMPORTANT: extract predictors from the state BEFORE the initial
                    # outage is applied. The chosen fault line is supplied separately
                    # as a one-hot node feature, so the model knows the contingency.
                    X_base, status_base_u8 = _extract_features(obs)
                    status_base = np.asarray(status_base_u8, dtype=bool)
                    chosen = np.sort(rng.choice(
                        eligible, size=min(faults_per_snapshot, len(eligible)), replace=False
                    ))
                    snapshot_id = sum(int(ep["valid_snapshots"]) for ep in episode_records) + local_valid
                    for fault_id in chosen:
                        branch = None
                        try:
                            if not hasattr(env, "copy"):
                                raise RuntimeError(
                                    "This Grid2Op version does not expose env.copy(); "
                                    "upgrade Grid2Op or use an environment version with cloning."
                                )
                            branch = env.copy()
                            X = _add_initial_fault_feature(X_base, int(fault_id))
                            # line_status is also kept separately and is the PRE-fault status.
                            status = status_base_u8.copy()

                            branch_obs, _, done, _ = branch.step(
                                action_disconnect(branch, int(fault_id))
                            )
                            failed_lines = np.zeros(n_line, dtype=bool)
                            # Include any secondary line trips caused during the initial
                            # fault action, but never count the initial-fault line itself.
                            status_after_fault = np.asarray(branch_obs.line_status, bool)
                            failed_lines = _update_failed_line_mask(
                                failed_lines, status_base, status_after_fault
                            )
                            failed_lines[int(fault_id)] = False

                            terminal_emergency = int(_is_early_terminal(
                                bool(done), _obs_step(branch_obs), max_duration
                            ))
                            censored = bool(done and not terminal_emergency)
                            steps_observed = 0
                            previous_status = status_after_fault.copy()

                            if not done:
                                for _ in range(horizon):
                                    next_obs, _, done, _ = branch.step(branch.action_space())
                                    next_status = np.asarray(next_obs.line_status, bool)
                                    failed_lines = _update_failed_line_mask(
                                        failed_lines, previous_status, next_status
                                    )
                                    # The faulted line is the intervention, not a propagated failure.
                                    failed_lines[int(fault_id)] = False
                                    previous_status = next_status.copy()
                                    steps_observed += 1
                                    if done:
                                        early = _is_early_terminal(
                                            True, _obs_step(next_obs), max_duration
                                        )
                                        if early:
                                            terminal_emergency = 1
                                        elif steps_observed < horizon:
                                            # Natural chronics end before the full horizon:
                                            # do not label a truncated rollout as complete.
                                            censored = True
                                        break

                            if censored:
                                skipped("censored_horizon")
                                continue

                            failures = int(np.count_nonzero(failed_lines))
                            # Regression requires a complete H-step post-contingency rollout
                            # and no early Game Over. Immediate-terminal outcomes remain
                            # classification samples with pre-fault inputs, not post-fault inputs.
                            regression_valid = int(
                                steps_observed == horizon and not terminal_emergency
                            )
                            y_class = (
                                2 if terminal_emergency or failures >= 2
                                else 1 if failures == 1
                                else 0
                            )
                            rows_X.append(X)
                            rows_status.append(status)
                            y_failures.append(failures)  # uncapped; initial fault excluded
                            y_classes.append(y_class)
                            group_ids.append(group_id)
                            episode_ids.append(episode_id)
                            scenario_ids.append(snapshot_id)
                            fault_ids_saved.append(int(fault_id))
                            chronic_ids_saved.append(chronic_label)
                            timestamp_steps.append(current_step)
                            steps_observed_all.append(steps_observed)
                            regression_valid_all.append(regression_valid)
                            terminal_flags.append(terminal_emergency)
                            per_fault[int(fault_id)] = per_fault.get(int(fault_id), 0) + 1
                        except Exception as exc:
                            skipped("rollout_error")
                            print(
                                f"[gnn-data] skip episode={episode_id} step={current_step} "
                                f"fault={fault_id}: {type(exc).__name__}: {exc}",
                                flush=True,
                            )
                        finally:
                            if branch is not None:
                                try:
                                    branch.close()
                                except Exception:
                                    pass

                    if len(rows_X) > before_rows:
                        local_valid += 1

                # Advance the base chronics state. Invalid states are skipped rather
                # than consuming the requested successful-snapshot quota.
                ended_episode = False
                for _ in range(stride):
                    obs, _, done, _ = env.step(env.action_space())
                    if done:
                        ended_episode = True
                        break
                if local_attempts % 20 == 0:
                    print(
                        f"[gnn-data] episode={episode_id + 1}/{target_episodes} "
                        f"attempts={local_attempts}/{max_attempts_episode}; "
                        f"valid_snapshots={local_valid}/{target_local}; "
                        f"total_examples={len(rows_X)}; "
                        f"skipped={sum(skip_counts.values())}; "
                        f"elapsed={(time.monotonic()-started)/60:.1f} min",
                        flush=True,
                    )
                if ended_episode:
                    break

            valid_rows = len(rows_X) - local_start_rows
            episode_records.append({
                "episode_id": int(episode_id),
                "group_id": int(group_id),
                "chronic_id": chronic_label,
                "chronic_id_verified": bool(detected_id is not None),
                "valid_snapshots": int(local_valid),
                "examples": int(valid_rows),
                "attempted_snapshots": int(local_attempts),
                "episode_ended": bool(ended_episode),
                "max_episode_duration": max_duration,
            })
            reset_attempt += 1
            print(
                f"[gnn-data] episode={episode_id + 1}/{target_episodes} "
                f"chronic={chronic_label}; valid_snapshots={local_valid}/{target_local}; "
                f"total_valid={sum(int(ep['valid_snapshots']) for ep in episode_records)}/{samples}; "
                f"examples={len(rows_X)}; skipped={sum(skip_counts.values())}; "
                f"elapsed={(time.monotonic()-started)/60:.1f} min",
                flush=True,
            )

        if not rows_X:
            raise RuntimeError(
                "No GNN examples were collected. Check the environment path, chronics "
                "availability, valid faults, and Grid2Op step() errors printed above."
            )

        X_all = np.stack(rows_X).astype(np.float32)
        status_all = np.stack(rows_status).astype(np.uint8)
        y_all = np.asarray(y_failures, dtype=np.int64)
        cls_all = np.asarray(y_classes, dtype=np.int64)
        groups_all = np.asarray(group_ids, dtype=np.int64)
        episodes_all = np.asarray(episode_ids, dtype=np.int64)
        scenarios_all = np.asarray(scenario_ids, dtype=np.int64)
        faults_all = np.asarray(fault_ids_saved, dtype=np.int64)
        chronic_ids_all = np.asarray(chronic_ids_saved, dtype=str)
        timestamp_steps_all = np.asarray(timestamp_steps, dtype=np.int64)
        steps_observed_arr = np.asarray(steps_observed_all, dtype=np.int64)
        regression_valid_arr = np.asarray(regression_valid_all, dtype=np.uint8)
        terminal_all = np.asarray(terminal_flags, dtype=np.uint8)

        dataset_path = outdir / "gnn_dataset.npz"
        np.savez_compressed(
            dataset_path, X=X_all, line_status=status_all, y_failures=y_all,
            y_class=cls_all, group_id=groups_all, episode_id=episodes_all,
            scenario_id=scenarios_all, initial_fault=faults_all,
            chronic_id=chronic_ids_all, timestamp_step=timestamp_steps_all,
            steps_observed=steps_observed_arr, y_reg_valid=regression_valid_arr,
            terminal_emergency=terminal_all, A_phys=A_phys, A_causal=A_causal,
            feature_names=np.asarray(FEATURE_NAMES),
            target_definition=np.asarray(
                f"number of distinct lines other than the initial-fault line transitioning "
                f"connected->disconnected during the initial fault action and next {horizon} "
                "Grid2Op steps; no cap; inputs are pre-fault features plus a one-hot "
                "initial_fault marker; regression_valid=0 for early-terminal or incomplete-horizon samples"
            ),
            grouping_unit=np.asarray("whole_chronics_id_or_episode_fallback"),
            chronics_ids_verified=np.asarray(bool(chronic_id_api_seen and chronic_id is None)),
        )

        class_counts = {str(k): int(v) for k, v in zip(*np.unique(cls_all, return_counts=True))}
        failure_histogram = {str(k): int(v) for k, v in zip(*np.unique(y_all, return_counts=True))}
        group_class_support = {}
        for group in np.unique(groups_all):
            mask_group = groups_all == group
            group_class_support[str(int(group))] = {
                "chronic_id": str(chronic_ids_all[np.flatnonzero(mask_group)[0]]),
                "n_examples": int(mask_group.sum()),
                "class_counts": {
                    str(k): int(v) for k, v in zip(
                        *np.unique(cls_all[mask_group], return_counts=True)
                    )
                },
            }

        independent_verified = bool(chronic_id_api_seen and chronic_id is None)
        warnings = []
        if len(episode_records) < target_episodes:
            warnings.append(
                f"Collected {len(episode_records)} unique episode/group(s), fewer than requested {target_episodes}."
            )
        valid_snapshot_total = sum(int(ep["valid_snapshots"]) for ep in episode_records)
        if valid_snapshot_total < samples:
            warnings.append(
                f"Collected {valid_snapshot_total} valid base snapshots, below requested target {samples}."
            )
        if not independent_verified:
            warnings.append(
                "Underlying distinct chronics IDs could not be fully verified (or a fixed chronic_id was used); "
                "do not claim independent-chronics generalization without checking the IDs."
            )
        report = {
            "dataset": str(dataset_path), "env_name": env_name,
            "n_sub": int(env.n_sub), "n_line": n_line,
            "n_examples": int(len(rows_X)), "n_requested_snapshots": int(samples),
            "n_completed_snapshots": int(valid_snapshot_total),
            "n_requested_episodes": int(target_episodes),
            "n_completed_episodes": int(len(episode_records)),
            "n_unique_groups": int(len(np.unique(groups_all))),
            "n_unique_chronic_labels": int(len(set(chronic_ids_saved))),
            "n_unique_chronics_ids": (
                int(len(set(chronic_ids_saved)))
                if (chronic_id_api_seen or chronic_id is not None) else None
            ),
            "independent_chronics_verified": independent_verified,
            "episodes": episode_records,
            "faults_per_snapshot": int(faults_per_snapshot),
            "horizon_grid2op_steps": int(horizon),
            "target_definition": (
                "number of distinct lines other than the initial-fault line transitioning "
                "connected->disconnected during the initial fault action and next horizon Grid2Op steps; "
                "not capped; input is the pre-fault state plus one-hot initial_fault; "
                "early-terminal samples are excluded from regression loss/metrics"
            ),
            "feature_names": FEATURE_NAMES,
            "input_timing": "pre-initial-fault observation; initial fault line encoded as one-hot node feature; line_status is also pre-fault",
            "label_timing": "secondary disconnections during initial fault action plus the next horizon idle Grid2Op steps",
            "feature_shape_per_example": list(X_all.shape[1:]),
            "status_shape_per_example": list(status_all.shape[1:]),
            "risk_classes": {
                "0": "safe: 0 other lines disconnected after the initial-fault intervention",
                "1": "warning: exactly 1 other line disconnected after the initial-fault intervention",
                "2": "emergency: >=2 other lines disconnected or the initial fault/rollout causes early Game Over",
            },
            "risk_class_counts": class_counts,
            "failure_count_histogram": failure_histogram,
            "regression_valid_count": int(regression_valid_arr.sum()),
            "regression_invalid_count": int((regression_valid_arr == 0).sum()),
            "grouping_unit": "whole chronics ID; fallback to reset episode only if the API does not expose IDs",
            "group_block_size_legacy_ignored": int(group_block_size),
            "mask": float(mask), "causal_graph": causal_report,
            "group_class_support": group_class_support,
            "skip_counts": skip_counts,
            "examples_per_initial_fault": {str(k): v for k, v in sorted(per_fault.items())},
            "warnings": warnings,
            "warning": (
                "Inputs are taken BEFORE applying the initial fault; the initial-fault line is encoded as a one-hot node feature. "
                "Labels count distinct other lines disconnected during the fault action and subsequent horizon. "
                "Early Game Over remains a classification outcome but is excluded from regression loss/metrics."
            ),
            "elapsed_seconds": round(time.monotonic() - started, 2),
        }
        save_json(outdir / "gnn_dataset_report.json", report)
        print(f"[gnn-data] Saved {len(rows_X):,} examples to {dataset_path}", flush=True)
        print(
            f"[gnn-data] valid_snapshots={valid_snapshot_total}/{samples}; "
            f"groups={len(np.unique(groups_all))}; classes={class_counts}; "
            f"regression_valid={int(regression_valid_arr.sum())}/{len(rows_X)}",
            flush=True,
        )
        if warnings:
            for warning in warnings:
                print(f"[gnn-data] WARNING: {warning}", flush=True)
        print(f"[gnn-data] report={outdir / 'gnn_dataset_report.json'}", flush=True)
        return report
    finally:
        env.close()
