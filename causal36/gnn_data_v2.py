"""Version-2 GNN data collection.

Training mode: controlled load-factor x renewable-penetration factorial design.
Test mode: untouched Grid2Op Chronics observations.
Both modes use the same quasi-static AC cascade-tree labelling implementation
from ``cascade.py`` so train/test targets have identical definitions.

The causal graph is NOT averaged across contingencies. Each sample selects the
B matrix estimated for its own zero-based initial-fault line ID.
"""
from __future__ import annotations

import itertools
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .cascade import build_tree
from .common import (
    create_env, reset_env, validate_grid, create_metadata_files, load_json,
    read_square_matrix, save_json, line_adjacency, write_csv_no_header, meta_from_env,
)
from .gnn_data import (
    _get_chronic_id, _obs_step, _extract_features, _add_initial_fault_feature,
)
from .sampling import controlled_injections


EMERGENCY_TERMINATIONS = {
    "initial_AC_nonconvergence",
    "AC_nonconvergence",
    "next_AC_nonconvergence",
    "candidate_would_island",
}


def _chronics_folder_name(path_or_id: Any) -> str:
    """Extract a Chronics folder name from a Grid2Op subpath on any OS.

    Grid2Op's Multifolder filter receives full paths (``Multifolder.subpaths``),
    whereas our split JSON stores folder names such as ``Scenario_april_001``.
    """
    value = str(path_or_id).strip().replace("\\", "/").rstrip("/")
    return value.rsplit("/", 1)[-1]


def _set_chronics_filter(
    env, pattern: str | None = None, chronics_ids: list[str] | None = None
) -> None:
    """Restrict Grid2Op to either a regex or an exact, precomputed ID list.

    Exact IDs are compared with the basename of Grid2Op's full Chronics paths.
    """
    if pattern and chronics_ids is not None:
        raise ValueError("Use either chronics_pattern or chronics_ids, not both")
    if not pattern and chronics_ids is None:
        return
    handler = getattr(env, "chronics_handler", None)
    real_data = getattr(handler, "real_data", None) if handler is not None else None
    if real_data is None or not hasattr(real_data, "set_filter"):
        raise RuntimeError(
            "当前 Grid2Op 版本未提供 chronics_handler.real_data.set_filter，"
            "无法按 Chronics ID 隔离训练/测试场景。"
        )
    if chronics_ids is not None:
        allowed = frozenset(str(x) for x in chronics_ids)
        if not allowed:
            raise ValueError("chronics_ids cannot be empty")

        # Fail early with a useful message if the split file and environment
        # do not refer to the same Chronics directory.
        subpaths = getattr(real_data, "subpaths", None)
        if subpaths is not None:
            available = {_chronics_folder_name(x) for x in subpaths}
            missing = sorted(allowed - available)
            if missing:
                raise ValueError(
                    f"{len(missing)} requested Chronics IDs from the split file "
                    f"were not found in the Grid2Op environment. Examples: {missing[:8]}. "
                    "Please check --env and chronics_split.json."
                )

        # IMPORTANT: Grid2Op passes full paths (e.g. D:/.../chronics/Scenario_*)
        # to set_filter, not just the final folder names.
        real_data.set_filter(
            lambda chronics_path: _chronics_folder_name(chronics_path) in allowed
        )
    else:
        regex = re.compile(pattern)
        # Regex mode intentionally keeps matching the full path, consistent
        # with Grid2Op's documented Multifolder.set_filter API.
        real_data.set_filter(
            lambda chronics_path: regex.match(str(chronics_path)) is not None
        )
    if hasattr(real_data, "reset"):
        real_data.reset()


def _load_causal_bank(outdir: Path, n_line: int, mask: float,
                      topk: int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    folder = outdir / "causal_results_csv" / f"mask_{mask:g}"
    paths = sorted(folder.glob("causal_B_anomaly_F*.csv"))
    matrices: dict[int, np.ndarray] = {}
    skipped = []
    for path in paths:
        match = re.search(r"_F(\d+)$", path.stem)
        if match is None:
            skipped.append({"file": path.name, "reason": "cannot parse initial-fault line ID"})
            continue
        fault_id = int(match.group(1))
        try:
            B = read_square_matrix(path, n_line).astype(np.float32)
            np.fill_diagonal(B, 0.0)
            k = max(1, min(int(topk), n_line - 1))
            # B[target, source]: retain the strongest incoming causal parents
            # separately for every target line and every initial-fault matrix.
            for target in range(n_line):
                row = B[target].copy()
                row[target] = 0.0
                keep = np.argsort(np.abs(row))[-k:]
                keep_mask = np.zeros(n_line, dtype=bool)
                keep_mask[keep] = True
                keep_mask[target] = False
                B[target, ~keep_mask] = 0.0
            matrices[fault_id] = B
        except (ValueError, OSError) as exc:
            skipped.append({"file": path.name, "reason": str(exc)})

    if not matrices:
        raise FileNotFoundError(
            f"No valid fault-specific causal B matrices found in {folder}. Run fit first."
        )
    fault_ids = np.asarray(sorted(matrices), dtype=np.int64)
    bank = np.stack([matrices[int(k)] for k in fault_ids], axis=0).astype(np.float32)
    report = {
        "source_folder": str(folder),
        "causal_fault_ids_zero_based": fault_ids.tolist(),
        "n_fault_specific_matrices": int(len(fault_ids)),
        "skipped_files": skipped,
        "aggregation": "none; each sample uses the B matrix whose F#### suffix matches its initial-fault line ID",
        "topk_per_target_line": int(topk),
        "orientation": "A_causal[target, source]; B[i,j] means line j -> line i",
    }
    return fault_ids, bank, report


def _cascade_label(env, baseline, fault_id: int, *, max_depth: int,
                   max_leaves: int, overload_threshold: float):
    leaves, truncated = build_tree(
        env, baseline, int(fault_id), max_depth=max_depth,
        max_leaves=max_leaves, overload_threshold=overload_threshold,
    )
    if not leaves:
        return None
    if truncated:
        return {"skip": "cascade_tree_truncated"}

    # Count a terminal overloaded line when it is the event that ends the
    # cascade branch.  ``build_tree`` deliberately stops before disconnecting
    # an islanding candidate, while a non-convergent candidate has already
    # been disconnected in the simulator.  Both are terminal outage events
    # and must not silently disappear from the cascade-size target.
    path_counts: list[int] = []
    pre_terminal_counts: list[int] = []
    terminal_candidate_lines: set[int] = set()
    for leaf in leaves:
        failed = tuple(int(x) for x in leaf.get("failures", []))
        pre_terminal = max(0, len(failed) - 1)
        reason = str(leaf.get("termination", "unknown"))
        terminal_line = leaf.get("terminal_candidate_line")
        include_terminal_event = (
            reason in {"candidate_would_island", "next_AC_nonconvergence"}
            and terminal_line is not None
            and int(terminal_line) not in failed
        )
        if include_terminal_event:
            terminal_candidate_lines.add(int(terminal_line))
        pre_terminal_counts.append(pre_terminal)
        path_counts.append(pre_terminal + int(include_terminal_event))

    best_path_index = int(np.argmax(path_counts)) if path_counts else 0
    max_extra = int(path_counts[best_path_index]) if path_counts else 0
    max_pre_terminal = int(pre_terminal_counts[best_path_index]) if pre_terminal_counts else 0
    reasons = sorted({str(leaf.get("termination", "unknown")) for leaf in leaves})
    emergency = int(any(reason in EMERGENCY_TERMINATIONS for reason in reasons))
    max_depth_hit = int("max_depth" in reasons)
    y_class = 2 if emergency or max_extra >= 2 else 1 if max_extra == 1 else 0
    # Islanding/non-convergence now have an explicit terminal-event count.
    # Only max-depth termination remains right-censored (a lower bound).
    regression_valid = int(not max_depth_hit)
    return {
        "y_failures": max_extra,
        "y_failures_pre_terminal": max_pre_terminal,
        "y_class": y_class,
        "y_reg_valid": regression_valid,
        "y_reg_censored": max_depth_hit,
        "terminal_emergency": emergency,
        "max_depth_hit": max_depth_hit,
        "terminal_trigger_lines": sorted(terminal_candidate_lines),
        "cascade_truncated": 0,
        "cascade_leaf_count": len(leaves),
        "cascade_max_depth_including_initial_fault": max(
            (
                len(leaf.get("failures", []))
                + int(
                    str(leaf.get("termination", ""))
                    in {"candidate_would_island", "next_AC_nonconvergence"}
                    and leaf.get("terminal_candidate_line") is not None
                )
                for leaf in leaves
            ),
            default=1,
        ),
        "termination_reasons": reasons,
    }


def build_gnn_dataset_v2(
    outdir: Path, *, mode: str, env_name: str, expected_sub: int = 36,
    expected_line: int = 59, samples: int = 100, seed: int = 2026,
    chronic_id: str | None = None, chronics_pattern: str | None = None,
    chronics_ids: list[str] | None = None, split_name: str | None = None,
    split_file: str | None = None,
    stride: int = 4, episodes: int | None = 20, faults_per_snapshot: int = 8,
    all_faults: bool = False, load_factors: tuple[float, ...] = (0.8, 1.0, 1.2),
    renewable_shares: tuple[float, ...] = (0.1, 0.3, 0.5),
    mask: float = 0.5, causal_topk: int = 8, max_depth: int = 8,
    max_leaves: int = 100, overload_threshold: float = 1.0,
    dataset_name: str | None = None, max_faults: int | None = None,
) -> dict[str, Any]:
    """Collect controlled training or untouched raw-Chronics testing data.

    ``samples`` counts base chronological snapshots. In controlled mode every
    accepted snapshot is crossed with all requested load/RES combinations.
    Faults are sampled once per snapshot and reused across all combinations,
    making the comparisons paired.
    """
    mode = str(mode).lower()
    if mode not in {"controlled", "raw"}:
        raise ValueError("mode must be 'controlled' or 'raw'")
    if samples < 1 or stride < 1 or max_depth < 2 or max_leaves < 1:
        raise ValueError("samples/stride/max_leaves must be positive and max_depth >= 2")
    if episodes is not None and int(episodes) < 0:
        raise ValueError("episodes must be non-negative; 0 means all IDs when an explicit split is used")
    if chronic_id is not None and chronics_ids is not None:
        raise ValueError("Use either one chronic_id or a chronics_ids split, not both")
    if mode == "controlled":
        if not load_factors or not renewable_shares:
            raise ValueError("controlled mode requires non-empty load_factors and renewable_shares")
        if any(float(x) <= 0 for x in load_factors):
            raise ValueError("all load factors must be positive")
        if any(not 0 <= float(x) <= 1 for x in renewable_shares):
            raise ValueError("renewable shares must be in [0,1]")
        conditions = [
            (int(i), float(lf), float(rs))
            for i, (lf, rs) in enumerate(itertools.product(load_factors, renewable_shares))
        ]
        if len(set((lf, rs) for _, lf, rs in conditions)) != len(conditions):
            raise ValueError("duplicate load-factor / renewable-share combinations")
    else:
        conditions = [(-1, -1.0, -1.0)]

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    dataset_name = dataset_name or (
        "gnn_train_controlled.npz" if mode == "controlled" else "gnn_test_raw.npz"
    )
    dataset_path = outdir / dataset_name
    env = create_env(env_name)
    started = time.monotonic()

    rows_X: list[np.ndarray] = []
    rows_status: list[np.ndarray] = []
    y_failures: list[int] = []
    y_failures_pre_terminal: list[int] = []
    y_classes: list[int] = []
    reg_valid: list[int] = []
    reg_censored: list[int] = []
    terminal_flags: list[int] = []
    max_depth_flags: list[int] = []
    group_ids: list[int] = []
    episode_ids: list[int] = []
    chronic_ids: list[str] = []
    scenario_ids: list[int] = []
    timestamp_steps: list[int] = []
    fault_ids_saved: list[int] = []
    causal_indices: list[int] = []
    condition_ids: list[int] = []
    load_factors_saved: list[float] = []
    renewable_targets_saved: list[float] = []
    renewable_actual_saved: list[float] = []
    leaf_counts: list[int] = []
    cascade_depths: list[int] = []
    termination_reasons_saved: list[str] = []
    terminal_trigger_lines_saved: list[str] = []
    skip_counts: dict[str, int] = {}
    episode_records: list[dict[str, Any]] = []
    per_fault: dict[int, int] = {}
    per_condition: dict[str, int] = {}

    def skip(reason: str, amount: int = 1):
        skip_counts[reason] = skip_counts.get(reason, 0) + amount

    try:
        validate_grid(env, expected_sub, expected_line)
        _set_chronics_filter(env, chronics_pattern, chronics_ids)
        # Use a known ID for metadata initialization when an exact split is supplied.
        metadata_chronic_id = (
            str(chronics_ids[0]) if chronics_ids is not None
            else chronic_id
        )
        initial_obs = reset_env(env, seed, metadata_chronic_id)
        current_meta = meta_from_env(env, initial_obs)
        metadata_path = outdir / "grid_metadata.json"
        if metadata_path.exists():
            existing_meta = load_json(metadata_path)
            for field in ("n_sub", "n_line", "line_names", "line_or_to_subid", "line_ex_to_subid"):
                if existing_meta.get(field) != current_meta.get(field):
                    raise ValueError(
                        f"Grid metadata mismatch for {field}; refusing to reuse B matrices "
                        "from a different environment or line ordering."
                    )
            current_meta = existing_meta
        else:
            create_metadata_files(outdir, env, initial_obs)
        n_line = int(env.n_line)
        eligible_topology = set(int(x) for x in current_meta["valid_non_islanding_faults"])

        causal_fault_ids, causal_bank, causal_report = _load_causal_bank(
            outdir, n_line, mask, causal_topk
        )
        eligible = np.asarray(
            sorted(eligible_topology.intersection(set(causal_fault_ids.tolist()))),
            dtype=np.int64,
        )
        if max_faults is not None:
            eligible = eligible[:int(max_faults)]
        if eligible.size == 0:
            raise RuntimeError(
                "No initial-fault line has both a valid non-islanding topology and a matching B matrix."
            )
        fault_to_causal_index = {int(fid): i for i, fid in enumerate(causal_fault_ids.tolist())}

        A_phys = np.asarray(line_adjacency(current_meta), dtype=np.float32)
        write_csv_no_header(outdir / "physical_line_topology.csv", A_phys)
        # Keep the same fixed physical graph used by the original v1 project.
        # Ybus-derived electrical weighting is intentionally a separate next step.

        rng = np.random.default_rng(seed + 73129)
        if chronic_id is not None:
            target_episodes = 1
            episode_chronic_ids = [str(chronic_id)]
        elif chronics_ids is not None:
            # Explicitly visit selected Chronics IDs, rather than relying on
            # Grid2Op's random scenario selection after filtering.
            episode_chronic_ids = [str(x) for x in chronics_ids]
            rng.shuffle(episode_chronic_ids)
            target_episodes = (
                len(episode_chronic_ids) if episodes is None or int(episodes) <= 0
                else min(int(episodes), len(episode_chronic_ids))
            )
            episode_chronic_ids = episode_chronic_ids[:target_episodes]
        else:
            target_episodes = 20 if episodes is None else int(episodes)
            episode_chronic_ids = None
        if target_episodes < 1:
            raise ValueError("episodes must be positive (or 0 to use all IDs in an explicit split)")

        chronic_seen: set[str] = set()
        reset_attempt = 0
        max_reset_attempts = max(100, target_episodes * 30)
        valid_snapshots = 0
        duplicate_resets = 0
        chronic_id_api_seen = False
        no_op = env.action_space()

        print(
            f"[gnn-data-v2] mode={mode}; target_snapshots={samples}; episodes={target_episodes}; "
            f"conditions={len(conditions)}; eligible_faults={len(eligible)}; "
            f"cascade_depth={max_depth}; mask={mask:g}",
            flush=True,
        )

        while len(episode_records) < target_episodes and valid_snapshots < samples:
            if reset_attempt >= max_reset_attempts:
                print("[gnn-data-v2] reached max reset attempts; stop collecting", flush=True)
                break
            active_chronic_id = (
                episode_chronic_ids[reset_attempt]
                if episode_chronic_ids is not None else chronic_id
            )
            obs = reset_env(env, seed + reset_attempt, active_chronic_id)
            detected = str(active_chronic_id) if active_chronic_id is not None else _get_chronic_id(env)
            if detected is not None:
                chronic_id_api_seen = chronic_id_api_seen or active_chronic_id is not None or chronic_id is None
                chronic_label = detected
                if chronic_label in chronic_seen:
                    duplicate_resets += 1
                    reset_attempt += 1
                    continue
            else:
                chronic_label = f"unverified_episode_seed_{seed + reset_attempt}"
            chronic_seen.add(chronic_label)
            group_id = len(episode_records)
            episode_id = group_id
            remaining = samples - valid_snapshots
            slots = max(1, target_episodes - len(episode_records))
            target_local = int(np.ceil(remaining / slots))
            local_valid = 0
            local_attempts = 0
            local_examples_start = len(rows_X)
            ended_episode = False
            max_attempts_local = max(target_local * 30, target_local + 100)

            while local_valid < target_local and local_attempts < max_attempts_local:
                if valid_snapshots >= samples:
                    break
                local_attempts += 1
                if not bool(np.asarray(obs.line_status, dtype=bool).all()):
                    skip("base_state_has_disconnected_line")
                else:
                    chosen_faults = (
                        eligible.copy() if all_faults
                        else np.sort(rng.choice(
                            eligible, size=min(int(faults_per_snapshot), len(eligible)),
                            replace=False,
                        ))
                    )
                    snapshot_id = valid_snapshots
                    examples_before_snapshot = len(rows_X)
                    current_step = _obs_step(obs)
                    renewable_mask = np.asarray(
                        getattr(env, "gen_renewable", np.zeros(int(env.n_gen), dtype=bool)),
                        dtype=bool,
                    )
                    snapshot_actual_res_share = (
                        float(np.asarray(obs.gen_p, float)[renewable_mask].sum())
                        / max(float(np.asarray(obs.load_p, float).sum()), 1e-9)
                    )

                    for condition_id, load_factor, renewable_target in conditions:
                        injections = None
                        if mode == "controlled":
                            injections = controlled_injections(
                                env, obs, load_factor, renewable_target
                            )
                            if injections is None:
                                skip("infeasible_controlled_injection")
                                continue
                        root = None
                        baseline = None
                        try:
                            root = obs.get_simulator()
                            if injections is None:
                                baseline = root.predict(no_op)
                            else:
                                baseline = root.predict(no_op, **injections)
                            if not bool(getattr(baseline, "converged", False)):
                                skip("baseline_ac_nonconverged")
                                continue
                            X_base, status_base = _extract_features(baseline.current_obs)
                            if not bool(np.asarray(status_base, dtype=bool).all()):
                                skip("controlled_baseline_has_disconnected_line")
                                continue
                            if mode == "controlled":
                                actual_res_share = (
                                    float(np.asarray(baseline.current_obs.gen_p, float)[renewable_mask].sum())
                                    / max(float(np.asarray(baseline.current_obs.load_p, float).sum()), 1e-9)
                                )
                            else:
                                actual_res_share = snapshot_actual_res_share

                            for fault_id in chosen_faults:
                                label = _cascade_label(
                                    env, baseline, int(fault_id), max_depth=max_depth,
                                    max_leaves=max_leaves,
                                    overload_threshold=overload_threshold,
                                )
                                if label is None:
                                    skip("empty_cascade_tree")
                                    continue
                                if "skip" in label:
                                    skip(str(label["skip"]))
                                    continue

                                X = _add_initial_fault_feature(X_base, int(fault_id))
                                rows_X.append(X)
                                rows_status.append(np.asarray(status_base, dtype=np.uint8))
                                y_failures.append(int(label["y_failures"]))
                                y_failures_pre_terminal.append(int(label["y_failures_pre_terminal"]))
                                y_classes.append(int(label["y_class"]))
                                reg_valid.append(int(label["y_reg_valid"]))
                                reg_censored.append(int(label["y_reg_censored"]))
                                terminal_flags.append(int(label["terminal_emergency"]))
                                max_depth_flags.append(int(label["max_depth_hit"]))
                                group_ids.append(group_id)
                                episode_ids.append(episode_id)
                                chronic_ids.append(chronic_label)
                                scenario_ids.append(snapshot_id)
                                timestamp_steps.append(current_step)
                                fault_ids_saved.append(int(fault_id))
                                causal_indices.append(fault_to_causal_index[int(fault_id)])
                                condition_ids.append(int(condition_id))
                                load_factors_saved.append(float(load_factor))
                                renewable_targets_saved.append(float(renewable_target))
                                renewable_actual_saved.append(float(actual_res_share))
                                leaf_counts.append(int(label["cascade_leaf_count"]))
                                cascade_depths.append(int(label["cascade_max_depth_including_initial_fault"]))
                                termination_reasons_saved.append(";".join(label["termination_reasons"]))
                                terminal_trigger_lines_saved.append(
                                    ";".join(str(x) for x in label["terminal_trigger_lines"])
                                )
                                per_fault[int(fault_id)] = per_fault.get(int(fault_id), 0) + 1
                                key = (
                                    "raw_chronics" if mode == "raw"
                                    else f"load={load_factor:g}|renew={renewable_target:g}"
                                )
                                per_condition[key] = per_condition.get(key, 0) + 1
                        except Exception as exc:
                            skip("cascade_or_simulator_error")
                            print(
                                f"[gnn-data-v2] skip episode={episode_id} step={current_step} "
                                f"condition={condition_id}: {type(exc).__name__}: {exc}",
                                flush=True,
                            )
                        finally:
                            if baseline is not None:
                                try:
                                    baseline.close()
                                except Exception:
                                    pass
                            if root is not None:
                                try:
                                    root.close()
                                except Exception:
                                    pass

                    if len(rows_X) > examples_before_snapshot:
                        local_valid += 1
                        valid_snapshots += 1
                    else:
                        skip("snapshot_without_valid_examples")

                for _ in range(stride):
                    obs, _, done, _ = env.step(no_op)
                    if done:
                        ended_episode = True
                        break
                if local_attempts % 10 == 0:
                    print(
                        f"[gnn-data-v2] episode={episode_id + 1}/{target_episodes}; "
                        f"snapshots={valid_snapshots}/{samples}; examples={len(rows_X)}; "
                        f"skipped={sum(skip_counts.values())}; "
                        f"elapsed={(time.monotonic()-started)/60:.1f} min",
                        flush=True,
                    )
                if ended_episode:
                    break

            episode_records.append({
                "episode_id": int(episode_id), "group_id": int(group_id),
                "chronic_id": chronic_label,
                "chronic_id_verified": bool(detected is not None),
                "valid_snapshots": int(local_valid),
                "examples": int(len(rows_X) - local_examples_start),
                "attempted_snapshots": int(local_attempts),
                "episode_ended": bool(ended_episode),
            })
            reset_attempt += 1
            print(
                f"[gnn-data-v2] completed episode={episode_id + 1}/{target_episodes}; "
                f"chronic={chronic_label}; snapshots={valid_snapshots}/{samples}; "
                f"examples={len(rows_X)}; elapsed={(time.monotonic()-started)/60:.1f} min",
                flush=True,
            )

        if not rows_X:
            raise RuntimeError(
                "No v2 GNN examples were collected. Check the Chronics filter, B-matrix IDs, "
                "operating-point feasibility and AC cascade logs."
            )

        X_all = np.stack(rows_X).astype(np.float32)
        status_all = np.stack(rows_status).astype(np.uint8)
        y_failures_all = np.asarray(y_failures, dtype=np.int64)
        y_class_all = np.asarray(y_classes, dtype=np.int64)
        reg_valid_all = np.asarray(reg_valid, dtype=np.uint8)
        fault_ids_all = np.asarray(fault_ids_saved, dtype=np.int64)
        causal_index_all = np.asarray(causal_indices, dtype=np.int64)
        target_definition = (
            "target_schema_v2: maximum number of additional line-outage events excluding the initial fault "
            "along any terminal path in the quasi-static AC cascade tree. Count the terminal overloaded "
            "candidate line when its trip would cause islanding (candidate_would_island), or when the trip "
            "was applied but the resulting AC power flow did not converge (next_AC_nonconvergence). "
            "Initial-fault AC nonconvergence has zero additional outages. Max-depth paths are right-censored "
            "lower bounds (y_reg_censored=1); all other terminal outcomes have exact event counts."
        )
        np.savez_compressed(
            dataset_path,
            X=X_all,
            line_status=status_all,
            y_failures=y_failures_all,
            y_failures_pre_terminal=np.asarray(y_failures_pre_terminal, dtype=np.int64),
            y_class=y_class_all,
            y_reg_valid=reg_valid_all,
            y_reg_censored=np.asarray(reg_censored, dtype=np.uint8),
            terminal_emergency=np.asarray(terminal_flags, dtype=np.uint8),
            max_depth_hit=np.asarray(max_depth_flags, dtype=np.uint8),
            group_id=np.asarray(group_ids, dtype=np.int64),
            episode_id=np.asarray(episode_ids, dtype=np.int64),
            chronic_id=np.asarray(chronic_ids, dtype=str),
            scenario_id=np.asarray(scenario_ids, dtype=np.int64),
            timestamp_step=np.asarray(timestamp_steps, dtype=np.int64),
            initial_fault=fault_ids_all,
            causal_index=causal_index_all,
            condition_id=np.asarray(condition_ids, dtype=np.int64),
            load_factor=np.asarray(load_factors_saved, dtype=np.float32),
            renewable_penetration_target=np.asarray(renewable_targets_saved, dtype=np.float32),
            renewable_penetration_actual=np.asarray(renewable_actual_saved, dtype=np.float32),
            cascade_leaf_count=np.asarray(leaf_counts, dtype=np.int64),
            cascade_max_depth=np.asarray(cascade_depths, dtype=np.int64),
            termination_reasons=np.asarray(termination_reasons_saved, dtype=str),
            terminal_trigger_lines=np.asarray(terminal_trigger_lines_saved, dtype=str),
            A_phys=A_phys.astype(np.float32),
            A_causal_bank=causal_bank.astype(np.float32),
            causal_fault_ids=causal_fault_ids.astype(np.int64),
            feature_names=np.asarray([
                "P_or_MW", "Q_or_Mvar", "V_or_kV", "theta_or_deg",
                "I_margin", "initial_fault",
            ]),
            dataset_mode=np.asarray(mode),
            target_definition=np.asarray(target_definition),
            target_schema_version=np.asarray(2, dtype=np.int64),
            grouping_unit=np.asarray("whole_chronics_id_or_episode_fallback"),
            chronics_ids_verified=np.asarray(bool(
                (chronics_ids is not None and len(set(chronics_ids)) == len(chronics_ids))
                or (chronic_id_api_seen and chronic_id is None)
            )),
            chronics_split_name=np.asarray(split_name or ""),
            chronics_split_file=np.asarray(split_file or ""),
        )

        class_counts = {str(k): int(v) for k, v in zip(*np.unique(y_class_all, return_counts=True))}
        failure_histogram = {str(k): int(v) for k, v in zip(*np.unique(y_failures_all, return_counts=True))}
        termination_reason_counts = Counter(
            reason
            for value in termination_reasons_saved
            for reason in str(value).split(";")
            if reason
        )
        chronic_ids_unique = sorted(set(chronic_ids))
        report = {
            "dataset": str(dataset_path),
            "dataset_mode": mode,
            "env_name": env_name,
            "n_sub": int(env.n_sub),
            "n_line": n_line,
            "n_examples": int(len(rows_X)),
            "n_requested_base_snapshots": int(samples),
            "n_completed_base_snapshots": int(valid_snapshots),
            "n_requested_episodes": int(target_episodes),
            "n_completed_episodes": int(len(episode_records)),
            "n_unique_chronics": int(len(chronic_ids_unique)),
            "chronics_ids": chronic_ids_unique,
            "chronics_pattern": chronics_pattern,
            "chronics_split_name": split_name,
            "chronics_split_file": split_file,
            "requested_chronics_ids": list(chronics_ids) if chronics_ids is not None else None,
            "independent_chronics_verified": bool(
                (chronics_ids is not None and len(set(chronics_ids)) == len(chronics_ids))
                or (chronic_id_api_seen and chronic_id is None)
            ),
            "episodes": episode_records,
            "load_factors": [float(x) for x in load_factors] if mode == "controlled" else [],
            "renewable_penetration_targets": [float(x) for x in renewable_shares] if mode == "controlled" else [],
            "condition_count": int(len(conditions)),
            "condition_matrix": [
                {"condition_id": int(cid), "load_factor": float(lf),
                 "renewable_penetration_target": float(rs)}
                for cid, lf, rs in conditions
            ],
            "renewable_penetration_actual_summary": (
                {"min": float(np.min(renewable_actual_saved)),
                 "mean": float(np.mean(renewable_actual_saved)),
                 "max": float(np.max(renewable_actual_saved))}
                if renewable_actual_saved else None
            ),
            "faults_per_snapshot": "all" if all_faults else int(faults_per_snapshot),
            "eligible_fault_ids": eligible.tolist(),
            "causal_graph": causal_report,
            "physical_graph": "reused v1 59x59 line adjacency: two line-nodes are adjacent when they share a substation; not yet Ybus-weighted",
            "cascade_method": "quasi-static AC cascade tree; explicit overloaded-line trips; no time-domain protection relay or AGC/load shedding",
            "cascade_parameters": {
                "max_depth_including_initial_fault": int(max_depth),
                "max_leaves": int(max_leaves),
                "overload_threshold_rho": float(overload_threshold),
            },
            "target_definition": target_definition,
            "feature_names": [
                "P_or_MW", "Q_or_Mvar", "V_or_kV", "theta_or_deg", "I_margin", "initial_fault"
            ],
            "input_timing": "controlled or raw base AC operating point before initial line outage; initial fault encoded one-hot",
            "risk_classes": {
                "0": "safe: no additional line outage along any explored terminal path",
                "1": "warning: maximum of exactly one additional line outage",
                "2": "emergency: at least two additional line-outage events or an islanding/nonconvergence terminal path",
            },
            "target_schema_version": 2,
            "risk_class_counts": class_counts,
            "failure_count_histogram": failure_histogram,
            "regression_valid_count": int(reg_valid_all.sum()),
            "regression_invalid_count": int((reg_valid_all == 0).sum()),
            "regression_exact_count": int(reg_valid_all.sum()),
            "regression_censored_count": int(np.sum(reg_censored)),
            "terminal_emergency_count": int(np.sum(terminal_flags)),
            "max_depth_hit_count": int(np.sum(max_depth_flags)),
            "terminal_trigger_event_sample_count": int(sum(bool(x) for x in terminal_trigger_lines_saved)),
            "termination_reason_counts": dict(termination_reason_counts),
            "examples_per_initial_fault": {str(k): int(v) for k, v in sorted(per_fault.items())},
            "examples_per_condition": per_condition,
            "skip_counts": skip_counts,
            "duplicate_chronics_resets": int(duplicate_resets),
            "warnings": [],
            "elapsed_seconds": round(time.monotonic() - started, 2),
        }
        if valid_snapshots < samples:
            report["warnings"].append(
                f"Only {valid_snapshots}/{samples} requested base snapshots produced at least one example."
            )
        if not report["independent_chronics_verified"]:
            report["warnings"].append(
                "Underlying distinct Chronics IDs were not verified; inspect chronic_ids and use disjoint filters for train/test."
            )
        if mode == "controlled":
            report["warnings"].append(
                "Renewable penetration is enforced by proportional dispatch across existing renewable generators, "
                "subject to Pmin/Pmax; this does not model weather-dependent availability beyond Pmax."
            )
        # report_path = outdir / dataset_path.with_suffix(".report.json").name
        # save_json(report_path, report)
        # # Also preserve the familiar report filename for the training dataset.
        # if dataset_name == "gnn_train_controlled.npz":
        #     save_json(outdir / "gnn_train_controlled_report.json", report)
        # elif dataset_name == "gnn_test_raw.npz":
        #     save_json(outdir / "gnn_test_raw_report.json", report)
        # 每个数据集只保存一份报告，统一使用 _report.json 命名
        report_path = outdir / f"{dataset_path.stem}_report.json"
        save_json(report_path, report)

        print(
            f"[gnn-data-v2] saved {len(rows_X)} examples -> {dataset_path}; "
            f"snapshots={valid_snapshots}/{samples}; classes={class_counts}; "
            f"regression_valid={int(reg_valid_all.sum())}/{len(rows_X)}",
            flush=True,
        )
        print(f"[gnn-data-v2] report={report_path}", flush=True)
        return report
    finally:
        env.close()
