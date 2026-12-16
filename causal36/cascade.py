"""AC steady-state cascade tree, explicitly disconnecting one overloaded line.

This is paper-inspired CFS, NOT Grid2Op time-domain protective relaying:
Simulator.predict does not advance time or auto-trip. Each branch sequentially
removes one overloaded line (rho >= threshold), recalculates AC PF, then
re-tests overloads. Islands terminate the branch; no load shedding/AGC.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import networkx as nx

from .common import (create_env, reset_env, validate_grid, create_metadata_files,
                     line_graph, action_disconnect, thermal_capacity_mw,
                     anomaly, save_json)
from .sampling import lhs_sample, perturbed_injections


def _islanded_after(graph: nx.MultiGraph, failed_ids: tuple[int,...]) -> bool:
    g = graph.copy()
    start_components = nx.number_connected_components(g)
    for line_id in failed_ids:
        found = False
        for u, v, key in list(g.edges(keys=True)):
            if key == int(line_id):
                g.remove_edge(u, v, key=key)
                found = True
                break
        if not found:
            return True
    return nx.number_connected_components(g) > start_components


def build_tree(env, baseline, initial_fault: int, *, max_depth: int,
               max_leaves: int, overload_threshold: float=1.0,
               include_terminal_observation: bool = False):
    """Return (terminal cascade sequences, was_truncated)."""
    if max_depth < 1 or max_leaves < 1:
        raise ValueError("max_depth and max_leaves must be >=1")
    graph = line_graph(env)
    initial_fault = int(initial_fault)
    cap = thermal_capacity_mw(baseline.current_obs)
    leaves: list[dict] = []
    truncated = False

    def add_leaf(
        failed: tuple[int, ...],
        events: list[dict],
        reason: str,
        terminal_candidate_line: int | None = None,
        terminal_obs=None,
    ):
        nonlocal truncated
        if len(leaves) >= max_leaves:
            truncated = True
            return
        leaf_record = {
            "initial_fault": initial_fault,
            "failures": list(failed),
            "events": events,
            "cascade_length": len(failed),
            # The terminal candidate is not in ``failed`` because its outage
            # is either only hypothetical (islanding) or AC-infeasible.
            "terminal_candidate_line": (
                None if terminal_candidate_line is None else int(terminal_candidate_line)
            ),
            "cascade_cost": float(sum(e["anomaly_L1"] for e in events)),
            "termination": reason,
        }
        if include_terminal_observation:
            leaf_record["_terminal_obs"] = terminal_obs
        leaves.append(leaf_record)

    def dfs(previous_obs, sim, failed: tuple[int,...], events: list[dict]):
        nonlocal truncated
        if len(leaves) >= max_leaves:
            truncated = True
            return
        if not sim.converged:
            add_leaf(failed, events, "AC_nonconvergence", terminal_obs=previous_obs)
            return
        obs = sim.current_obs
        current_anomaly = anomaly(previous_obs, obs, cap)
        event = {"line_out": failed[-1],
                 "anomaly_L1": float(np.abs(current_anomaly).sum()),
                 "anomaly_vector": current_anomaly.tolist()}
        events_new = events + [event]
        if len(failed) >= max_depth:
            add_leaf(failed, events_new, "max_depth", terminal_obs=obs)
            return
        # rho is I/Imax, so it defines ACTUAL thermal overload in Grid2Op.
        over = np.flatnonzero((np.asarray(obs.rho) >= overload_threshold) &
                             np.asarray(obs.line_status, bool))
        eligible = [int(j) for j in over if j not in failed]
        if not eligible:
            add_leaf(failed, events_new, "no_overload", terminal_obs=obs)
            return
        emitted = False
        for next_id in eligible:
            if len(leaves) >= max_leaves:
                truncated = True
                break
            if _islanded_after(graph, failed + (next_id,)):
                add_leaf(
                    failed, events_new, "candidate_would_island",
                    terminal_candidate_line=next_id,
                    terminal_obs=obs,
                )
                emitted = True
                continue
            next_sim = sim.predict(action_disconnect(env, next_id))
            try:
                if not next_sim.converged:
                    add_leaf(
                        failed, events_new, "next_AC_nonconvergence",
                        terminal_candidate_line=next_id,
                        terminal_obs=obs,
                    )
                    emitted = True
                else:
                    dfs(obs, next_sim, failed + (next_id,), events_new)
                    emitted = True
            finally:
                next_sim.close()
        if not emitted and not truncated:
            add_leaf(failed, events_new, "no_valid_child", terminal_obs=obs)

    fault_sim = baseline.predict(action_disconnect(env, initial_fault))
    try:
        if not fault_sim.converged:
            add_leaf((initial_fault,), [], "initial_AC_nonconvergence",
                     terminal_obs=baseline.current_obs)
        else:
            dfs(baseline.current_obs, fault_sim, (initial_fault,), [])
    finally:
        fault_sim.close()
    return leaves, truncated


def build_tree_adaptive(
    env, baseline, initial_fault: int, *, max_depth: int,
    initial_max_leaves: int = 100, max_leaves_ceiling: int = 3000,
    overload_threshold: float = 1.0,
    include_terminal_observation: bool = False,
):
    """Retry truncated trees with geometrically increasing leaf caps.

    Returns (leaves, truncated, final_cap, attempts). Each retry restarts from
    the same baseline simulator, so no branch state leaks between attempts.
    If the ceiling is reached, the observed leaves are retained as lower-bound
    evidence and the caller must mark the targets right-censored.
    """
    if initial_max_leaves < 1 or max_leaves_ceiling < initial_max_leaves:
        raise ValueError("Require 1 <= initial_max_leaves <= max_leaves_ceiling")
    caps = []
    cap = int(initial_max_leaves)
    while True:
        caps.append(cap)
        if cap >= max_leaves_ceiling:
            break
        cap = min(max_leaves_ceiling, max(cap + 1, cap * 3))
    last_leaves = []
    last_truncated = False
    for cap in caps:
        last_leaves, last_truncated = build_tree(
            env, baseline, int(initial_fault), max_depth=max_depth,
            max_leaves=cap, overload_threshold=overload_threshold,
            include_terminal_observation=include_terminal_observation,
        )
        if not last_truncated:
            return last_leaves, False, cap, caps[:caps.index(cap) + 1]
    return last_leaves, bool(last_truncated), caps[-1], caps


def run_cascades(outdir: Path, *, env_name: str, expected_sub: int, expected_line: int,
                 samples: int, seed: int, chronic_id: str | None,
                 load_bounds: tuple[float,float], renew_bounds: tuple[float,float],
                 stride: int, max_faults: int | None, max_depth: int,
                 max_leaves: int, overload_threshold: float=1.,
                 load_jitter: float=0.05, renew_jitter: float=0.20):
    if stride < 1:
        raise ValueError("stride must be >=1")
    env = create_env(env_name)
    try:
        validate_grid(env, expected_sub, expected_line)
        obs = reset_env(env, seed, chronic_id)
        if not (outdir / "grid_metadata.json").exists():
            meta = create_metadata_files(outdir, env, obs)
        else:
            from .common import load_json
            meta = load_json(outdir / "grid_metadata.json")
            actual = create_metadata_files(outdir / "_temp_metadata", env, obs)
            # Do not allow a silent overwrite or reuse of artifacts from
            # another environment/reordered lines.
            import shutil
            shutil.rmtree(outdir / "_temp_metadata")
            for field in ("n_sub", "n_line", "line_names",
                          "line_or_to_subid", "line_ex_to_subid"):
                if meta[field] != actual[field]:
                    raise ValueError(f"Grid metadata mismatch for {field}; different grid/line mapping")
        fault_ids = list(meta["valid_non_islanding_faults"])
        if max_faults is not None:
            fault_ids = fault_ids[:max_faults]
        scenarios = lhs_sample(samples, load_bounds, renew_bounds, seed)
        rng = np.random.default_rng(seed + 10007)
        no_op = env.action_space()
        target = outdir / "test_cascade_data" / "cascades.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        totals = defaultdict(int)
        file_mode = "w"
        with target.open(file_mode, encoding="utf-8") as f:
            for i, (load_scale, renew_scale) in enumerate(scenarios):
                if bool(np.asarray(obs.line_status).all()):
                    inj = perturbed_injections(env, obs, float(load_scale), float(renew_scale),
                                               rng=rng, load_jitter=load_jitter,
                                               renew_jitter=renew_jitter)
                    if inj is not None:
                        root = obs.get_simulator()
                        try:
                            baseline = root.predict(no_op, **inj)
                            try:
                                if baseline.converged:
                                    for k in fault_ids:
                                        leaves, truncated = build_tree(
                                            env, baseline, k, max_depth=max_depth,
                                            max_leaves=max_leaves,
                                            overload_threshold=overload_threshold)
                                        totals["successful_scenario_fault_pairs"] += 1
                                        totals["truncated_pairs"] += int(truncated)
                                        for seq in leaves:
                                            record = {"scenario": i, "chronic_id": chronic_id,
                                                      "seed": seed, "load_scale": float(load_scale),
                                                      "renew_scale": float(renew_scale),
                                                      "truncated": truncated, **seq}
                                            f.write(json.dumps(record, ensure_ascii=False) + "\n")
                                            totals["sequences"] += 1
                                else:
                                    totals["base_AC_nonconverged"] += 1
                            finally:
                                baseline.close()
                        finally:
                            root.close()
                    else:
                        totals["headroom_failed"] += 1
                else:
                    totals["bad_chronics_state"] += 1
                for _ in range(stride):
                    obs, _, done, info = env.step(no_op)
                    if done or not bool(np.asarray(obs.line_status).all()):
                        obs = reset_env(env, seed + i + 1, chronic_id)
                print(f"[cascade] {i+1}/{samples} sampled states; {totals['sequences']} sequences")
        summary = {
            "method": "branching quasi-static AC CFS (explicit one-line trips; no AGC/load shedding)",
            "train_test_split_warning": "Use DIFFERENT chronic IDs or non-overlapping timestamps for publication-quality tests",
            "seed": seed, "chronic_id": chronic_id, "test_samples": samples,
            "per_load_independent_jitter": load_jitter,
            "per_renewable_independent_jitter": renew_jitter,
            "max_depth": max_depth, "max_leaves_per_case": max_leaves,
            "overload_criterion": f"Grid2Op rho >= {overload_threshold} (I/Imax)",
            "total": dict(totals), "file": str(target),
        }
        save_json(outdir / "cascade_report.json", summary)
        if totals["sequences"] == 0:
            raise RuntimeError("No test sequences generated. Check working-point feasibility")
        return summary
    finally:
        env.close()
