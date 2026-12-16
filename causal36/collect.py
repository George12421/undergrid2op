"""Produce Grid2Op AC counterfactual N-1 anomaly data S^k.

Each row of a file corresponds to one PHYSICAL Grid2Op line, and each column
corresponds to a paired comparison of the same injection snapshot with/without
one intentionally disconnected line. Simulator.predict neither advances time
nor auto-trips overloads. This is not yet a cascading-failure trajectory.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import logging
import numpy as np

from .common import (create_env, reset_env, validate_grid, create_metadata_files,
                     action_disconnect, thermal_capacity_mw, anomaly, save_json)
from .sampling import lhs_sample, perturbed_injections

LOG = logging.getLogger(__name__)


def run_collection(outdir: Path, *, env_name: str, expected_sub: int,
                   expected_line: int, samples: int, seed: int,
                   chronic_id: str | None, stride: int, max_faults: int | None,
                   load_bounds: tuple[float,float], renew_bounds: tuple[float,float],
                   max_resets: int=2000, load_jitter: float=0.05,
                   renew_jitter: float=0.20):
    if stride < 1:
        raise ValueError("stride must be >=1")
    env = create_env(env_name)
    try:
        validate_grid(env, expected_sub, expected_line)
        obs = reset_env(env, seed, chronic_id)
        meta = create_metadata_files(outdir, env, obs)
        fault_ids = meta["valid_non_islanding_faults"]
        if max_faults is not None:
            fault_ids = fault_ids[:max_faults]
        if not fault_ids:
            raise RuntimeError("No eligible non-islanding faults")
        print(f"[collect] env={env_name}; {env.n_sub} substations, {env.n_line} lines; "
              f"{len(fault_ids)} eligible initial outages; requested snapshots={samples}")
        lhs = lhs_sample(samples, load_bounds, renew_bounds, seed)
        rng = np.random.default_rng(seed + 10007)
        matrices = {int(k): [] for k in fault_ids}
        sample_ids = {int(k): [] for k in fault_ids}
        injections = {int(k): [] for k in fault_ids}
        rejected = defaultdict(int)
        # Grounded per-snapshot physical injections for audit/reconstruction.
        snapshot_ids = []
        snapshot_load_p = []
        snapshot_load_q = []
        snapshot_gen_p = []
        snapshot_p_or = []
        snapshot_capacity = []
        successes = 0
        resets = 0
        no_op = env.action_space()
        for sample_no, (l_scale, r_scale) in enumerate(lhs):
            # Obtain a grid-valid snapshot. This is a separate chronological
            # observation; BOTH counterfactual runs below share its injections.
            if not bool(np.asarray(obs.line_status).all()):
                rejected["chronics_snapshot_contains_outage"] += 1
            else:
                new_inj = perturbed_injections(env, obs, float(l_scale), float(r_scale),
                                               rng=rng, load_jitter=load_jitter,
                                               renew_jitter=renew_jitter)
                if new_inj is None:
                    rejected["generation_headroom"] += 1
                else:
                    root = obs.get_simulator()
                    try:
                        baseline = root.predict(no_op, **new_inj)
                        try:
                            if baseline.converged:
                                try:
                                    capacity = thermal_capacity_mw(baseline.current_obs)
                                except ValueError:
                                    rejected["bad_thermal_limit"] += 1
                                    capacity = None
                                if capacity is not None:
                                    successes += 1
                                    snapshot_ids.append(sample_no)
                                    snapshot_load_p.append(np.asarray(baseline.current_obs.load_p, np.float32).copy())
                                    snapshot_load_q.append(np.asarray(baseline.current_obs.load_q, np.float32).copy())
                                    snapshot_gen_p.append(np.asarray(baseline.current_obs.gen_p, np.float32).copy())
                                    snapshot_p_or.append(np.asarray(baseline.current_obs.p_or, np.float32).copy())
                                    snapshot_capacity.append(np.asarray(capacity, np.float32).copy())
                                    # Create ONE base AC PF, then N-1 branches; no stale
                                    # results from an earlier failure can contaminate another.
                                    for k in fault_ids:
                                        outage = baseline.predict(action_disconnect(env, k))
                                        try:
                                            if not outage.converged:
                                                rejected[f"fault_{k}_nonconverged"] += 1
                                                continue
                                            vec = anomaly(baseline.current_obs,
                                                          outage.current_obs, capacity)
                                            matrices[k].append(vec.astype(np.float32))
                                            sample_ids[k].append(sample_no)
                                            injections[k].append((l_scale, r_scale))
                                        except (ValueError, FloatingPointError):
                                            rejected[f"fault_{k}_bad_anomaly"] += 1
                                        finally:
                                            outage.close()
                            else:
                                rejected["base_powerflow_nonconverged"] += 1
                        finally:
                            baseline.close()
                    finally:
                        root.close()
            # Step chronics only to SELECT the next real operating snapshot.
            for _ in range(stride):
                obs, _, done, info = env.step(no_op)
                if done or not bool(np.asarray(obs.line_status).all()):
                    if resets >= max_resets:
                        raise RuntimeError("Too many resets / trips selecting chronics samples. "
                                           "Try another chronic, shorter stride or a safer scenario")
                    resets += 1
                    obs = reset_env(env, seed + resets, chronic_id)
            if (sample_no + 1) % 50 == 0 or sample_no + 1 == samples:
                print(f"[collect] {sample_no+1}/{samples}: valid base={successes}; "
                      f"fault 0-equivalent sample count={len(matrices[fault_ids[0]])}")
        # IDs can be joined with anomaly_Fxxxx.npz/sampleIDs; never imply
        # repeated N-1 contingency samples are independent grid chronics.
        if snapshot_ids:
            np.savez_compressed(outdir / "snapshot_injections.npz",
                                sampleIDs=np.asarray(snapshot_ids, np.int64),
                                load_p=np.stack(snapshot_load_p),
                                load_q=np.stack(snapshot_load_q),
                                gen_p=np.stack(snapshot_gen_p),
                                baseline_p_or=np.stack(snapshot_p_or),
                                capacity_mw=np.stack(snapshot_capacity))
        out_npz = outdir / "anomaly_data_npz"
        out_npz.mkdir(exist_ok=True, parents=True)
        counts = {}
        for k in fault_ids:
            values = matrices[k]
            counts[f"{k:04d}"] = len(values)
            if not values:
                LOG.warning("Fault %s has no successful paired samples; NO B file is generated", k)
                continue
            stacked = np.stack(values, axis=1)  # (n_line, n_samples)
            np.savez_compressed(out_npz / f"anomaly_F{k:04d}.npz",
                                anomalyMatrix=stacked,
                                sampleIDs=np.asarray(sample_ids[k], dtype=np.int64),
                                loadScales=np.asarray(injections[k], dtype=float)[:, 0],
                                renewScales=np.asarray(injections[k], dtype=float)[:, 1])
        report = {
            "method": "paired AC Simulator.predict on identical injection/time snapshot",
            "seed": seed, "chronic_id": chronic_id, "stride": stride,
            "lhs_load_bounds": list(load_bounds), "lhs_renew_bounds": list(renew_bounds),
            "per_load_independent_jitter": load_jitter,
            "per_renewable_independent_jitter": renew_jitter,
            "jitter_rng_seed": seed + 10007,
            "requested_samples": samples, "successful_base_snapshots": successes,
            "per_fault_successful_samples": counts, "rejections": dict(rejected),
            "auto_overflow_disconnections": "absent during Simulator.predict; sequential cascades use explicit rule",
        }
        save_json(outdir / "collection_report.json", report)
        print(f"[collect] saved {sum(v > 0 for v in counts.values())} anomaly files in {out_npz}")
        return report
    finally:
        env.close()
