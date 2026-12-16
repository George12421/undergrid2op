"""Rank high-load Grid2Op substations and configure top-k proxy critical loads.

The ranking uses positive active demand aggregated by Grid2Op substation ID.
For this 36-node project, a substation ID is the network-node/bus aggregation
level; this does not distinguish busbar section 1 vs 2 inside a substation.
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from .common import create_env, reset_env, validate_grid
from .chronics_split import load_chronics_split
from .gnn_data_v2 import _set_chronics_filter
from .risk_v3 import export_load_inventory


def compute_bus_load_ranking(
    load_to_subid: np.ndarray,
    load_p_samples: np.ndarray,
    n_sub: int,
    substation_names: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Rank substations by mean per-snapshot share of positive system demand."""
    subids = np.asarray(load_to_subid, dtype=int).reshape(-1)
    samples = np.asarray(load_p_samples, dtype=float)
    if samples.ndim != 2 or samples.shape[1] != len(subids):
        raise ValueError("load_p_samples must have shape [n_snapshots, n_load]")
    if samples.shape[0] == 0:
        raise ValueError("No load snapshots were collected")
    if np.any(subids < 0) or np.any(subids >= int(n_sub)):
        raise ValueError("load_to_subid contains an ID outside [0, n_sub)")
    if not np.isfinite(samples).all():
        raise ValueError("load_p_samples contains non-finite values")

    positive = np.maximum(samples, 0.0)
    total = positive.sum(axis=1)
    bus_mw = np.zeros((len(samples), int(n_sub)), dtype=float)
    for sub_id in range(int(n_sub)):
        load_ids = np.flatnonzero(subids == sub_id)
        if len(load_ids):
            bus_mw[:, sub_id] = positive[:, load_ids].sum(axis=1)
    shares = np.divide(
        bus_mw, total[:, None], out=np.zeros_like(bus_mw), where=total[:, None] > 1e-9
    )

    names = substation_names or [f"substation_{i}" for i in range(int(n_sub))]
    if len(names) != int(n_sub):
        raise ValueError("substation_names length must equal n_sub")

    records = []
    for sub_id in range(int(n_sub)):
        records.append({
            "substation_id_zero_based": int(sub_id),
            "substation_name": str(names[sub_id]),
            "mean_bus_load_mw": float(bus_mw[:, sub_id].mean()),
            "mean_share_of_total_load_pct": float(shares[:, sub_id].mean() * 100.0),
            "median_share_of_total_load_pct": float(np.median(shares[:, sub_id]) * 100.0),
            "p90_share_of_total_load_pct": float(np.percentile(shares[:, sub_id], 90) * 100.0),
            "n_snapshots": int(len(samples)),
            "load_ids": np.flatnonzero(subids == sub_id).astype(int).tolist(),
        })
    records.sort(
        key=lambda r: (-r["mean_share_of_total_load_pct"], -r["mean_bus_load_mw"],
                       r["substation_id_zero_based"])
    )
    for rank, record in enumerate(records, start=1):
        record["rank"] = int(rank)
    return records


def _write_critical_load_config(
    path: Path,
    n_load: int,
    load_to_subid: np.ndarray,
    mean_positive_load_by_id: np.ndarray,
    selected_bus_records: list[dict[str, Any]],
    *,
    weight: float = 1.0,
) -> tuple[list[int], list[int]]:
    selected_subids = {int(r["substation_id_zero_based"]) for r in selected_bus_records}
    selected_ids = [
        int(i) for i in range(int(n_load))
        if int(load_to_subid[i]) in selected_subids and mean_positive_load_by_id[i] > 1e-9
    ]
    selected_ids_set = set(selected_ids)
    rank_by_sub = {int(r["substation_id_zero_based"]): int(r["rank"]) for r in selected_bus_records}
    share_by_sub = {
        int(r["substation_id_zero_based"]): float(r["mean_share_of_total_load_pct"])
        for r in selected_bus_records
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "load_id", "is_critical", "critical_weight", "critical_level", "notes",
            "substation_id_zero_based", "selected_bus_rank", "bus_mean_share_pct",
        ])
        for load_id in range(int(n_load)):
            sub_id = int(load_to_subid[load_id])
            selected = load_id in selected_ids_set
            rank = rank_by_sub.get(sub_id, "") if selected else ""
            share = share_by_sub.get(sub_id, "") if selected else ""
            note = (
                f"top6_bus_proxy; substation={sub_id}; rank={rank}; "
                f"mean_bus_share={share:.6f}%"
                if selected else "not in top-6 average-load substations"
            )
            writer.writerow([
                load_id, int(selected), float(weight),
                "top6_bus_proxy" if selected else "", note,
                sub_id, rank, share,
            ])
    return selected_ids, sorted(selected_subids)


def rank_critical_loads_v3(
    outdir: Path,
    *,
    env_name: str,
    split_file: Path,
    split: str = "train",
    max_chronics: int = 100,
    snapshots_per_chronics: int = 5,
    stride: int = 4,
    seed: int = 2027,
    top_buses: int = 6,
    critical_weight: float = 1.0,
    overwrite_critical_loads: bool = False,
) -> dict[str, Any]:
    """Use the same deterministic Chronics snapshots as the feasibility scan.

    The output critical_loads.csv marks every positive-demand load ID attached
    to one of the top-k substations. The downstream risk code consumes load IDs,
    so multiple load records at one selected substation are all included.
    """
    if split != "train":
        raise ValueError("Critical-load ranking must use split='train' to avoid test leakage")
    if max_chronics < 1 or snapshots_per_chronics < 1 or stride < 1 or top_buses < 1:
        raise ValueError("max_chronics, snapshots_per_chronics, stride and top_buses must be positive")
    if not np.isfinite(critical_weight) or critical_weight <= 0:
        raise ValueError("critical_weight must be positive and finite")

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    ids, split_payload = load_chronics_split(split_file, split)
    rng = np.random.default_rng(int(seed))
    selected_ids = list(ids)
    rng.shuffle(selected_ids)
    selected_ids = selected_ids[:min(int(max_chronics), len(selected_ids))]

    critical_path = outdir / "critical_loads.csv"
    if critical_path.exists() and not overwrite_critical_loads:
        try:
            with critical_path.open("r", newline="", encoding="utf-8-sig") as f:
                old_rows = list(csv.DictReader(f))
            already_configured = any(
                str(r.get("is_critical", "0")).strip().lower() in {"1", "true", "yes", "y"}
                for r in old_rows
            )
        except Exception:
            already_configured = True
        if already_configured:
            raise FileExistsError(
                f"{critical_path} already contains critical-load selections. "
                "Review it first; pass --overwrite-critical-loads only if you intend to replace them."
            )

    env = create_env(env_name)
    started = time.monotonic()
    load_samples: list[np.ndarray] = []
    first_obs = None
    try:
        validate_grid(env, 36, 59)
        _set_chronics_filter(env, chronics_ids=selected_ids)
        no_op = env.action_space()
        for ci, chronic_id in enumerate(selected_ids):
            obs = reset_env(env, int(seed) + ci, chronic_id)
            if first_obs is None:
                first_obs = obs
            episode_done = False
            for si in range(int(snapshots_per_chronics)):
                load_samples.append(np.asarray(obs.load_p, dtype=float).copy())
                for _ in range(int(stride)):
                    obs, _, episode_done, _ = env.step(no_op)
                    if episode_done:
                        break
                if episode_done:
                    break
            print(
                f"[v3-critical-rank] Chronics {ci + 1}/{len(selected_ids)} "
                f"{chronic_id}; snapshots={len(load_samples)}; "
                f"elapsed={(time.monotonic() - started) / 60:.1f} min",
                flush=True,
            )

        if first_obs is None or not load_samples:
            raise RuntimeError("No Chronics load snapshots were collected")

        load_to_subid = np.asarray(env.load_to_subid, dtype=int)
        n_sub = int(env.n_sub)
        names = [str(x) for x in getattr(env, "name_sub", [f"substation_{i}" for i in range(n_sub)])]
        ranking = compute_bus_load_ranking(
            load_to_subid, np.stack(load_samples, axis=0), n_sub, names
        )
        top_records = ranking[:min(int(top_buses), len(ranking))]
        mean_positive_load_by_id = np.maximum(np.stack(load_samples, axis=0), 0.0).mean(axis=0)

        # Refresh the inventory using the first selected training observation;
        # export_load_inventory leaves an existing critical file untouched.
        inventory_path, _ = export_load_inventory(env, first_obs, outdir)
        selected_load_ids, selected_subids = _write_critical_load_config(
            critical_path, int(env.n_load), load_to_subid,
            mean_positive_load_by_id, top_records, weight=float(critical_weight),
        )

        ranking_path = outdir / "bus_load_ranking_v3.csv"
        fields = [
            "rank", "substation_id_zero_based", "substation_name",
            "mean_bus_load_mw", "mean_share_of_total_load_pct",
            "median_share_of_total_load_pct", "p90_share_of_total_load_pct",
            "n_snapshots", "load_ids", "selected_as_critical",
        ]
        with ranking_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for record in ranking:
                writer.writerow({
                    **{k: record[k] for k in fields if k in record},
                    "load_ids": ";".join(map(str, record["load_ids"])),
                    "selected_as_critical": int(record in top_records),
                })

        selected_buses_path = outdir / "critical_buses_v3.json"
        payload = {
            "schema_version": 1,
            "selection_method": "top-k Grid2Op substations by mean per-snapshot share of total positive active load",
            "aggregation_level": "Grid2Op substation_id (36 network nodes); not busbar-section 1/2",
            "split": split,
            "split_seed": split_payload.get("seed"),
            "sampling_seed": int(seed),
            "n_chronics_scanned": int(len(selected_ids)),
            "chronics_ids_scanned": selected_ids,
            "snapshots_per_chronics_requested": int(snapshots_per_chronics),
            "n_snapshots_scanned": int(len(load_samples)),
            "stride": int(stride),
            "denominator": "sum(max(load_p_i, 0)) across all load IDs in each snapshot; negative loads treated as external injections and excluded from demand",
            "top_buses_requested": int(top_buses),
            "critical_weight": float(critical_weight),
            "selected_substation_ids_zero_based": selected_subids,
            "selected_load_ids_zero_based": selected_load_ids,
            "selected_buses": top_records,
            "ranking_file": str(ranking_path),
            "critical_loads_file": str(critical_path),
            "load_inventory_file": str(inventory_path),
            "elapsed_seconds": round(time.monotonic() - started, 2),
        }
        selected_buses_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print("[v3-critical-rank] selected top substations:", flush=True)
        for record in top_records:
            print(
                f"  rank={record['rank']} sub={record['substation_id_zero_based']} "
                f"name={record['substation_name']} mean_share={record['mean_share_of_total_load_pct']:.4f}% "
                f"mean_load={record['mean_bus_load_mw']:.3f} MW load_ids={record['load_ids']}",
                flush=True,
            )
        print(f"[v3-critical-rank] ranking={ranking_path.resolve()}", flush=True)
        print(f"[v3-critical-rank] critical config={critical_path.resolve()}", flush=True)
        print(f"[v3-critical-rank] report={selected_buses_path.resolve()}", flush=True)
        return payload
    finally:
        env.close()
