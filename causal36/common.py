"""Common I/O and Grid2Op-specific helpers.

IMPORTANT: line IDs in all outputs are zero-based Grid2Op indices; never merge
parallel physical lines. B[i,j] = the causal influence of line j on line i.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import networkx as nx

DEFAULT_ENV = os.getenv("GRID2OP_ENV", r"C:\Users\lw\data_grid2op\l2rpn_neurips_2020_track1_small\l2rpn_neurips_2020_track1_small")


def create_env(name: str = DEFAULT_ENV):
    try:
        import grid2op
        from lightsim2grid import LightSimBackend
    except ImportError as exc:
        raise RuntimeError("请先安装 requirements.txt：pip install -r requirements.txt") from exc
    return grid2op.make(name, backend=LightSimBackend())


def reset_env(env, seed: int, chronic_id: str | None = None):
    options = {"time serie id": chronic_id} if chronic_id is not None else None
    return env.reset(seed=seed, options=options)


def validate_grid(env, expected_sub: int = 36, expected_line: int = 59):
    if bool(getattr(env.parameters, "ENV_DC", False)):
        raise ValueError("当前 Grid2Op ENV_DC=True，但项目要求 AC 潮流，请切换为 AC")
    if int(env.n_sub) != expected_sub or int(env.n_line) != expected_line:
        raise ValueError(
            f"环境不匹配：{env.n_sub} 个变电站、{env.n_line} 条线路；"
            f"项目预期 {expected_sub} 个变电站、{expected_line} 条线路。"
            " 若明确使用其他系统，请通过检查元数据后修改 --expected-sub/--expected-line。"
        )


def line_graph(env_or_meta) -> nx.MultiGraph:
    """Undirected physical connectivity, with one edge per Grid2Op line ID."""
    if isinstance(env_or_meta, dict):
        n_sub = int(env_or_meta["n_sub"])
        source = np.asarray(env_or_meta["line_or_to_subid"], int)
        target = np.asarray(env_or_meta["line_ex_to_subid"], int)
        line_status = np.ones(len(source), dtype=bool)
    else:
        n_sub = int(env_or_meta.n_sub)
        source = np.asarray(env_or_meta.line_or_to_subid, int)
        target = np.asarray(env_or_meta.line_ex_to_subid, int)
        line_status = np.ones(len(source), dtype=bool)
    graph = nx.MultiGraph()
    graph.add_nodes_from(range(n_sub))
    for i, (u, v) in enumerate(zip(source, target)):
        if line_status[i]:
            graph.add_edge(int(u), int(v), key=int(i), line_id=int(i))
    return graph


def check_non_islanding(graph: nx.MultiGraph, line_id: int) -> bool:
    """Return True when removing this one physical line creates no NEW islands."""
    g = graph.copy()
    before = nx.number_connected_components(g)
    for u, v, key in list(g.edges(keys=True)):
        if key == line_id:
            g.remove_edge(u, v, key=key)
            break
    else:
        raise ValueError(f"unknown line id {line_id}")
    return nx.number_connected_components(g) == before


def line_adjacency(env_or_meta):
    """Line-to-line adjacency, 1 iff two DISTINCT lines share a substation."""
    if isinstance(env_or_meta, dict):
        a = np.asarray(env_or_meta["line_or_to_subid"], int)
        b = np.asarray(env_or_meta["line_ex_to_subid"], int)
    else:
        a = np.asarray(env_or_meta.line_or_to_subid, int)
        b = np.asarray(env_or_meta.line_ex_to_subid, int)
    shared = ((a[:, None] == a[None, :]) | (a[:, None] == b[None, :]) |
              (b[:, None] == a[None, :]) | (b[:, None] == b[None, :]))
    np.fill_diagonal(shared, False)
    return shared.astype(np.uint8)


def meta_from_env(env, obs) -> dict[str, Any]:
    n = int(env.n_line)
    graph = line_graph(env)
    names = [str(x) for x in env.name_line]
    renew = getattr(env, "gen_renewable", np.zeros(env.n_gen, bool))
    return {
        "env_name": str(getattr(env, "name", DEFAULT_ENV)),
        "n_sub": int(env.n_sub), "n_line": n, "n_gen": int(env.n_gen),
        "line_id_convention": "zero-based Grid2Op line ID; no parallel-line merging",
        "line_names": names,
        "line_or_to_subid": np.asarray(env.line_or_to_subid, int).tolist(),
        "line_ex_to_subid": np.asarray(env.line_ex_to_subid, int).tolist(),
        "valid_non_islanding_faults": [i for i in range(n) if check_non_islanding(graph, i)],
        "generator_names": [str(x) for x in env.name_gen],
        "renewable_gen_ids": np.flatnonzero(np.asarray(renew, bool)).tolist(),
        "capacity_definition": "sqrt(3)*min(V_or_kV,V_ex_kV)*thermal_limit_A/1000; MVA≈MW at unity power factor",
        "causal_orientation": "B[i,j]: line j -> line i",
    }


def save_json(path: Path, payload: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, allow_nan=False)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv_no_header(path: Path, arr: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, np.asarray(arr), delimiter=",", fmt="%.11g")


def read_square_matrix(path: Path, n: int) -> np.ndarray:
    mat = np.loadtxt(path, delimiter=",", ndmin=2)
    if mat.shape != (n, n) or not np.isfinite(mat).all():
        raise ValueError(f"{path}: matrix shape {mat.shape}, expected {(n,n)} and finite")
    return mat


def thermal_capacity_mw(obs):
    """Approximate MW bound from 3-phase current limit and terminal kV.

    This is an apparent-power capacity (MVA) proxy assuming |power factor|=1;
    NOT a measured active-power limit. It is held FIXED for a paired scenario.
    """
    i_max = np.asarray(obs.thermal_limit, dtype=float)
    v_or = np.asarray(obs.v_or, dtype=float)
    v_ex = np.asarray(obs.v_ex, dtype=float)
    valid_v = np.where((v_or > 0) & (v_ex > 0), np.minimum(v_or, v_ex), np.maximum(v_or, v_ex))
    out = np.sqrt(3.0) * valid_v * i_max / 1000.0
    if np.any(~np.isfinite(out) | (out <= 1e-8)):
        raise ValueError("Invalid thermal limits / voltages; cannot build normalized anomaly S")
    return out


def abs_active_flows(obs):
    """Power |P_or| in MW; one value per Grid2Op line."""
    return np.abs(np.asarray(obs.p_or, dtype=float))


def anomaly(prev_obs, next_obs, capacity_mw):
    """Paper eq.(2): S=(|P_next|-|P_prev|)/P_max in a paired state."""
    a = abs_active_flows(next_obs) - abs_active_flows(prev_obs)
    cap = np.asarray(capacity_mw, float)
    if a.shape != cap.shape:
        raise ValueError("power/capacity dimensions do not match")
    out = a / cap
    if not np.isfinite(out).all():
        raise ValueError("nonfinite anomaly values")
    return out


def action_disconnect(env, line_id: int):
    act = env.action_space()
    act.set_line_status = [(int(line_id), -1)]
    return act


def create_metadata_files(outdir: Path, env, obs):
    outdir.mkdir(parents=True, exist_ok=True)
    meta = meta_from_env(env, obs)
    save_json(outdir / "grid_metadata.json", meta)
    write_csv_no_header(outdir / "physical_line_topology.csv", line_adjacency(meta))
    with (outdir / "lines.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["line_id_zero_based", "name", "origin_sub_zero_based", "extremity_sub_zero_based", "eligible_non_islanding"])
        eligible = set(meta["valid_non_islanding_faults"])
        for i, name in enumerate(meta["line_names"]):
            w.writerow([i, name, meta["line_or_to_subid"][i], meta["line_ex_to_subid"][i], int(i in eligible)])
    return meta
