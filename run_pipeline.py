#!/usr/bin/env python3
"""Grid2Op-36 V3 pipeline: causal discovery, paired operating conditions,
adaptive cascade trees, ten-step Chronics rollouts and three-indicator non-compensatory risk prediction.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from causal36.common import DEFAULT_ENV, create_env, reset_env, validate_grid, create_metadata_files
from causal36.collect import run_collection
from causal36.fit import fit_all
from causal36.evaluate import evaluate, evaluate_kappa_sweep
from causal36.chronics_split import make_month_stratified_split, load_chronics_split


def add_common(parser):
    parser.add_argument("--out", type=Path, default=Path("output_v3"))
    parser.add_argument("--env", default=DEFAULT_ENV)
    parser.add_argument("--expected-sub", type=int, default=36)
    parser.add_argument("--expected-line", type=int, default=59)


def _copy_verified(src: Path, dst: Path):
    if not src.exists():
        raise FileNotFoundError(src)
    if dst.exists():
        if src.is_dir():
            src_files = sorted(p.relative_to(src) for p in src.rglob("*") if p.is_file())
            dst_files = sorted(p.relative_to(dst) for p in dst.rglob("*") if p.is_file())
            if src_files != dst_files:
                raise FileExistsError(f"Destination contains different files: {dst}")
            for rel in src_files:
                if (src / rel).read_bytes() != (dst / rel).read_bytes():
                    raise FileExistsError(f"Destination differs from source at {dst / rel}")
        elif src.read_bytes() != dst.read_bytes():
            raise FileExistsError(f"Destination differs from source: {dst}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst)
    else:
        shutil.copy2(src, dst)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Grid2Op-36 V3.4: causal priors + three-indicator non-compensatory risk"
    )
    subs = parser.add_subparsers(dest="cmd", required=True)

    p = subs.add_parser("inspect", help="检查36节点环境并导出网架元数据")
    add_common(p)

    p = subs.add_parser("collect", help="采集 N-1 配对异常矩阵，为因果发现准备数据")
    add_common(p)
    p.add_argument("--samples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--chronic-id", default=None)
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--max-faults", type=int, default=None)
    p.add_argument("--load-range", type=float, nargs=2, default=(0.9, 1.1))
    p.add_argument("--renew-range", type=float, nargs=2, default=(0.0, 1.0))
    p.add_argument("--load-jitter", type=float, default=0.05)
    p.add_argument("--renew-jitter", type=float, default=0.20)

    p = subs.add_parser("fit", help="从异常矩阵执行逐初始故障的因果发现")
    add_common(p)
    p.add_argument("--masks", type=float, nargs="+", default=[0.5, 1.0])
    p.add_argument("--iterations", type=int, default=500)
    p.add_argument("--threshold", type=float, default=0.02)
    p.add_argument("--min-samples", type=int, default=177)
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--plots", action="store_true")

    p = subs.add_parser("evaluate", help="C-Path因果路径命中率评估")
    add_common(p)
    p.add_argument("--mask", type=float, default=0.5)
    p.add_argument("--kappa", type=float, default=0.3)
    p.add_argument("--hops", type=int, default=3)
    p.add_argument("--edge-threshold", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=2025)
    p.add_argument("--progress-every", type=int, default=500)
    p.add_argument("--progress-seconds", type=float, default=2.0)

    p = subs.add_parser("sweep", help="固定mask，一次评估多个kappa并绘制曲线")
    add_common(p)
    p.add_argument("--mask", type=float, default=0.5)
    p.add_argument("--kappas", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.4, 0.5])
    p.add_argument("--hops", type=int, default=3)
    p.add_argument("--edge-threshold", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=2025)
    p.add_argument("--progress-every", type=int, default=500)
    p.add_argument("--progress-seconds", type=float, default=2.0)

    p = subs.add_parser("make-chronics-split", help="按月份分层划分Chronics")
    add_common(p)
    p.add_argument("--chronics-dir", type=Path, default=None)
    p.add_argument("--test-per-month", type=int, default=16)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--split-file", type=Path, default=None)

    p = subs.add_parser("v3-prepare", help="从V2输出复制因果矩阵、网架元数据和Chronics划分")
    add_common(p)
    p.add_argument("--source-out", type=Path, default=Path("output/gnn_v2_expanded"))
    p.add_argument("--source-split", type=Path, default=None)

    p = subs.add_parser("v3-inspect-loads", help="导出37个负荷清单和关键负荷配置模板")
    add_common(p)

    p = subs.add_parser("v3-rank-critical-loads", help="按训练Chronics平均母线负荷占比选出前K个关键负荷母线")
    add_common(p)
    p.add_argument("--split-file", type=Path, required=True)
    p.add_argument("--split", choices=["train", "test"], default="train")
    p.add_argument("--max-chronics", type=int, default=100)
    p.add_argument("--snapshots-per-chronics", type=int, default=5)
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--top-buses", type=int, default=6)
    p.add_argument("--critical-weight", type=float, default=1.0)
    p.add_argument("--overwrite-critical-loads", action="store_true")

    p = subs.add_parser("v3-scan-conditions", help="扫描负荷×新能源工况的可行性，推荐共同可行矩阵")
    add_common(p)
    p.add_argument("--split-file", type=Path, required=True)
    p.add_argument("--split", choices=["train", "test"], default="train")
    p.add_argument("--load-factors", type=float, nargs="+", default=[0.8, 1.0, 1.2])
    p.add_argument("--renew-shares", type=float, nargs="+",
                   default=[0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50])
    p.add_argument("--max-chronics", type=int, default=30)
    p.add_argument("--snapshots-per-chronics", type=int, default=3)
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--min-feasibility-ratio", type=float, default=0.70)

    p = subs.add_parser("v3-data", help="生成V3十轮级联或十步Chronics数据集")
    add_common(p)
    p.add_argument("--task", choices=["cascade", "chronics"], required=True)
    p.add_argument("--mode", choices=["controlled", "raw"], required=True)
    p.add_argument("--split-file", type=Path, required=True)
    p.add_argument("--split", choices=["train", "test"], required=True)
    p.add_argument("--samples", type=int, default=384,
                   help="目标基础快照数；每个Chronics可抽取多个时间点，不是最终NPZ行数")
    p.add_argument("--episodes", type=int, default=0,
                   help="0表示遍历所选split中的全部Chronics")
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--faults-per-snapshot", type=int, default=4)
    p.add_argument("--all-faults", action="store_true")
    p.add_argument("--load-factors", type=float, nargs="+", default=[0.8, 1.0, 1.2])
    p.add_argument("--renew-shares", type=float, nargs="+", default=[0.1, 0.2, 0.3])
    p.add_argument("--condition-file", type=Path, default=None)
    p.add_argument("--mask", type=float, default=0.5)
    p.add_argument("--causal-topk", type=int, default=8)
    p.add_argument("--max-depth", type=int, default=11,
                   help="初始故障+10轮传播，故障路径总长度设为11")
    p.add_argument("--initial-max-leaves", type=int, default=100)
    p.add_argument("--max-leaves-ceiling", type=int, default=3000)
    p.add_argument("--rho-threshold", type=float, default=1.0)
    p.add_argument("--horizon", type=int, default=10,
                   help="task=chronics时，初始故障后推进的Grid2Op时间步数")
    p.add_argument("--critical-loads", type=Path, default=None)
    p.add_argument("--trip-reference", type=float, default=10.0,
                   help="Deprecated compatibility option; not used by V3.4 risk labels")
    p.add_argument("--total-load-emergency-threshold", type=float, default=0.05,
                   help="Total load-loss emergency threshold as a fraction (default 5%%)")
    p.add_argument("--max-faults", type=int, default=None)
    p.add_argument("--dataset-name", default=None)

    p = subs.add_parser(
        "v3-relabel-cascade",
        help="复用已有A1/A2的X和图结构，仅重放级联树并按V3.4三指标OR规则重算标签",
    )
    add_common(p)
    p.add_argument("--input-dataset", type=Path, required=True)
    p.add_argument("--output-dataset", type=Path, required=True)
    p.add_argument("--critical-loads", type=Path, required=True)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--max-depth", type=int, default=11)
    p.add_argument("--initial-max-leaves", type=int, default=100)
    p.add_argument("--max-leaves-ceiling", type=int, default=3000)
    p.add_argument("--rho-threshold", type=float, default=1.0)
    p.add_argument("--total-load-emergency-threshold", type=float, default=0.05)
    p.add_argument("--skip-feature-check", action="store_true",
                   help="不建议使用；跳过回放特征与原NPZ的一致性检查")
    p.add_argument("--feature-atol", type=float, default=2e-3)
    p.add_argument("--progress-every", type=int, default=100)

    p = subs.add_parser("v3-train", help="训练V3多任务风险GNN并输出训练曲线和测试图")
    add_common(p)
    p.add_argument("--task", choices=["cascade", "chronics"], required=True)
    p.add_argument("--graph", choices=[
        "dual", "dual_physical_control", "dual_causal_shuffled",
        "causal_unmasked", "causal_mask05", "physical", "fully_connected"
    ], default="dual")
    p.add_argument("--train-dataset", type=Path, required=True)
    p.add_argument("--test-dataset", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--device", default="auto")
    p.add_argument("--result-dir", type=Path, default=None)

    p = subs.add_parser("v3-compare", help="图结构对比及参数匹配双分支控制的多随机种子比较")
    add_common(p)
    p.add_argument("--task", choices=["cascade", "chronics"], required=True)
    p.add_argument("--train-dataset", type=Path, required=True)
    p.add_argument("--test-dataset", type=Path, required=True)
    p.add_argument("--graphs", nargs="+", choices=[
        "causal_unmasked", "causal_mask05", "physical", "fully_connected",
        "dual", "dual_physical_control", "dual_causal_shuffled"
    ], default=["causal_unmasked", "causal_mask05", "physical", "fully_connected"])
    p.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028, 2029, 2030])
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--device", default="auto")

    return parser


def run():
    parser = build_parser()
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    if a.cmd == "inspect":
        env = create_env(a.env)
        try:
            validate_grid(env, a.expected_sub, a.expected_line)
            obs = reset_env(env, 2027)
            meta = create_metadata_files(a.out, env, obs)
            print(json.dumps({
                k: meta[k] for k in (
                    "env_name", "n_sub", "n_line", "n_gen",
                    "renewable_gen_ids", "valid_non_islanding_faults",
                )
            }, ensure_ascii=False, indent=2))
        finally:
            env.close()

    elif a.cmd == "collect":
        run_collection(
            a.out, env_name=a.env, expected_sub=a.expected_sub,
            expected_line=a.expected_line, samples=a.samples, seed=a.seed,
            chronic_id=a.chronic_id, stride=a.stride, max_faults=a.max_faults,
            load_bounds=tuple(a.load_range), renew_bounds=tuple(a.renew_range),
            load_jitter=a.load_jitter, renew_jitter=a.renew_jitter,
        )

    elif a.cmd == "fit":
        fit_all(
            a.out, a.masks, iterations=a.iterations, threshold=a.threshold,
            seed=a.seed, min_samples=a.min_samples, make_plots=a.plots,
        )

    elif a.cmd == "evaluate":
        evaluate(
            a.out, mask=a.mask, fraction=a.kappa, hops=a.hops,
            edge_threshold=a.edge_threshold, seed=a.seed,
            progress_every=a.progress_every, progress_seconds=a.progress_seconds,
        )

    elif a.cmd == "sweep":
        evaluate_kappa_sweep(
            a.out, mask=a.mask, fractions=a.kappas, hops=a.hops,
            edge_threshold=a.edge_threshold, seed=a.seed,
            progress_every=a.progress_every, progress_seconds=a.progress_seconds,
        )

    elif a.cmd == "make-chronics-split":
        split_path = a.split_file or (a.out / "chronics_split_v3.json")
        payload = make_month_stratified_split(
            a.env, split_path, chronics_dir=a.chronics_dir,
            seed=a.seed, test_per_group=a.test_per_month,
        )
        print(
            f"[v3-split] saved={split_path}; total={payload['n_total']}; "
            f"train={payload['n_train']}; test={payload['n_test']}",
            flush=True,
        )

    elif a.cmd == "v3-prepare":
        source_out = Path(a.source_out)
        source_split = a.source_split
        if source_split is None:
            candidates = [
                source_out / "chronics_split_expanded.json",
                source_out / "chronics_split.json",
            ]
            source_split = next((p for p in candidates if p.is_file()), None)
        if source_split is None or not Path(source_split).is_file():
            parser.error("找不到V2 Chronics划分文件；请通过 --source-split 指定。")
        for name in ("mask_0.5", "mask_1"):
            src = source_out / "causal_results_csv" / name
            dst = a.out / "causal_results_csv" / name
            _copy_verified(src, dst)
        meta = source_out / "grid_metadata.json"
        if meta.exists():
            _copy_verified(meta, a.out / "grid_metadata.json")
        split_target = a.out / "chronics_split_v3.json"
        _copy_verified(Path(source_split), split_target)
        print(f"[v3-prepare] output={a.out.resolve()}", flush=True)
        print(f"[v3-prepare] split={split_target.resolve()}", flush=True)
        print("[v3-prepare] copied mask_0.5, mask_1 and grid metadata; V2 untouched.", flush=True)

    elif a.cmd == "v3-inspect-loads":
        from causal36.load_inventory_v3 import inspect_loads_v3
        inspect_loads_v3(a.out, a.env)

    elif a.cmd == "v3-rank-critical-loads":
        from causal36.critical_loads_v3 import rank_critical_loads_v3
        rank_critical_loads_v3(
            a.out, env_name=a.env, split_file=a.split_file, split=a.split,
            max_chronics=a.max_chronics, snapshots_per_chronics=a.snapshots_per_chronics,
            stride=a.stride, seed=a.seed, top_buses=a.top_buses,
            critical_weight=a.critical_weight,
            overwrite_critical_loads=a.overwrite_critical_loads,
        )

    elif a.cmd == "v3-scan-conditions":
        from causal36.conditions_v3 import scan_condition_feasibility
        scan_condition_feasibility(
            a.out, env_name=a.env, split_file=a.split_file, split=a.split,
            load_factors=tuple(a.load_factors), renewable_shares=tuple(a.renew_shares),
            max_chronics=a.max_chronics, snapshots_per_chronics=a.snapshots_per_chronics,
            stride=a.stride, seed=a.seed,
            min_feasibility_ratio=a.min_feasibility_ratio,
        )

    elif a.cmd == "v3-data":
        from causal36.gnn_data_v3 import build_gnn_dataset_v3
        build_gnn_dataset_v3(
            a.out, task=a.task, mode=a.mode, env_name=a.env,
            split_file=a.split_file, split=a.split, samples=a.samples,
            episodes=a.episodes, seed=a.seed, stride=a.stride,
            faults_per_snapshot=a.faults_per_snapshot, all_faults=a.all_faults,
            load_factors=tuple(a.load_factors), renewable_shares=tuple(a.renew_shares),
            condition_file=a.condition_file, mask=a.mask, causal_topk=a.causal_topk,
            max_depth=a.max_depth, initial_max_leaves=a.initial_max_leaves,
            max_leaves_ceiling=a.max_leaves_ceiling,
            overload_threshold=a.rho_threshold, horizon=a.horizon,
            critical_loads_file=a.critical_loads or (a.out / "critical_loads.csv"),
            trip_reference=a.trip_reference,
            total_load_emergency_threshold=a.total_load_emergency_threshold,
            max_faults=a.max_faults, dataset_name=a.dataset_name,
        )

    elif a.cmd == "v3-relabel-cascade":
        from causal36.relabel_v3 import relabel_cascade_dataset
        summary = relabel_cascade_dataset(
            a.input_dataset, a.output_dataset, env_name=a.env,
            critical_loads_file=a.critical_loads, seed=a.seed,
            max_depth=a.max_depth, initial_max_leaves=a.initial_max_leaves,
            max_leaves_ceiling=a.max_leaves_ceiling,
            overload_threshold=a.rho_threshold,
            total_load_emergency_threshold=a.total_load_emergency_threshold,
            verify_features=not a.skip_feature_check,
            feature_atol=a.feature_atol, progress_every=a.progress_every,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

    elif a.cmd == "v3-train":
        from causal36.gnn_train_v3 import train_gnn_v3
        train_gnn_v3(
            a.out, task=a.task, graph=a.graph,
            train_dataset=a.train_dataset, test_dataset=a.test_dataset,
            epochs=a.epochs, batch_size=a.batch_size, hidden_dim=a.hidden_dim,
            learning_rate=a.learning_rate, dropout=a.dropout,
            patience=a.patience, seed=a.seed, device=a.device,
            result_dir=a.result_dir,
        )

    elif a.cmd == "v3-compare":
        from causal36.gnn_train_v3 import run_gnn_comparison_v3
        result = run_gnn_comparison_v3(
            a.out, task=a.task, train_dataset=a.train_dataset,
            test_dataset=a.test_dataset, graphs=tuple(a.graphs), seeds=tuple(a.seeds),
            epochs=a.epochs, batch_size=a.batch_size, hidden_dim=a.hidden_dim,
            learning_rate=a.learning_rate, dropout=a.dropout,
            patience=a.patience, device=a.device,
        )
        print(f"[v3-compare] summary -> {result['result_dir']}", flush=True)


if __name__ == "__main__":
    run()
