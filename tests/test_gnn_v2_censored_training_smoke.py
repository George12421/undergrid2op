import json
from pathlib import Path

import numpy as np

from causal36.gnn_train_v2 import train_gnn_v2
from causal36.gnn_compare_train_v2 import run_graph_comparison_v2


def _write_synthetic_pair(root: Path):
    rng = np.random.default_rng(73)
    n_nodes, n_features = 6, 6
    n_train, n_test = 36, 12
    A_phys = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    for i in range(n_nodes - 1):
        A_phys[i, i + 1] = A_phys[i + 1, i] = 1.0

    fault_ids = np.asarray([0, 1], dtype=np.int64)
    B05 = np.zeros((2, n_nodes, n_nodes), dtype=np.float32)
    B1 = np.zeros_like(B05)
    B05[:, 1, 0] = 0.4
    B05[:, 2, 1] = -0.3
    B1[:, 1, 0] = 0.8
    B1[:, 2, 1] = -0.6

    def make_dataset(n, mode, prefix):
        X = rng.normal(size=(n, n_nodes, n_features)).astype(np.float32)
        status = np.ones((n, n_nodes), dtype=np.uint8)
        classes = np.tile(np.asarray([0, 1, 2], dtype=np.int64), n // 3)
        y = np.tile(np.asarray([0, 1, 2], dtype=np.int64), n // 3)
        exact = np.ones(n, dtype=np.uint8)
        censored = np.zeros(n, dtype=np.uint8)
        censored[-1] = 1
        exact[-1] = 0
        groups = np.repeat(np.arange(n // 3), 3) if mode == "controlled" else np.arange(n)
        initial_fault = np.arange(n, dtype=np.int64) % 2
        causal_index = initial_fault.copy()
        chronic_ids = np.asarray([f"{prefix}_{i:03d}" for i in range(n)])
        path = root / f"{prefix}.npz"
        np.savez_compressed(
            path,
            X=X,
            line_status=status,
            y_failures=y,
            y_failures_pre_terminal=y,
            y_class=classes,
            y_reg_valid=exact,
            y_reg_censored=censored,
            terminal_emergency=(classes == 2).astype(np.uint8),
            max_depth_hit=censored,
            group_id=groups.astype(np.int64),
            chronic_id=chronic_ids,
            scenario_id=np.arange(n, dtype=np.int64),
            initial_fault=initial_fault,
            causal_index=causal_index,
            A_phys=A_phys,
            A_causal_bank=B05,
            causal_fault_ids=fault_ids,
            feature_names=np.asarray([f"f{i}" for i in range(n_features)]),
            dataset_mode=np.asarray(mode),
            target_definition=np.asarray(
                "target_schema_v2: synthetic exact targets and max-depth right-censored lower bounds"
            ),
            target_schema_version=np.asarray(2, dtype=np.int64),
        )
        return path

    train_path = make_dataset(n_train, "controlled", "train_chronic")
    test_path = make_dataset(n_test, "raw", "test_chronic")
    # Chronics must be disjoint; names already have different prefixes.

    # Supply the fault-specific matrix CSVs required by the four-graph comparator.
    for mask_name, bank in (("mask_0.5", B05), ("mask_1", B1)):
        folder = root / "causal_results_csv" / mask_name
        folder.mkdir(parents=True, exist_ok=True)
        for idx, fault_id in enumerate(fault_ids):
            np.savetxt(
                folder / f"causal_B_anomaly_F{fault_id:04d}.csv",
                bank[idx], delimiter=",",
            )
    return train_path, test_path


def test_dual_and_single_gat_train_with_censored_targets(tmp_path: Path):
    train_path, test_path = _write_synthetic_pair(tmp_path)

    metrics = train_gnn_v2(
        tmp_path,
        train_dataset=train_path,
        test_dataset=test_path,
        epochs=2,
        batch_size=9,
        hidden_dim=8,
        patience=2,
        seed=11,
        device="cpu",
    )
    assert metrics["target_schema_version"] == 2
    assert metrics["external_raw_chronics_test"]["n_regression_censored"] == 1
    assert metrics["external_raw_chronics_test"]["regression_censored"]["n"] == 1

    # The dual trainer writes the train/validation group split used by the GAT comparison.
    summary = run_graph_comparison_v2(
        tmp_path,
        train_dataset=train_path,
        test_dataset=test_path,
        metrics_path=tmp_path / "gnn_v2_metrics.json",
        result_dir=tmp_path / "graph_compare",
        graphs=["causal_mask05"],
        seeds=[13],
        epochs=2,
        batch_size=9,
        hidden_dim=8,
        patience=2,
        device_name="cpu",
    )
    assert summary["target_schema_version"] == 2
    run_metrics = json.loads(
        (tmp_path / "graph_compare" / "causal_mask05" / "seed_13" / "metrics.json")
        .read_text(encoding="utf-8")
    )
    assert run_metrics["external_raw_chronics_test"]["n_regression_censored"] == 1
