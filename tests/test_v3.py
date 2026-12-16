from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from causal36.risk_v3 import (
    estimate_unserved_load,
    classify_trip_indicator,
    classify_total_load_loss,
    combine_indicator_classes,
)
from causal36.cascade import build_tree_adaptive
from causal36.gnn_model_v3 import RiskDualGNNV3, RiskSingleGATV3
from causal36.gnn_train_v3 import train_gnn_v3


class FakeEnv:
    n_sub = 3
    n_line = 2
    n_load = 2
    n_gen = 1
    line_or_to_subid = np.asarray([0, 1])
    line_ex_to_subid = np.asarray([1, 2])
    load_to_subid = np.asarray([0, 2])
    gen_to_subid = np.asarray([0])


class FakeObs:
    def __init__(self, load_p, gen_p, load_bus=None, gen_bus=None, line_status=None):
        self.load_p = np.asarray(load_p, dtype=float)
        self.gen_p = np.asarray(gen_p, dtype=float)
        self.load_bus = np.asarray(load_bus if load_bus is not None else [1, 1], dtype=int)
        self.gen_bus = np.asarray(gen_bus if gen_bus is not None else [1], dtype=int)
        self.line_status = np.asarray(line_status if line_status is not None else [1, 1], dtype=bool)


def test_reference_load_is_used_for_disconnected_load():
    env = FakeEnv()
    reference = FakeObs([50, 50], [100])
    # Grid2Op may expose zero terminal load_p after a load has disconnected.
    terminal = FakeObs([50, 0], [100], load_bus=[1, -1])
    result = estimate_unserved_load(env, terminal, reference, [1], {1: 2.0})
    assert result["total_load_loss_mw"] == 50.0
    assert result["total_load_loss_fraction"] == 0.5
    assert result["critical_load_loss_mw"] == 50.0
    assert result["critical_load_loss_fraction"] == 1.0
    assert result["critical_load_indicator_class"] == 2
    assert result["critical_load_details"][0]["disconnected"] is True


def test_component_deficit_and_three_indicator_or_rules():
    env = FakeEnv()
    reference = FakeObs([50, 50], [60])
    terminal = FakeObs([50, 50], [60])
    result = estimate_unserved_load(env, terminal, reference, [1], {1: 2.0})
    assert result["total_load_loss_mw"] == 50.0
    assert result["total_load_loss_fraction"] == 0.5
    assert result["critical_load_loss_mw"] == 50.0
    assert result["critical_load_loss_fraction"] == 1.0
    assert result["critical_load_indicator_class"] == 2

    assert classify_trip_indicator(0, "no_overload") == 0
    assert classify_trip_indicator(1, "no_overload") == 1
    assert classify_trip_indicator(2, "no_overload") == 2
    assert classify_trip_indicator(1, "candidate_would_island") == 2

    assert classify_total_load_loss(0.0) == 0
    assert classify_total_load_loss(0.0000005) == 0
    assert classify_total_load_loss(0.001) == 1
    assert classify_total_load_loss(0.049999) == 1
    assert classify_total_load_loss(0.05) == 2

    assert combine_indicator_classes([0, 0, 2], [1, 1, 1]) == (2, 1)
    assert combine_indicator_classes([1, 0, 0], [1, 1, 1]) == (1, 1)
    assert combine_indicator_classes([0, -1, 0], [1, 0, 1]) == (-1, 0)
    # A known emergency confirms the final OR class even when another indicator is censored.
    assert combine_indicator_classes([2, -1, -1], [1, 0, 0]) == (2, 1)


def test_adaptive_tree_retries_larger_caps():
    calls = []

    def fake_build_tree(env, baseline, fault, *, max_depth, max_leaves,
                        overload_threshold, include_terminal_observation=False):
        calls.append(max_leaves)
        return ([{"failures": [fault], "termination": "no_overload"}],
                max_leaves < 900)

    with patch("causal36.cascade.build_tree", side_effect=fake_build_tree):
        leaves, truncated, cap, attempts = build_tree_adaptive(
            object(), object(), 0, max_depth=11,
            initial_max_leaves=100, max_leaves_ceiling=1000,
        )
    assert calls == [100, 300, 900]
    assert not truncated
    assert cap == 900
    assert attempts == [100, 300, 900]


def test_v3_models_output_shapes():
    x = torch.randn(4, 7, 6)
    A = torch.eye(7)
    bank = torch.stack([A, A, A])
    dual = RiskDualGNNV3(in_dim=6, hidden_dim=8)
    pred, indicator_logits = dual(x, A, bank[torch.tensor([0, 1, 2, 0])])
    assert pred.shape == (4, 3)
    assert indicator_logits.shape == (4, 3, 3)
    single = RiskSingleGATV3(in_dim=6, hidden_dim=8)
    pred2, indicator_logits2 = single(x, A)
    assert pred2.shape == (4, 3)
    assert indicator_logits2.shape == (4, 3, 3)


def test_v3_dual_gnn_uses_sample_specific_causal_graphs_and_backpropagates():
    from causal36.gnn_train_v3 import _normalise_adj

    torch.manual_seed(23)
    n_nodes, n_features = 5, 7
    model = RiskDualGNNV3(in_dim=n_features, hidden_dim=8, dropout=0.0)
    model.eval()

    # Identical node features isolate the effect of selecting a different
    # fault-specific causal matrix for each sample in the same mini-batch.
    x_one = torch.randn(1, n_nodes, n_features)
    x = x_one.repeat(2, 1, 1)
    a_phys = torch.eye(n_nodes)
    b_fault_2 = torch.zeros(n_nodes, n_nodes)
    b_fault_5 = torch.zeros(n_nodes, n_nodes)
    b_fault_2[1, 0] = 0.8   # line 0 -> line 1
    b_fault_5[3, 4] = -0.7  # negative influence: line 4 -> line 3
    bank = torch.stack([b_fault_2, b_fault_5])
    a_causal = _normalise_adj(bank, signed=True, device=torch.device("cpu"))

    pred, logits = model(x, a_phys, a_causal)
    pred_swapped, logits_swapped = model(x, a_phys, a_causal.flip(0))
    assert pred.shape == (2, 3)
    assert logits.shape == (2, 3, 3)
    assert torch.isfinite(pred).all() and torch.isfinite(logits).all()
    # Swapping the per-sample causal matrices swaps the outputs for identical
    # observations, proving that the causal bank is not averaged/shared.
    assert torch.allclose(pred[0], pred_swapped[1], atol=1e-6)
    assert torch.allclose(pred[1], pred_swapped[0], atol=1e-6)
    assert torch.allclose(logits[0], logits_swapped[1], atol=1e-6)
    assert torch.allclose(logits[1], logits_swapped[0], atol=1e-6)

    loss = pred.square().mean() + logits.square().mean()
    loss.backward()
    for parameter in (
        model.causal1.feature_linear.weight,
        model.causal2.feature_linear.weight,
    ):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0


def test_dual_graph_controls_are_parameter_matched_and_shuffle_fault_mapping():
    from causal36.gnn_train_v3 import _load_dual_adjacencies, _normalise_adj

    n = 4
    a_phys = np.zeros((n, n), dtype=np.float32)
    a_phys[0, 1] = a_phys[1, 0] = 1.0
    b0 = np.zeros((n, n), dtype=np.float32)
    b1 = np.zeros((n, n), dtype=np.float32)
    b0[1, 0] = 0.8
    b1[3, 2] = -0.6
    bank = np.stack([b0, b1])
    train = {"A_phys": a_phys, "A_causal_bank": bank}
    device = torch.device("cpu")

    phys, physical_control = _load_dual_adjacencies(
        "dual_physical_control", train, device
    )
    expected_physical = _normalise_adj(
        np.repeat(a_phys[None, :, :], 2, axis=0),
        signed=False, device=device,
    )
    assert phys.shape == (n, n)
    assert physical_control.shape == (2, n, n)
    assert torch.allclose(physical_control, expected_physical)
    assert torch.allclose(physical_control[0], physical_control[1])

    _, shuffled = _load_dual_adjacencies("dual_causal_shuffled", train, device)
    expected_shuffled = _normalise_adj(
        np.roll(bank, shift=1, axis=0), signed=True, device=device
    )
    assert torch.allclose(shuffled, expected_shuffled)
    assert not torch.allclose(shuffled[0], shuffled[1])


def _write_synthetic(path: Path, *, n: int, prefix: str, mode: str):
    rng = np.random.default_rng(13 if prefix == "train" else 17)
    n_nodes, n_features, n_faults = 6, 6, 3
    X = rng.normal(size=(n, n_nodes, n_features)).astype(np.float32)
    line_status = np.ones((n, n_nodes), dtype=np.uint8)
    targets = np.zeros((n, 3), dtype=np.float32)
    targets[:, 0] = rng.integers(0, 4, size=n)
    targets[:, 1] = rng.uniform(0, 0.5, size=n)
    targets[:, 2] = rng.uniform(0, 0.5, size=n)
    valid = np.ones((n, 3), dtype=np.uint8)
    censored = np.zeros((n, 3), dtype=np.uint8)
    indicator_classes = rng.integers(0, 3, size=(n, 3), dtype=np.int8)
    indicator_valid = np.ones((n, 3), dtype=np.uint8)
    cls = indicator_classes.max(axis=1).astype(np.int64)
    group = np.repeat(np.arange(5), n // 5)
    if len(group) < n:
        group = np.concatenate([group, np.full(n-len(group), 4)])
    faults = rng.integers(0, n_faults, size=n)
    A = np.ones((n_nodes, n_nodes), dtype=np.float32) - np.eye(n_nodes, dtype=np.float32)
    bank = np.stack([A, A, A], axis=0)
    np.savez_compressed(
        path, X=X, line_status=line_status, y_targets=targets,
        y_target_valid=valid, y_target_censored=censored,
        y_risk_class=cls, y_class_valid=np.ones(n, dtype=np.uint8),
        y_indicator_classes=indicator_classes,
        y_indicator_class_valid=indicator_valid,
        group_id=group.astype(np.int64),
        chronic_id=np.asarray([f"{prefix}_chronic_{g}" for g in group]),
        initial_fault=faults.astype(np.int64),
        causal_index=faults.astype(np.int64),
        A_phys=A, A_causal_bank=bank,
        causal_fault_ids=np.arange(n_faults, dtype=np.int64),
        feature_names=np.asarray(["p", "q", "v", "theta", "margin", "fault"]),
        target_names=np.asarray(["trip_count", "load_loss_fraction", "critical_loss_fraction"]),
        dataset_mode=np.asarray(mode), task=np.asarray("cascade"),
        target_schema_version=np.asarray(4, dtype=np.int64),
        critical_loads_configured=np.asarray(1, dtype=np.uint8),
    )


def test_v3_training_saves_curves(tmp_path):
    train_path = tmp_path / "train.npz"
    test_path = tmp_path / "test.npz"
    _write_synthetic(train_path, n=25, prefix="train", mode="controlled")
    _write_synthetic(test_path, n=10, prefix="test", mode="raw")
    metrics = train_gnn_v3(
        tmp_path, task="cascade", graph="dual",
        train_dataset=train_path, test_dataset=test_path,
        epochs=2, batch_size=5, hidden_dim=8, patience=2,
        seed=4, device="cpu",
    )
    result = tmp_path / "gnn_v3_results" / "cascade" / "dual" / "seed_4"
    assert metrics["n_external_test"] == 10
    assert metrics["n_parameters"] > 0
    assert metrics["trainable_parameters"] == metrics["n_parameters"]
    assert metrics["inference_ms_per_sample"] > 0
    assert metrics["inference_samples_per_second"] > 0
    assert "risk_classification" in metrics
    assert "indicator_classification" in metrics
    assert (result / "training_loss_curve.png").exists()
    assert (result / "target_loss_curves.png").exists()
    assert (result / "external_test_predictions.csv").exists()
    assert (result / "test_risk_confusion_matrix.png").exists()

    # Both parameter-matched controls must pass through the same dual-model
    # training/evaluation path, with exactly the same trainable parameter count.
    for control_graph in ("dual_physical_control", "dual_causal_shuffled"):
        control_metrics = train_gnn_v3(
            tmp_path, task="cascade", graph=control_graph,
            train_dataset=train_path, test_dataset=test_path,
            epochs=1, batch_size=5, hidden_dim=8, patience=1,
            seed=4, device="cpu",
        )
        assert control_metrics["n_parameters"] == metrics["n_parameters"]
        assert control_metrics["inference_ms_per_sample"] > 0
