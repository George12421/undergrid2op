"""Offline smoke tests for GNN Stage 2; no Grid2Op environment is required."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError:  # Keep causal-only tests usable without the optional GNN dependency.
    torch = None

from causal36.gnn_data import _extract_features, _add_initial_fault_feature, _update_failed_line_mask


class FakeObs:
    def __init__(self):
        self.line_status = np.array([True, False, True])
        self.p_or = np.array([12.0, np.nan, -3.0])
        self.q_or = np.array([4.0, np.nan, 1.0])
        self.v_or = np.array([220.0, np.nan, 110.0])
        self.theta_or = np.array([1.2, np.nan, -0.4])
        self.rho = np.array([0.8, 0.0, 1.1])


class GNNStage2Test(unittest.TestCase):
    def test_feature_extraction_keeps_five_features_and_status(self):
        X, status = _extract_features(FakeObs())
        self.assertEqual(X.shape, (3, 5))
        self.assertEqual(status.tolist(), [1, 0, 1])
        self.assertTrue(np.isfinite(X).all())
        self.assertAlmostEqual(float(X[0, 4]), 0.2, places=6)
        self.assertAlmostEqual(float(X[1, 4]), 0.0, places=6)
        self.assertAlmostEqual(float(X[2, 4]), -0.1, places=6)

    def test_initial_fault_marker_is_one_hot_and_does_not_change_base_features(self):
        base = np.zeros((4, 5), dtype=np.float32)
        base[:, 0] = np.arange(4, dtype=np.float32)
        X = _add_initial_fault_feature(base, 2)
        self.assertEqual(X.shape, (4, 6))
        self.assertTrue(np.array_equal(X[:, :5], base))
        self.assertEqual(X[:, 5].tolist(), [0.0, 0.0, 1.0, 0.0])

    def test_failure_count_tracks_distinct_new_lines_not_step_count(self):
        ever = np.zeros(4, dtype=bool)
        s0 = np.array([1, 1, 1, 1], dtype=bool)
        s1 = np.array([1, 0, 1, 1], dtype=bool)
        ever = _update_failed_line_mask(ever, s0, s1)
        # A reconnect followed by another trip must not count the same line twice.
        s2 = np.array([1, 1, 0, 1], dtype=bool)
        ever = _update_failed_line_mask(ever, s1, s2)
        s3 = np.array([1, 0, 0, 0], dtype=bool)
        ever = _update_failed_line_mask(ever, s2, s3)
        self.assertEqual(int(ever.sum()), 3)
        self.assertEqual(ever.tolist(), [False, True, True, True])

    @unittest.skipIf(torch is None, "PyTorch optional dependency is not installed")
    def test_dual_gnn_forward_shape(self):
        from causal36.gnn_model import CausalDualGNN, normalize_adjacency
        model = CausalDualGNN(in_dim=6, hidden_dim=8, dropout=0.0)
        x = torch.randn(4, 6, 6)
        a_phys = np.ones((6, 6), dtype=np.float32)
        a_causal = np.zeros((6, 6), dtype=np.float32)
        a_causal[1, 0] = 0.4
        a_causal[2, 1] = -0.3
        ap = normalize_adjacency(a_phys + np.eye(6))
        ac = normalize_adjacency(a_causal, absolute_degree=True)
        yr, yc = model(x, ap, ac)
        self.assertEqual(tuple(yr.shape), (4,))
        self.assertEqual(tuple(yc.shape), (4, 3))
        self.assertTrue(torch.isfinite(yr).all())
        self.assertTrue(torch.isfinite(yc).all())

    @unittest.skipIf(torch is None, "PyTorch optional dependency is not installed")
    def test_group_split_has_no_group_overlap_and_all_classes(self):
        from causal36.gnn_train import _group_split
        groups = np.repeat(np.arange(9), 9)
        classes = np.tile(np.array([0, 1, 2] * 3), 9)
        tr, va, te, info = _group_split(groups, classes, seed=17)
        gtr, gva, gte = set(groups[tr]), set(groups[va]), set(groups[te])
        self.assertFalse(gtr & gva)
        self.assertFalse(gtr & gte)
        self.assertFalse(gva & gte)
        for idx in (tr, va, te):
            self.assertEqual(set(np.unique(classes[idx])), {0, 1, 2})
        self.assertEqual(info["n_groups"], 9)

    @unittest.skipIf(torch is None, "PyTorch optional dependency is not installed")
    def test_regression_metrics_exclude_invalid_horizons(self):
        from causal36.gnn_train import _metrics
        m = _metrics(
            np.array([0., 1., 99.]), np.array([0., 2., 0.]),
            np.array([0, 1, 2]), np.array([0, 0, 2]),
            np.array([True, True, False]),
        )
        self.assertEqual(m["n_regression_valid"], 2)
        self.assertAlmostEqual(m["MAE_failures"], 0.5)
        self.assertEqual(m["warning_recall_class1"], 0.0)

    @unittest.skipIf(torch is None, "PyTorch optional dependency is not installed")
    def test_training_smoke(self):
        from causal36.gnn_train import train_gnn
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rng = np.random.default_rng(8)
            n_samples, n_nodes = 36, 6
            X = rng.normal(size=(n_samples, n_nodes, 6)).astype(np.float32)
            X[:, :, 5] = 0.0
            X[np.arange(n_samples), np.arange(n_samples) % n_nodes, 5] = 1.0
            status = np.ones((n_samples, n_nodes), dtype=np.uint8)
            y = np.tile(np.array([0, 1, 2], dtype=np.int64), 12)
            cls = y.copy()
            groups = np.repeat(np.arange(6), 6)
            A_phys = np.ones((n_nodes, n_nodes), dtype=np.float32) - np.eye(n_nodes, dtype=np.float32)
            A_causal = np.zeros((n_nodes, n_nodes), dtype=np.float32)
            A_causal[1, 0] = 0.3
            np.savez_compressed(
                out / "gnn_dataset.npz", X=X, line_status=status,
                y_failures=y, y_class=cls, group_id=groups,
                y_reg_valid=np.ones(n_samples, dtype=np.uint8),
                steps_observed=np.full(n_samples, 10, dtype=np.int64),
                chronic_id=np.repeat(np.asarray([f"chronic-{i}" for i in range(6)]), 6),
                grouping_unit=np.asarray("whole_chronics_id_or_episode_fallback"),
                target_definition=np.asarray("synthetic target"),
                scenario_id=np.repeat(np.arange(6), 6),
                initial_fault=np.tile(np.arange(6), 6),
                A_phys=A_phys, A_causal=A_causal,
                feature_names=np.asarray(["P", "Q", "V", "theta", "I_margin", "initial_fault"]),
            )
            metrics = train_gnn(out, epochs=2, batch_size=8, hidden_dim=8,
                                patience=2, seed=3, device="cpu")
            self.assertIn("test", metrics)
            self.assertTrue((out / "causal_dual_gnn.pt").exists())
            self.assertTrue((out / "gnn_metrics.json").exists())
            self.assertTrue((out / "gnn_test_predictions.csv").exists())


if __name__ == "__main__":
    unittest.main()
