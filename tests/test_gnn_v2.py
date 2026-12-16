import numpy as np
import torch

from causal36.sampling import controlled_injections
from causal36.gnn_model import CausalDualGNN, normalize_adjacency


class FakeObs:
    load_p = np.asarray([100.0, 100.0])
    load_q = np.asarray([20.0, 20.0])
    gen_p = np.asarray([200.0, 20.0, 30.0])


class FakeEnv:
    gen_renewable = np.asarray([False, True, True])
    gen_pmin = np.asarray([0.0, 0.0, 0.0])
    gen_pmax = np.asarray([300.0, 80.0, 100.0])


def test_controlled_injections_hits_target_res_share_and_balance_delta():
    obs, env = FakeObs(), FakeEnv()
    injections = controlled_injections(env, obs, load_factor=1.1, renewable_penetration=0.25)
    assert injections is not None
    new_load = injections["new_load_p"]
    new_gen = injections["new_gen_p"]
    assert np.isclose(new_load.sum(), 220.0)
    actual_share = new_gen[env.gen_renewable].sum() / new_load.sum()
    assert np.isclose(actual_share, 0.25, atol=1e-4)
    # Change in total generation equals change in total load (losses held fixed in this dispatch correction).
    assert np.isclose(new_gen.sum() - obs.gen_p.sum(), new_load.sum() - obs.load_p.sum(), atol=1e-3)
    assert np.allclose(injections["new_load_q"], obs.load_q * 1.1)


def test_controlled_injections_returns_none_when_renewable_target_exceeds_capacity():
    injections = controlled_injections(FakeEnv(), FakeObs(), 1.1, 0.95)
    assert injections is None


def test_dual_gnn_accepts_per_sample_causal_adjacency_and_legacy_shared_graph():
    torch.manual_seed(7)
    batch, nodes, features = 3, 8, 7
    x = torch.randn(batch, nodes, features)
    a_phys = torch.eye(nodes)
    bank = torch.randn(3, nodes, nodes) * 0.1
    bank[:, torch.arange(nodes), torch.arange(nodes)] = 0.0
    a_causal = normalize_adjacency(bank, absolute_degree=True)
    model = CausalDualGNN(in_dim=features, hidden_dim=16, dropout=0.0)
    y_reg, y_cls = model(x, a_phys, a_causal)
    assert y_reg.shape == (batch,)
    assert y_cls.shape == (batch, 3)
    assert torch.isfinite(y_reg).all()
    assert torch.isfinite(y_cls).all()
    # v1 calls with a shared [N,N] causal matrix remain supported.
    y_reg_old, y_cls_old = model(x, a_phys, a_causal[0])
    assert y_reg_old.shape == (batch,)
    assert y_cls_old.shape == (batch, 3)


def test_fault_specific_causal_bank_is_not_averaged(tmp_path):
    from causal36.gnn_data_v2 import _load_causal_bank

    folder = tmp_path / "causal_results_csv" / "mask_0.5"
    folder.mkdir(parents=True)
    b2 = np.zeros((4, 4), dtype=float)
    b5 = np.zeros((4, 4), dtype=float)
    b2[0, 1] = 0.8
    b5[0, 2] = -0.6
    np.savetxt(folder / "causal_B_anomaly_F0002.csv", b2, delimiter=",")
    np.savetxt(folder / "causal_B_anomaly_F0005.csv", b5, delimiter=",")
    fault_ids, bank, report = _load_causal_bank(tmp_path, 4, 0.5, topk=2)
    assert fault_ids.tolist() == [2, 5]
    assert bank.shape == (2, 4, 4)
    assert np.isclose(bank[0, 0, 1], 0.8)
    assert np.isclose(bank[1, 0, 2], -0.6)
    assert not np.allclose(bank[0], bank[1])
    assert report["aggregation"].startswith("none")


def test_cascade_label_uses_max_additional_failures(monkeypatch):
    import causal36.gnn_data_v2 as data_v2

    def fake_tree(*args, **kwargs):
        return ([
            {"failures": [4], "termination": "no_overload"},
            {"failures": [4, 7, 8], "termination": "no_overload"},
        ], False)

    monkeypatch.setattr(data_v2, "build_tree", fake_tree)
    label = data_v2._cascade_label(None, None, 4, max_depth=8, max_leaves=100, overload_threshold=1.0)
    assert label["y_failures"] == 2
    assert label["y_class"] == 2
    assert label["y_reg_valid"] == 1
