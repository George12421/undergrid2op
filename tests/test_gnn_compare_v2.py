import numpy as np
import torch

from causal36.gnn_compare_train_v2 import _normalise_adjacency
from causal36.gnn_compare_model import SingleGraphGAT


def test_normalise_shared_and_fault_specific_adjacency():
    n = 5
    shared = np.ones((n, n), dtype=np.float32) - np.eye(n, dtype=np.float32)
    bank = np.stack([shared, -shared * 0.5], axis=0)

    a_shared = _normalise_adjacency(shared, signed=False, device=torch.device("cpu"))
    a_bank = _normalise_adjacency(bank, signed=True, device=torch.device("cpu"))

    assert a_shared.shape == (n, n)
    assert a_bank.shape == (2, n, n)
    assert torch.allclose(torch.diagonal(a_shared), torch.full((n,), 1.0 / n))
    assert torch.allclose(a_bank.abs().sum(dim=-1), torch.ones((2, n)), atol=1e-6)
    assert torch.all(torch.diagonal(a_bank, dim1=-2, dim2=-1) > 0)


def test_single_graph_gat_accepts_sample_specific_causal_graphs():
    torch.manual_seed(11)
    batch, nodes, features = 3, 7, 6
    x = torch.randn(batch, nodes, features)
    raw = torch.randn(batch, nodes, nodes) * 0.1
    raw[:, torch.arange(nodes), torch.arange(nodes)] = 0.0
    adjacency = _normalise_adjacency(raw.numpy(), signed=True, device=torch.device("cpu"))
    model = SingleGraphGAT(in_dim=features, hidden_dim=12, dropout=0.0)
    y_reg, y_cls = model(x, adjacency)
    assert y_reg.shape == (batch,)
    assert y_cls.shape == (batch, 3)
    assert torch.isfinite(y_reg).all()
    assert torch.isfinite(y_cls).all()
