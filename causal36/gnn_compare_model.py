"""Single-branch GAT used for controlled graph-structure comparisons.

The architecture is intentionally shared by all graph conditions. Only the
fixed adjacency matrix passed to ``forward`` changes between experiments.
"""
from __future__ import annotations

import torch
from torch import nn

from .gnn_model import WeightedGraphAttention


class SingleGraphGAT(nn.Module):
    """Two-layer weighted GAT with regression and risk-classification heads."""

    def __init__(
        self,
        in_dim: int = 7,
        hidden_dim: int = 64,
        dropout: float = 0.15,
        n_classes: int = 3,
    ):
        super().__init__()
        self.gat1 = WeightedGraphAttention(in_dim, hidden_dim, dropout)
        self.gat2 = WeightedGraphAttention(hidden_dim, hidden_dim, dropout)
        readout_dim = hidden_dim * 2  # mean pooling + max pooling
        self.reg_head = nn.Sequential(
            nn.Linear(readout_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.cls_head = nn.Sequential(
            nn.Linear(readout_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes),
        )
        self.softplus = nn.Softplus()

    def forward(
        self, x: torch.Tensor, adjacency: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return nonnegative failure-count predictions and class logits."""
        h = self.gat1(x, adjacency)
        h = self.gat2(h, adjacency)
        graph_embedding = torch.cat(
            [h.mean(dim=1), h.max(dim=1).values], dim=-1
        )
        y_reg = self.softplus(self.reg_head(graph_embedding).squeeze(-1))
        y_cls = self.cls_head(graph_embedding)
        return y_reg, y_cls
