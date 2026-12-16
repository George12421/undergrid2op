"""V3.4 multi-output GNN for three independent risk indicators."""
from __future__ import annotations

import torch
from torch import nn

from .gnn_model import WeightedGraphAttention


class _RiskHeads(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float):
        super().__init__()
        readout = hidden_dim * 2
        self.reg_head = nn.Sequential(
            nn.Linear(readout, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )
        # One three-class classifier for each independent indicator:
        # line trips, total load loss, critical-load loss.
        self.indicator_class_head = nn.Sequential(
            nn.Linear(readout, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, 9),
        )
        self.softplus = nn.Softplus()
        self.sigmoid = nn.Sigmoid()

    def forward(self, graph_embedding):
        raw = self.reg_head(graph_embedding)
        reg = torch.cat([
            self.softplus(raw[:, 0:1]),
            self.sigmoid(raw[:, 1:3]),
        ], dim=1)
        class_logits = self.indicator_class_head(graph_embedding).reshape(-1, 3, 3)
        return reg, class_logits


class RiskDualGNNV3(nn.Module):
    """Physical-GAT + fault-specific causal-GAT with gated fusion."""
    def __init__(self, in_dim: int = 7, hidden_dim: int = 64, dropout: float = 0.15):
        super().__init__()
        self.phys1 = WeightedGraphAttention(in_dim, hidden_dim, dropout)
        self.phys2 = WeightedGraphAttention(hidden_dim, hidden_dim, dropout)
        self.causal1 = WeightedGraphAttention(in_dim, hidden_dim, dropout)
        self.causal2 = WeightedGraphAttention(hidden_dim, hidden_dim, dropout)
        self.gate = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.Sigmoid())
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
        )
        self.heads = _RiskHeads(hidden_dim, dropout)

    def forward(self, x: torch.Tensor, A_phys: torch.Tensor,
                A_causal: torch.Tensor):
        hp = self.phys2(self.phys1(x, A_phys), A_phys)
        hc = self.causal2(self.causal1(x, A_causal), A_causal)
        joined = torch.cat([hp, hc], dim=-1)
        gate = self.gate(joined)
        fused = gate * hp + (1.0 - gate) * hc
        fused = self.fusion(torch.cat([fused, torch.abs(hp - hc)], dim=-1))
        graph = torch.cat([fused.mean(dim=1), fused.max(dim=1).values], dim=-1)
        return self.heads(graph)


class RiskSingleGATV3(nn.Module):
    """Single-branch GAT used for V3 graph-prior comparisons."""
    def __init__(self, in_dim: int = 7, hidden_dim: int = 64, dropout: float = 0.15):
        super().__init__()
        self.gat1 = WeightedGraphAttention(in_dim, hidden_dim, dropout)
        self.gat2 = WeightedGraphAttention(hidden_dim, hidden_dim, dropout)
        self.heads = _RiskHeads(hidden_dim, dropout)

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor):
        h = self.gat2(self.gat1(x, adjacency), adjacency)
        graph = torch.cat([h.mean(dim=1), h.max(dim=1).values], dim=-1)
        return self.heads(graph)
