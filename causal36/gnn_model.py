"""A two-branch physical-GAT + directed causal-GAT implemented in PyTorch.

No torch-geometric dependency is required. Adjacencies use A[target, source],
consistent with B[i,j] meaning line j -> line i. The sign of a causal edge is
retained in message aggregation; its absolute magnitude biases attention.
"""
from __future__ import annotations

import torch
from torch import nn


class WeightedGraphAttention(nn.Module):
    """Single-head graph attention with a fixed physical/causal edge support."""
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.0):
        super().__init__()
        self.feature_linear = nn.Linear(in_dim, out_dim, bias=False)
        self.att_target = nn.Linear(out_dim, 1, bias=False)
        self.att_source = nn.Linear(out_dim, 1, bias=False)
        self.aggregate_linear = nn.Linear(out_dim, out_dim, bias=False)
        self.residual_linear = nn.Linear(in_dim, out_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(out_dim)
        self.leaky_relu = nn.LeakyReLU(0.2)

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        # x: [batch, nodes, features]. Adjacency may be shared [N,N] or
        # contingency-specific [batch,N,N]. A[target, source] follows B[i,j]: j -> i.
        h = self.feature_linear(x)
        batch_size, n_nodes, _ = h.shape
        target_score = self.att_target(h).squeeze(-1)  # [B,N]
        source_score = self.att_source(h).squeeze(-1)  # [B,N]
        logits = self.leaky_relu(target_score.unsqueeze(2) + source_score.unsqueeze(1))

        A = adjacency.clone()
        if A.ndim == 2:
            A = A.unsqueeze(0).expand(batch_size, -1, -1)
        elif A.ndim != 3:
            raise ValueError("adjacency must have shape [N,N] or [batch,N,N]")
        if A.shape[0] not in (1, batch_size) or A.shape[-2:] != (n_nodes, n_nodes):
            raise ValueError(
                f"adjacency shape {tuple(A.shape)} is incompatible with node tensor "
                f"{tuple(h.shape)}"
            )
        if A.shape[0] == 1 and batch_size > 1:
            A = A.expand(batch_size, -1, -1)

        # Add computational self-loops. These are neural self-messages, not
        # discovered causal edges. The mask is applied independently per sample.
        diag = torch.diagonal(A, dim1=-2, dim2=-1)
        missing_self_loop = diag.abs() <= 1e-12
        A = A + torch.diag_embed(missing_self_loop.to(A.dtype))
        magnitude = A.abs()
        edge_mask = magnitude > 0
        logits = logits + torch.log(magnitude.clamp_min(1e-8))
        logits = logits.masked_fill(~edge_mask, -1e9)
        attention = torch.softmax(logits, dim=-1)
        # Signed causal coefficients preserve the sign of each sample's B matrix.
        attention = attention * torch.sign(A)
        attention = self.dropout(attention)
        neighbor = torch.einsum("bij,bjh->bih", attention, h)
        out = self.residual_linear(x) + self.aggregate_linear(neighbor)
        return self.dropout(torch.relu(self.norm(out)))


class CausalDualGNN(nn.Module):
    """Physical GAT + directed causal GAT, gated fusion, regression/classification."""
    def __init__(self, in_dim: int = 6, hidden_dim: int = 64,
                 dropout: float = 0.15, n_classes: int = 3):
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
        # Mean + max pooling retain both overall stress and local extremes.
        readout_dim = hidden_dim * 2
        self.reg_head = nn.Sequential(nn.Linear(readout_dim, hidden_dim), nn.ReLU(),
                                      nn.Dropout(dropout), nn.Linear(hidden_dim, 1))
        self.cls_head = nn.Sequential(nn.Linear(readout_dim, hidden_dim), nn.ReLU(),
                                      nn.Dropout(dropout), nn.Linear(hidden_dim, n_classes))
        self.softplus = nn.Softplus()

    def forward(self, x: torch.Tensor, A_phys: torch.Tensor,
                A_causal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hp = self.phys2(self.phys1(x, A_phys), A_phys)
        hc = self.causal2(self.causal1(x, A_causal), A_causal)
        joined = torch.cat([hp, hc], dim=-1)
        gate = self.gate(joined)
        fused = gate * hp + (1.0 - gate) * hc
        fused = self.fusion(torch.cat([fused, torch.abs(hp - hc)], dim=-1))
        mean_pool = fused.mean(dim=1)
        max_pool = fused.max(dim=1).values
        graph = torch.cat([mean_pool, max_pool], dim=-1)
        y_reg = self.softplus(self.reg_head(graph).squeeze(-1))
        y_class = self.cls_head(graph)
        return y_reg, y_class


def normalize_adjacency(A, *, add_self_loops: bool = False, absolute_degree: bool = False):
    """Row-normalize adjacency; signed causal edges use absolute row degree."""
    A = torch.as_tensor(A, dtype=torch.float32)
    if add_self_loops:
        A = A.clone()
        A.fill_diagonal_(1.0)
    degree_source = A.abs().sum(dim=-1) if absolute_degree else A.sum(dim=-1)
    degree_source = degree_source.clamp_min(1e-8)
    return A / degree_source.unsqueeze(-1)
