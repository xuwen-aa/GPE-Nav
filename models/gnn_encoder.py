"""
models/gnn_encoder.py — Module 5.3: Simple Graph Encoder
==========================================================

A lightweight message-passing GNN implemented with pure PyTorch
(no torch_geometric / dgl).  Each layer does:

    h_self   = W_self @ h
    h_nei    = mean_aggregate(h, edge_index)
    h_nei    = W_nei @ h_nei
    h        = ReLU(h_self + h_nei)
    h        = Dropout(h)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn


@dataclass
class GNNEncoderConfig:
    """Configuration for SimpleGraphEncoder.

    Attributes:
        input_dim: Per-node input feature dimension (e.g. 298).
        hidden_dim: Internal hidden dimension.
        num_layers: Number of message-passing layers.
        dropout: Dropout rate applied after each layer.
    """

    input_dim: int = 298
    hidden_dim: int = 128
    num_layers: int = 2
    dropout: float = 0.0


class SimpleGraphEncoder(nn.Module):
    """Pure-PyTorch GNN with mean aggregation.

    Input:  node_features  (N, input_dim)
            edge_index      (2, E)  int64
    Output: node_embeddings (N, hidden_dim)
    """

    def __init__(self, config: Optional[GNNEncoderConfig] = None) -> None:
        super().__init__()
        cfg = config or GNNEncoderConfig()
        self.num_layers = cfg.num_layers
        self.dropout_rate = cfg.dropout

        self.layers = nn.ModuleList()
        for layer_idx in range(cfg.num_layers):
            in_dim = cfg.input_dim if layer_idx == 0 else cfg.hidden_dim
            self.layers.append(_GNNLayer(in_dim, cfg.hidden_dim))

        self.dropout = nn.Dropout(cfg.dropout) if cfg.dropout > 0 else None

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """Encode the graph.

        Args:
            node_features: (N, input_dim) float tensor.
            edge_index: (2, E) int64 tensor.

        Returns:
            (N, hidden_dim) node embeddings.
        """
        h = node_features
        for layer in self.layers:
            h = layer(h, edge_index)
            if self.dropout is not None:
                h = self.dropout(h)
        return h


# =============================================================================
# Single GNN layer
# =============================================================================


class _GNNLayer(nn.Module):
    """One message-passing layer with mean aggregation."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.W_self = nn.Linear(in_dim, out_dim, bias=False)
        self.W_nei = nn.Linear(in_dim, out_dim, bias=False)
        self.activation = nn.ReLU()

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """Apply one layer of message passing.

        Args:
            h: (N, in_dim).
            edge_index: (2, E) — src → dst edges.
        """
        N = h.size(0)
        device = h.device
        dtype = h.dtype

        # Self
        h_self = self.W_self(h)  # (N, out_dim)

        # Neighbour mean aggregation
        if edge_index.size(1) == 0:
            h_nei = torch.zeros(N, self.W_nei.out_features,
                                device=device, dtype=dtype)
        else:
            src = edge_index[0]
            dst = edge_index[1]
            messages = self.W_nei(h[src])  # (E, out_dim)

            # Degree (with +1 to avoid div-by-zero for isolated nodes)
            degree = torch.zeros(N, device=device, dtype=dtype)
            degree.scatter_add_(0, dst, torch.ones(
                edge_index.size(1), device=device, dtype=dtype
            ))
            degree = degree.clamp(min=1)

            agg = torch.zeros(N, messages.size(1), device=device,
                              dtype=dtype)
            agg.index_add_(0, dst, messages)
            h_nei = agg / degree.unsqueeze(-1)

        return self.activation(h_self + h_nei)
