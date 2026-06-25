"""
models/frontier_ranker.py — Module 5.4: Goal-Conditioned Frontier Ranker
==========================================================================

Full ranking model:

    DecisionGraph G_t  →  GraphTensor
    →  GNN node embeddings
    →  frontier subset
    →  FiLM goal modulation
    →  score head
    →  (K,) predicted values
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from models.goal_encoder import GoalEncoderConfig, HashGoalEncoder
from models.gnn_encoder import GNNEncoderConfig, SimpleGraphEncoder
from models.graph_tensor import GraphTensor


@dataclass
class FrontierRankerConfig:
    """Configuration for GoalConditionedFrontierRanker.

    Attributes:
        input_dim: Per-node input dim (default 298).
        hidden_dim: GNN hidden + FiLM + score-head dimension.
        goal_dim: Goal embedding dimension.
        num_gnn_layers: Number of message-passing layers.
        dropout: Dropout rate.
    """

    input_dim: int = 298
    hidden_dim: int = 128
    goal_dim: int = 128
    num_gnn_layers: int = 2
    dropout: float = 0.0


class GoalConditionedFrontierRanker(nn.Module):
    """Goal-conditioned frontier scoring model.

    Input:  (GraphTensor, target_category: str)
    Output: (K,) float32 tensor of predicted frontier values.
    """

    def __init__(self, config: Optional[FrontierRankerConfig] = None) -> None:
        super().__init__()
        cfg = config or FrontierRankerConfig()

        # Sub-modules
        gnn_cfg = GNNEncoderConfig(
            input_dim=cfg.input_dim,
            hidden_dim=cfg.hidden_dim,
            num_layers=cfg.num_gnn_layers,
            dropout=cfg.dropout,
        )
        self.gnn = SimpleGraphEncoder(gnn_cfg)

        goal_cfg = GoalEncoderConfig(
            embedding_dim=cfg.goal_dim,
        )
        self.goal_encoder = HashGoalEncoder(goal_cfg)

        # FiLM generator: goal_emb → (gamma, beta) for frontier modulation
        self.film = nn.Linear(cfg.goal_dim, 2 * cfg.hidden_dim)

        # Score head: hidden → hidden → 1
        self.score_head = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.ReLU(),
            nn.Linear(cfg.hidden_dim, 1),
        )

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def forward(
        self,
        graph_tensor: GraphTensor,
        target_category: str,
    ) -> torch.Tensor:
        """Score candidate frontiers for the given target category.

        Args:
            graph_tensor: GraphTensor built from G_t.
            target_category: Object goal category string.

        Returns:
            (K,) float32 tensor of predicted V_hat(f_k) values.
        """
        # 0.  Device alignment
        device = next(self.parameters()).device
        node_features = graph_tensor.node_features.to(device)
        edge_index = graph_tensor.edge_index.to(device)
        frontier_indices = graph_tensor.frontier_indices.to(device)

        # 1.  GNN encoding
        node_emb = self.gnn(node_features, edge_index)  # (N, hidden_dim)

        # 2.  Extract frontier subset
        f_indices = frontier_indices  # (K,)
        if f_indices.numel() == 0:
            return torch.empty(0, dtype=torch.float32,
                               device=device)

        f_emb = node_emb[f_indices]  # (K, hidden_dim)

        # 3.  Goal encoding
        goal_emb = self.goal_encoder(target_category)  # (goal_dim,)

        # 4.  FiLM modulation
        gamma_beta = self.film(goal_emb)  # (2 * hidden_dim,)
        gamma, beta = gamma_beta.chunk(2, dim=-1)  # each (hidden_dim,)
        # Broadcast over K frontiers
        f_modulated = gamma.unsqueeze(0) * f_emb + beta.unsqueeze(0)

        # 5.  Score head
        scores = self.score_head(f_modulated).squeeze(-1)  # (K,)

        return scores
