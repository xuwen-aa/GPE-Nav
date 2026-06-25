"""
models/ranking_losses.py — Module 5.5: Ranking Loss Functions
===============================================================

Three loss functions for training the frontier ranking model:

  - ``listmle_loss``          — ListMLE (top-m variant compatible)
  - ``soft_label_cross_entropy`` — KL-divergence with soft labels
  - ``pairwise_hinge_loss``   — Margin-based pairwise ranking loss

All functions accept raw (un-normalised) scores and produce a scalar
loss tensor.  No training loop / optimizer logic lives here.
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn.functional as F


def listmle_loss(
    scores: torch.Tensor,
    ranking: List[int],
) -> torch.Tensor:
    """ListMLE loss (Likelihood Loss for Listwise Ranking).

    Given a ground-truth permutation *ranking* (indices from best to worst),
    reorder *scores* accordingly and compute:

        loss = Σ_t [ logsumexp(scores[t:]) - scores[t] ]

    Args:
        scores: (K,) raw model scores.
        ranking: Permutation of [0..K-1] from best to worst.

    Returns:
        Scalar loss.  Returns 0.0 when K ≤ 1.
    """
    K = scores.numel()
    if K <= 1:
        return torch.tensor(0.0, device=scores.device, dtype=scores.dtype)

    # Reorder scores according to ground-truth ranking
    idx = torch.tensor(ranking, dtype=torch.long, device=scores.device)
    s = scores[idx]  # (K,)

    loss = torch.tensor(0.0, device=scores.device, dtype=scores.dtype)
    for t in range(K - 1):
        remaining = s[t:]  # from position t to end
        log_cumsum = torch.logsumexp(remaining, dim=0)
        loss = loss + log_cumsum - s[t]

    return loss


def soft_label_cross_entropy(
    scores: torch.Tensor,
    soft_labels: torch.Tensor,
) -> torch.Tensor:
    """Cross-entropy with soft (probabilistic) target labels.

        loss = -Σ_k  soft_labels[k] * log_softmax(scores)[k]

    Args:
        scores: (K,) raw model scores.
        soft_labels: (K,) non-negative weights that sum to ≈1.

    Returns:
        Scalar loss.  Returns 0.0 when K == 0.
    """
    K = scores.numel()
    if K == 0:
        return torch.tensor(0.0, device=scores.device, dtype=scores.dtype)

    log_probs = F.log_softmax(scores, dim=0)  # (K,)
    soft_labels = soft_labels.to(device=scores.device, dtype=scores.dtype)
    loss = -(soft_labels * log_probs).sum()
    return loss


def pairwise_hinge_loss(
    scores: torch.Tensor,
    ranking: List[int],
    margin: float = 1.0,
) -> torch.Tensor:
    """Pairwise hinge loss enforcing ``score_i ≥ score_j + margin``.

    For every pair (i, j) where i ranks better than j in *ranking*:

        loss_ij = max(0, margin - (score_i - score_j))

    Args:
        scores: (K,) raw model scores.
        ranking: Permutation of [0..K-1] from best to worst.
        margin: Required margin between better and worse frontiers.

    Returns:
        Scalar loss (sum over all pairs).  Returns 0.0 when K ≤ 1.
    """
    K = scores.numel()
    if K <= 1:
        return torch.tensor(0.0, device=scores.device, dtype=scores.dtype)

    # Map ranking position → original index for quick "i better than j" lookup
    pos = {idx: rank for rank, idx in enumerate(ranking)}
    loss = torch.tensor(0.0, device=scores.device, dtype=scores.dtype)
    count = 0

    for i in range(K):
        for j in range(K):
            if i == j:
                continue
            if pos[i] < pos[j]:  # i is better than j
                diff = scores[i] - scores[j]
                if diff < margin:
                    loss = loss + margin - diff
                count += 1

    if count > 0:
        loss = loss / count

    return loss
