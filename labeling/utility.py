"""
labeling/utility.py — Module 4.2: Utility Computation
=======================================================

Converts ProgressMetrics → U(f_k) → ranking label + soft label.

Formula:
    U = alpha * I_goal
      + beta  * norm_delta_area
      + gamma * norm_delta_frontiers
      - eta   * norm_cost
      - lambda_low * I_low

All functions are deterministic and depend only on the inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from labeling.progress_metrics import ProgressMetrics


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class UtilityConfig:
    """Weights and temperature for utility computation.

    Corresponds to ``configs/rollout.yaml`` utility weights.
    """

    alpha: float = 1.0       # I_goal weight
    beta: float = 1.0        # Delta_A weight
    gamma: float = 0.5       # Delta_F weight
    eta: float = 0.1         # cost penalty
    lambda_low: float = 1.0  # I_low penalty
    softmax_temperature: float = 1.0
    eps: float = 1e-8


# =============================================================================
# Normalisation
# =============================================================================


def minmax_normalize(values: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Min-max normalisation.  Returns all zeros when range ≈ 0."""
    vmin = float(values.min())
    vmax = float(values.max())
    denom = vmax - vmin
    if denom < eps:
        return np.zeros_like(values, dtype=np.float64)
    return (values - vmin) / denom


# =============================================================================
# Utility computation
# =============================================================================


def compute_utilities(
    metrics: List[ProgressMetrics],
    config: Optional[UtilityConfig] = None,
) -> np.ndarray:
    """Compute U(f_k) for K frontiers.  Returns shape (K,)."""
    cfg = config or UtilityConfig()
    K = len(metrics)
    if K == 0:
        return np.array([], dtype=np.float64)

    # Extract raw signals
    i_goal = np.array([1.0 if m.i_goal else 0.0 for m in metrics],
                      dtype=np.float64)
    delta_area = np.array([float(m.delta_area) for m in metrics],
                          dtype=np.float64)
    delta_frontiers = np.array([float(m.delta_frontiers) for m in metrics],
                               dtype=np.float64)
    cost = np.array([float(m.cost) for m in metrics], dtype=np.float64)
    i_low = np.array([1.0 if m.i_low else 0.0 for m in metrics],
                     dtype=np.float64)

    # Normalise (min-max)
    norm_delta_area = minmax_normalize(delta_area, cfg.eps)
    norm_delta_frontiers = minmax_normalize(delta_frontiers, cfg.eps)
    norm_cost = minmax_normalize(cost, cfg.eps)

    U = (
        cfg.alpha * i_goal
        + cfg.beta * norm_delta_area
        + cfg.gamma * norm_delta_frontiers
        - cfg.eta * norm_cost
        - cfg.lambda_low * i_low
    )
    return U


# =============================================================================
# Ranking & soft labels
# =============================================================================


def utilities_to_ranking(utilities: np.ndarray) -> List[int]:
    """Return frontier indices sorted by descending utility.

    Tie-break: original index (smaller index first).  Deterministic.
    """
    # Sort by (-utility, index) for descending utility with stable tie-break
    indexed = [(float(u), i) for i, u in enumerate(utilities)]
    indexed.sort(key=lambda x: (-x[0], x[1]))
    return [idx for _, idx in indexed]


def utilities_to_soft_labels(
    utilities: np.ndarray,
    temperature: float = 1.0,
) -> np.ndarray:
    """Softmax over utilities with temperature.  Returns shape (K,).

    Raises:
        ValueError: If temperature <= 0.
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")

    if len(utilities) == 0:
        return np.array([], dtype=np.float64)

    # Subtract max for numerical stability
    u = utilities.astype(np.float64)
    u_max = float(u.max())
    exp_u = np.exp((u - u_max) / temperature)
    return exp_u / exp_u.sum()
