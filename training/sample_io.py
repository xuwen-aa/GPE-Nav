"""
training/sample_io.py — Module 6.1: TrainingSample I/O
========================================================

Pickle-based persistence for ``List[TrainingSample]`` and JSON export
for training metrics.  Intended for internal engineering use only
(not cross-language).

Dependencies: stdlib + core.types only (no torch, no AI2-THOR).
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import List

from core.types import TrainingSample


# =============================================================================
# Pickle persistence
# =============================================================================


def save_samples_pickle(
    samples: List[TrainingSample],
    path: str | Path,
) -> None:
    """Save a list of TrainingSample objects to a pickle file.

    Parent directories are created automatically.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(samples, f)


def load_samples_pickle(path: str | Path) -> List[TrainingSample]:
    """Load a list of TrainingSample objects from a pickle file.

    Raises:
        FileNotFoundError: If *path* does not exist.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Sample file not found: {path}")
    with open(path, "rb") as f:
        return pickle.load(f)


# =============================================================================
# Metrics export
# =============================================================================


def save_training_metrics(
    metrics: dict,
    path: str | Path,
) -> None:
    """Save a metrics dictionary as human-readable JSON.

    Parent directories are created automatically.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
