"""
experiment_logging/training_logger.py — Module 9.2: JSONL Metric Logger
==========================================================================

Lightweight JSONL logger for training / validation metrics.
Supports context-manager usage and standalone append/read helpers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


# =============================================================================
# JSONL helpers
# =============================================================================


def append_jsonl(path: str | Path, record: Dict[str, Any]) -> None:
    """Append one record as a JSON line.  Creates parent dirs automatically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    """Read all JSONL records from *path*.  Returns empty list if absent."""
    path = Path(path)
    if not path.is_file():
        return []
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


# =============================================================================
# JsonlMetricLogger
# =============================================================================


class JsonlMetricLogger:
    """Context-managed JSONL logger for training / validation metrics.

    Usage::

        with JsonlMetricLogger("outputs/logs/train.jsonl") as logger:
            logger.log({"epoch": 1, "train_loss": 1.24})
    """

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(str(self._path), "a", encoding="utf-8")

    def log(self, record: Dict[str, Any]) -> None:
        """Write one record as a JSON line."""
        self._file.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._file.flush()

    def close(self) -> None:
        """Close the underlying file handle."""
        if not self._file.closed:
            self._file.close()

    def __enter__(self) -> "JsonlMetricLogger":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
