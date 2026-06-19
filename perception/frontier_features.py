"""
perception/frontier_features.py — Module 1.3: Frontier Feature Extraction
==========================================================================

Converts FrontierCluster (internal representation) into FrontierFeatures
(core type used by all downstream modules).

Dimension contract:
  - position        → (3,)  float32
  - normal          → (2,)  float32
  - visual_feature  → (128,) float32  (zero placeholder in v1)
  - semantic_feature→ (32,)  float32  (zero placeholder in v1)
  - scale           → scalar float

Design constraints:
  - numpy + stdlib only.
  - No target category / oracle info.
  - No AllenAct imports.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from core.types import (
    DEFAULT_FEATURE_DIMS,
    FeatureDims,
    FrontierFeatures,
    FrontierStatus,
    Observation,
    OccupancyMap,
)
from perception.frontier_detection import FrontierCluster


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class FrontierFeatureConfig:
    """Configuration for FrontierFeatureExtractor.

    Attributes:
        feature_dims: Dimension contract. Defaults to DEFAULT_FEATURE_DIMS.
        camera_height: Agent camera height (metres) for the y-component of
            frontier positions.
    """

    feature_dims: FeatureDims = DEFAULT_FEATURE_DIMS
    camera_height: float = 0.9


# =============================================================================
# FrontierFeatureExtractor
# =============================================================================


class FrontierFeatureExtractor:
    """Implements PerceptionInterface.extract_features.

    Converts a single FrontierCluster → FrontierFeatures with strict
    dimension compliance.
    """

    def __init__(self, config: Optional[FrontierFeatureConfig] = None) -> None:
        self.config = config or FrontierFeatureConfig()

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def extract_features(
        self,
        occupancy: OccupancyMap,
        obs: Observation,
        frontier_cells: FrontierCluster,
    ) -> FrontierFeatures:
        """Convert a FrontierCluster into a dimension-compliant FrontierFeatures.

        Args:
            occupancy: Current occupancy map (used for world coords).
            obs: Current observation (unused in v1; reserved for visual encoder).
            frontier_cells: Clustered frontier cells from FrontierDetector.

        Returns:
            FrontierFeatures with correct shapes.
        """
        dims = self.config.feature_dims

        # Position: (x, y, z) world coords
        cx, cz = frontier_cells.centroid_world
        position = np.array(
            [float(cx), self.config.camera_height, float(cz)],
            dtype=np.float32,
        )
        assert position.shape == (3,), (
            f"Expected position shape (3,), got {position.shape}"
        )

        # Normal: (dx, dz) in xz-plane
        nx, nz = frontier_cells.normal
        normal = np.array([float(nx), float(nz)], dtype=np.float32)
        assert normal.shape == (2,), (
            f"Expected normal shape (2,), got {normal.shape}"
        )

        # Visual feature: (128,) zero placeholder
        visual_feature = np.zeros(
            dims.frontier_visual_dim, dtype=np.float32
        )
        assert visual_feature.shape == (dims.frontier_visual_dim,), (
            f"Expected visual shape ({dims.frontier_visual_dim},), "
            f"got {visual_feature.shape}"
        )

        # Semantic feature: (32,) zero placeholder
        semantic_feature = np.zeros(
            dims.frontier_semantic_dim, dtype=np.float32
        )
        assert semantic_feature.shape == (dims.frontier_semantic_dim,), (
            f"Expected semantic shape ({dims.frontier_semantic_dim},), "
            f"got {semantic_feature.shape}"
        )

        return FrontierFeatures(
            frontier_id=frontier_cells.cluster_id,
            position=position,
            normal=normal,
            scale=float(frontier_cells.scale),
            visual_feature=visual_feature,
            semantic_feature=semantic_feature,
            status=FrontierStatus.ACTIVE,
            discovered_by=None,
        )
