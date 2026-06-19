"""
perception/perception_pipeline.py — Module 1 Top-Level Pipeline
=================================================================

Implements the PerceptionInterface contract by composing:
  - FrontierDetector      (detect_frontier_clusters)
  - FrontierFeatureExtractor (extract_features)
  - FrontierPrefilter     (prefilter_frontiers)

This is the single entry point that downstream modules (labeling, inference)
should use for perception.  It returns List[FrontierFeatures], matching the
interface exactly.

Design constraints:
  - All components are shared between labeling and inference.
  - No target category / position / oracle shortest path.
  - numpy + stdlib only.
  - No AllenAct imports.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from core.types import FrontierFeatures, Observation, OccupancyMap, Pose
from perception.frontier_detection import (
    FrontierCluster,
    FrontierDetectionConfig,
    FrontierDetector,
)
from perception.frontier_features import FrontierFeatureConfig, FrontierFeatureExtractor
from perception.frontier_prefilter import FrontierPrefilterConfig, FrontierPrefilter
from perception.occupancy import OccupancyConfig, OccupancyUpdater


class PerceptionPipeline:
    """Full Module 1 pipeline: occupancy → frontiers → features → prefilter.

    Implements the PerceptionInterface contract.  All component instances
    are shared between labeling/rollout.py and inference/agent.py — never
    create duplicate implementations for each code path.
    """

    def __init__(
        self,
        occupancy_config: Optional[OccupancyConfig] = None,
        detection_config: Optional[FrontierDetectionConfig] = None,
        feature_config: Optional[FrontierFeatureConfig] = None,
        prefilter_config: Optional[FrontierPrefilterConfig] = None,
    ) -> None:
        self.occupancy_updater = OccupancyUpdater(occupancy_config)
        self.detector = FrontierDetector(detection_config)
        self.extractor = FrontierFeatureExtractor(feature_config)
        self.prefilter = FrontierPrefilter(prefilter_config)

    # ---------------------------------------------------------------------
    # PerceptionInterface methods
    # ---------------------------------------------------------------------

    def initialize_occupancy_map(
        self, scene_name: str, resolution: float, padding: float
    ) -> OccupancyMap:
        """Initialize a scene-level fixed-size occupancy grid."""
        return self.occupancy_updater.initialize_occupancy_map(
            scene_name, resolution, padding
        )

    def update_occupancy(
        self, occupancy: OccupancyMap, obs: Observation
    ) -> OccupancyMap:
        """Back-project depth into the occupancy/explored mask."""
        return self.occupancy_updater.update_occupancy(occupancy, obs)

    def detect_frontiers(
        self, occupancy: OccupancyMap, pose: Pose
    ) -> List[FrontierFeatures]:
        """Detect and cluster frontier cells, convert to FrontierFeatures.

        This is the interface-level method — it returns List[FrontierFeatures]
        (not FrontierCluster), matching PerceptionInterface.detect_frontiers().

        Callers that need raw clusters should use self.detector directly.
        """
        clusters = self.detector.detect_frontier_clusters(occupancy, pose)
        # Build a minimal observation for feature extraction.
        # The extractor's v1 implementation only uses it for world coords.
        obs = Observation(
            rgb=np.zeros((1, 1, 3), dtype=np.uint8),
            depth=np.zeros((1, 1), dtype=np.float32),
            pose=pose,
        )
        return [
            self.extractor.extract_features(occupancy, obs, cl)
            for cl in clusters
        ]

    def extract_features(
        self,
        occupancy: OccupancyMap,
        obs: Observation,
        frontier_cells: FrontierCluster,
    ) -> FrontierFeatures:
        """Convert one FrontierCluster to FrontierFeatures."""
        return self.extractor.extract_features(occupancy, obs, frontier_cells)

    def prefilter_frontiers(
        self,
        frontiers: List[FrontierFeatures],
        pose: Pose,
        k_max: int,
    ) -> List[FrontierFeatures]:
        """Deterministic prefilter to at most k_max candidates."""
        return self.prefilter.prefilter_frontiers(frontiers, pose, k_max)
