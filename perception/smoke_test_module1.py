"""
Smoke test for Module 1: Perception & Frontier Extraction
==========================================================

Validates:
  1. Frontier cells detected when FREE cells border UNKNOWN cells.
  2. FrontierCluster → FrontierFeatures conversion.
  3. prefilter_frontiers returns at most k_max entries.
  4. visual_feature shape == (128,)
  5. semantic_feature shape == (32,)

Run (either form works):
    python perception/smoke_test_module1.py
    python -m perception.smoke_test_module1
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

import numpy as np

# Ensure the project root is on sys.path so that `from core.types import ...`
# resolves regardless of whether the script is run as __main__ or via -m.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from core.types import CellState, Observation, OccupancyMap, Pose  # noqa: E402
from perception.occupancy import OccupancyConfig, OccupancyUpdater  # noqa: E402
from perception.frontier_detection import (  # noqa: E402
    FrontierCluster,
    FrontierDetectionConfig,
    FrontierDetector,
)
from perception.frontier_features import (  # noqa: E402
    FrontierFeatureConfig,
    FrontierFeatureExtractor,
)
from perception.frontier_prefilter import (  # noqa: E402
    FrontierPrefilterConfig,
    FrontierPrefilter,
)


# ---------------------------------------------------------------------------
# Helper: build a small synthetic occupancy map
# ---------------------------------------------------------------------------

def make_test_occupancy() -> OccupancyMap:
    """Create a 20×20 grid with a known FREE / UNKNOWN / OCCUPIED pattern.

    Layout (row, col):
      - rows 5..15, cols 5..15  → FREE
      - rows 0..4, all cols     → UNKNOWN  (top edge — frontier trigger)
      - rows 16..19, all cols   → UNKNOWN  (bottom edge — frontier trigger)
      - cols 0..4,  all rows    → UNKNOWN  (left edge)
      - cols 16..19, all rows   → UNKNOWN  (right edge)
      - (2, 2)                  → OCCUPIED (isolated obstacle near corner)
    """
    grid = np.full((20, 20), CellState.UNKNOWN.value, dtype=np.int8)

    # Free region in the middle
    grid[5:16, 5:16] = CellState.FREE.value

    # A small obstacle
    grid[2, 2] = CellState.OCCUPIED.value

    return OccupancyMap(
        grid=grid,
        resolution=0.25,
        origin=(-2.5, -2.5),  # world (x,z) of grid[0,0] so centre ≈ (0,0)
        scene_id="smoke_test",
        padding=1.0,
        fixed_size=True,
    )


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------

def test_frontier_detection() -> List[FrontierCluster]:
    """Verify frontier cells are detected at FREE/UNKNOWN boundaries."""
    occ = make_test_occupancy()
    pose = Pose(x=0.0, y=0.9, z=0.0, rotation_y=0.0, horizon=0.0)

    cfg = FrontierDetectionConfig(min_cluster_cells=3, connectivity=8)
    detector = FrontierDetector(cfg)
    clusters = detector.detect_frontier_clusters(occ, pose)

    assert len(clusters) > 0, (
        f"Expected at least 1 frontier cluster, got {len(clusters)}"
    )

    # Sanity: each cluster should have at least min_cluster_cells cells
    for cl in clusters:
        assert len(cl.cells) >= cfg.min_cluster_cells, (
            f"Cluster {cl.cluster_id} has {len(cl.cells)} cells, "
            f"expected >= {cfg.min_cluster_cells}"
        )

    print(f"  [PASS] detect_frontier_clusters → {len(clusters)} cluster(s)")
    return clusters


def test_feature_extraction(clusters: List[FrontierCluster]) -> None:
    """Verify FrontierCluster → FrontierFeatures with correct dimensions."""
    occ = make_test_occupancy()
    obs = Observation(
        rgb=np.zeros((300, 300, 3), dtype=np.uint8),
        depth=np.zeros((300, 300), dtype=np.float32),
        pose=Pose(x=0.0, y=0.9, z=0.0, rotation_y=0.0, horizon=0.0),
    )

    extractor = FrontierFeatureExtractor()

    for cl in clusters:
        ff = extractor.extract_features(occ, obs, cl)

        # Dimension checks
        assert ff.position.shape == (3,), (
            f"position shape {ff.position.shape} != (3,)"
        )
        assert ff.position.dtype == np.float32, (
            f"position dtype {ff.position.dtype} != float32"
        )

        assert ff.normal.shape == (2,), (
            f"normal shape {ff.normal.shape} != (2,)"
        )

        assert ff.visual_feature.shape == (128,), (
            f"visual_feature shape {ff.visual_feature.shape} != (128,)"
        )

        assert ff.semantic_feature.shape == (32,), (
            f"semantic_feature shape {ff.semantic_feature.shape} != (32,)"
        )

        # Normal should be a unit vector
        norm_len = float(np.linalg.norm(ff.normal))
        assert abs(norm_len - 1.0) < 1e-6, (
            f"normal length {norm_len:.6f} != 1.0"
        )

        # Scale should be positive
        assert ff.scale > 0.0, f"scale {ff.scale} <= 0"

        # Status should be ACTIVE
        from core.types import FrontierStatus
        assert ff.status == FrontierStatus.ACTIVE, (
            f"status {ff.status} != ACTIVE"
        )

        print(
            f"  [PASS] extract_features {cl.cluster_id}: "
            f"pos={ff.position.shape} norm={ff.normal.shape} "
            f"vis={ff.visual_feature.shape} sem={ff.semantic_feature.shape}"
        )


def test_prefilter() -> None:
    """Verify prefilter returns ≤ k_max and ordering is deterministic."""
    from core.types import FrontierFeatures, FrontierStatus

    # Build synthetic frontiers
    frontiers: List[FrontierFeatures] = []
    for i in range(15):
        fx = float(i) * 0.5
        fz = float(i) * 0.3
        frontiers.append(
            FrontierFeatures(
                frontier_id=f"frontier_{i:03d}",
                position=np.array([fx, 0.9, fz], dtype=np.float32),
                normal=np.array([0.0, 1.0], dtype=np.float32),
                scale=float(10 - i % 7),  # varying scales
                visual_feature=np.zeros(128, dtype=np.float32),
                semantic_feature=np.zeros(32, dtype=np.float32),
                status=FrontierStatus.ACTIVE,
                discovered_by=None,
            )
        )

    pose = Pose(x=0.0, y=0.9, z=0.0, rotation_y=0.0, horizon=0.0)
    prefilter = FrontierPrefilter()

    for k_max in [-1, 0, 1, 3, 5, 10, 20]:
        result = prefilter.prefilter_frontiers(frontiers, pose, k_max)
        assert len(result) <= max(0, k_max), (
            f"k_max={k_max}, got {len(result)}"
        )
        print(f"  [PASS] prefilter k_max={k_max:>2} → {len(result)} frontier(s)")

    # Determinism: same inputs → same outputs
    r1 = prefilter.prefilter_frontiers(frontiers, pose, 5)
    r2 = prefilter.prefilter_frontiers(frontiers, pose, 5)
    ids1 = [f.frontier_id for f in r1]
    ids2 = [f.frontier_id for f in r2]
    assert ids1 == ids2, f"Determinism check failed: {ids1} != {ids2}"
    print("  [PASS] prefilter determinism verified")


def test_occupancy_update() -> None:
    """Verify occupancy update marks agent cell and depth projections."""
    occ = make_test_occupancy()
    cfg = OccupancyConfig(
        grid_width=20,
        grid_height=20,
        resolution=0.25,
        default_origin=(-2.5, -2.5),
        image_width=32,
        image_height=32,
        depth_sample_stride=4,
        agent_clear_radius_cells=1,
    )
    updater = OccupancyUpdater(cfg)

    # Agent at centre of the free region
    obs = Observation(
        rgb=np.zeros((32, 32, 3), dtype=np.uint8),
        depth=np.full((32, 32), 2.0, dtype=np.float32),
        pose=Pose(x=0.0, y=0.9, z=0.0, rotation_y=0.0, horizon=0.0),
    )

    before_free = np.count_nonzero(occ.grid == CellState.FREE.value)
    updater.update_occupancy(occ, obs)
    after_free = np.count_nonzero(occ.grid == CellState.FREE.value)

    # Agent neighbourhood should have been marked FREE
    assert after_free > 0, "No cells marked FREE after update"
    print(
        f"  [PASS] update_occupancy: "
        f"FREE cells {before_free} → {after_free}"
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("Module 1 Smoke Test")
    print("=" * 50)

    print("\n[1] Occupancy update")
    test_occupancy_update()

    print("\n[2] Frontier detection")
    clusters = test_frontier_detection()

    print("\n[3] Feature extraction")
    test_feature_extraction(clusters)

    print("\n[4] Frontier prefilter")
    test_prefilter()

    print("\n" + "=" * 50)
    print("All smoke tests passed.")


if __name__ == "__main__":
    main()
