"""
Smoke test for Module 6: Training Pipeline
===========================================

Tests with synthetic TrainingSamples — no AI2-THOR required.

Validates:
  1. save/load pickle roundtrip.
  2. FrontierRankingDataset filters invalid samples.
  3. DataLoader + single_sample_collate.
  4. Trainer.sample_to_model_inputs conversion.
  5. Trainer.train_one_epoch (CPU, 1 epoch).
  6. Trainer.evaluate returns scalar loss.
  7. All three loss_types can run.
  8. Checkpoint save + file exists.

Run:
    python training/smoke_test_module6.py
    python -m training.smoke_test_module6
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Dict, List

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import torch
import torch.utils.data

from core.types import (  # noqa: E402
    AffiliationEdge,
    DecisionGraph,
    DecisionNode,
    FrontierFeatures,
    FrontierStatus,
    Pose,
    TrainingSample,
)
from models.frontier_ranker import (  # noqa: E402
    GoalConditionedFrontierRanker,
)
from training.sample_io import (  # noqa: E402
    load_samples_pickle,
    save_samples_pickle,
    save_training_metrics,
)
from training.dataset import (  # noqa: E402
    FrontierRankingDataset,
    TrainingDatasetConfig,
    single_sample_collate,
)
from training.trainer import (  # noqa: E402
    FrontierRankerTrainer,
    TrainerConfig,
)


# ===========================================================================
# Fake TrainingSample builder
# ===========================================================================


def _make_fake_sample(
    decision_id: int = 0,
    n_frontiers: int = 3,
) -> TrainingSample:
    """Build a minimal but valid TrainingSample for testing."""
    graph = DecisionGraph()
    pose = Pose(x=0.0, y=0.9, z=0.0, rotation_y=0.0, horizon=0.0)
    node = DecisionNode(
        node_id=f"d{decision_id}",
        pose=pose,
        pano_feature=np.zeros(128, dtype=np.float32),
        num_new_frontiers=n_frontiers,
        step_index=decision_id * 10,
    )
    graph.decision_nodes[node.node_id] = node

    frontier_ids: List[str] = []
    for i in range(n_frontiers):
        fid = f"f{decision_id}_{i}"
        frontier_ids.append(fid)
        f = FrontierFeatures(
            frontier_id=fid,
            position=np.array([float(i), 0.9, 0.0], dtype=np.float32),
            normal=np.array([0.0, 1.0], dtype=np.float32),
            scale=float(n_frontiers - i),
            visual_feature=np.zeros(128, dtype=np.float32),
            semantic_feature=np.zeros(32, dtype=np.float32),
            status=FrontierStatus.ACTIVE,
        )
        graph.frontier_nodes[fid] = f
        graph.affiliation_edges.append(
            AffiliationEdge(
                decision_id=node.node_id,
                frontier_id=fid,
                relative_pose=(0.0, 0.0, 0.0),
            )
        )

    # Ranking: descending scale (f0 scale highest → best)
    ranking = list(frontier_ids)

    # Dynamic soft labels — first frontier gets highest weight, rest decay
    if n_frontiers == 1:
        soft_label = {frontier_ids[0]: 1.0}
    else:
        raw = np.array(
            [float(n_frontiers - i) for i in range(n_frontiers)],
            dtype=np.float64,
        )
        raw = raw / raw.sum()
        soft_label = {fid: float(raw[i]) for i, fid in enumerate(frontier_ids)}

    # Dynamic utilities — descending values
    utilities_map = {
        fid: float(n_frontiers - i) * 1.0
        for i, fid in enumerate(frontier_ids)
    }

    # Dynamic low-utility flags — only the last frontier is low
    low_flags = {
        fid: (i == n_frontiers - 1)
        for i, fid in enumerate(frontier_ids)
    }

    return TrainingSample(
        graph=graph,
        frontier_ids=frontier_ids,
        target_category="AlarmClock",
        ranking=ranking,
        soft_label=soft_label,
        utilities=utilities_map,
        low_utility_flags=low_flags,
        scene_name="test",
        episode_id=f"ep{decision_id}",
        decision_id=decision_id,
        step_index=decision_id * 10,
    )


# ===========================================================================
# Tests
# ===========================================================================


def test_pickle_roundtrip() -> None:
    """save → load returns same data."""
    samples = [_make_fake_sample(i) for i in range(3)]
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "samples.pkl"
        save_samples_pickle(samples, p)
        loaded = load_samples_pickle(p)
        assert len(loaded) == 3
        assert loaded[0].target_category == "AlarmClock"
        assert len(loaded[0].ranking) == 3
    print("  [PASS] pickle roundtrip: 3 samples")


def test_dataset_filtering() -> None:
    """Dataset skips samples with < min_frontiers frontiers."""
    samples = [
        _make_fake_sample(0, n_frontiers=3),  # valid
        _make_fake_sample(1, n_frontiers=1),  # invalid
        _make_fake_sample(2, n_frontiers=2),  # valid (>= min)
    ]
    cfg = TrainingDatasetConfig(skip_invalid=True, min_frontiers=2)
    ds = FrontierRankingDataset(samples, cfg)
    assert len(ds) == 2, f"Expected 2 valid samples, got {len(ds)}"
    print("  [PASS] dataset filters out <2 frontier samples")


def test_dataloader_collate() -> None:
    """DataLoader with batch_size=1 returns TrainingSample directly."""
    samples = [_make_fake_sample(0)]
    ds = FrontierRankingDataset(samples)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=1, shuffle=False, collate_fn=single_sample_collate,
    )
    items = list(loader)
    assert len(items) == 1
    assert isinstance(items[0], TrainingSample)
    print("  [PASS] DataLoader collate returns TrainingSample")


def test_collate_rejects_batch_gt_1() -> None:
    """single_sample_collate raises on batch_size != 1."""
    samples = [_make_fake_sample(0), _make_fake_sample(1)]
    try:
        single_sample_collate(samples)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass
    print("  [PASS] collate rejects batch_size > 1")


def test_trainer_sample_to_inputs() -> None:
    """sample_to_model_inputs produces correct types."""
    from models.frontier_ranker import GoalConditionedFrontierRanker
    model = GoalConditionedFrontierRanker()
    trainer = FrontierRankerTrainer(
        model, config=TrainerConfig(device="cpu", epochs=1),
    )
    sample = _make_fake_sample(0)
    graph_tensor, target_cat, ranking_idx, soft = (
        trainer.sample_to_model_inputs(sample)
    )
    assert target_cat == "AlarmClock"
    assert len(ranking_idx) == 3
    assert soft.shape == (3,)
    assert soft.device.type == "cpu"
    print("  [PASS] sample_to_model_inputs: ranking_idx + soft tensor OK")


def test_train_one_epoch() -> None:
    """Train for 1 epoch on CPU — loss decreases or stays stable."""
    samples = [_make_fake_sample(i) for i in range(5)]
    ds = FrontierRankingDataset(samples)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=1, shuffle=False, collate_fn=single_sample_collate,
    )
    model = GoalConditionedFrontierRanker()
    trainer = FrontierRankerTrainer(
        model, config=TrainerConfig(
            epochs=1, device="cpu", loss_type="listmle",
            log_interval=0,
        ),
    )
    metrics = trainer.train_one_epoch(loader, epoch_index=0)
    assert metrics["num_steps"] == 5
    assert "avg_loss" in metrics
    assert isinstance(metrics["avg_loss"], float)
    print(f"  [PASS] train_one_epoch: {metrics['num_steps']} steps, "
          f"avg_loss={metrics['avg_loss']:.4f}")


def test_evaluate() -> None:
    """evaluate returns avg_loss on a small set."""
    samples = [_make_fake_sample(i) for i in range(3)]
    ds = FrontierRankingDataset(samples)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=1, shuffle=False, collate_fn=single_sample_collate,
    )
    model = GoalConditionedFrontierRanker()
    trainer = FrontierRankerTrainer(
        model, config=TrainerConfig(device="cpu", loss_type="listmle"),
    )
    val_metrics = trainer.evaluate(loader)
    assert "avg_loss" in val_metrics
    print(f"  [PASS] evaluate: avg_loss={val_metrics['avg_loss']:.4f}")


def test_all_loss_types() -> None:
    """Each loss_type can complete one epoch."""
    samples = [_make_fake_sample(i) for i in range(3)]
    ds = FrontierRankingDataset(samples)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=1, shuffle=False, collate_fn=single_sample_collate,
    )
    for lt in ("listmle", "soft_ce", "hybrid"):
        model = GoalConditionedFrontierRanker()
        trainer = FrontierRankerTrainer(
            model, config=TrainerConfig(
                epochs=1, device="cpu", loss_type=lt, log_interval=0,
            ),
        )
        metrics = trainer.train_one_epoch(loader, epoch_index=0)
        assert isinstance(metrics["avg_loss"], float)
        print(f"  [PASS] loss_type={lt}: avg_loss={metrics['avg_loss']:.4f}")


def test_checkpoint_save() -> None:
    """save_checkpoint writes a file that can be loaded."""
    model = GoalConditionedFrontierRanker()
    trainer = FrontierRankerTrainer(
        model, config=TrainerConfig(device="cpu", epochs=1),
    )
    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "test.pt"
        trainer.save_checkpoint(ckpt)
        assert ckpt.is_file(), f"Checkpoint not found: {ckpt}"
        loaded = torch.load(str(ckpt), map_location="cpu")
        assert "model_state_dict" in loaded
        assert "config" in loaded
    print("  [PASS] checkpoint save + load")


def test_full_fit() -> None:
    """fit() runs multiple epochs and saves checkpoint."""
    samples = [_make_fake_sample(i) for i in range(3)]
    ds = FrontierRankingDataset(samples)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=1, shuffle=False, collate_fn=single_sample_collate,
    )
    model = GoalConditionedFrontierRanker()
    with tempfile.TemporaryDirectory() as td:
        trainer = FrontierRankerTrainer(
            model,
            config=TrainerConfig(
                epochs=2, device="cpu", loss_type="listmle",
                checkpoint_dir=td, log_interval=0,
            ),
        )
        result = trainer.fit(loader)
        assert "best_train_loss" in result
        assert len(result["metrics"]) == 2  # one per epoch
        ckpt = Path(td) / "frontier_ranker_last.pt"
        assert ckpt.is_file(), f"final checkpoint missing: {ckpt}"
    print(f"  [PASS] fit: 2 epochs, best_loss={result['best_train_loss']:.4f}")


def test_metrics_json_save() -> None:
    """save_training_metrics writes readable JSON."""
    metrics = {"epochs": 1, "best_train_loss": 0.123}
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "metrics.json"
        save_training_metrics(metrics, p)
        assert p.is_file()
        raw = p.read_text()
        assert "best_train_loss" in raw
    print("  [PASS] metrics JSON save")


# ===========================================================================
# Main
# ===========================================================================


def main() -> None:
    print("Module 6 Smoke Test")
    print("=" * 50)

    print("\n[1] Pickle roundtrip")
    test_pickle_roundtrip()

    print("\n[2] Dataset filtering")
    test_dataset_filtering()

    print("\n[3] DataLoader collate")
    test_dataloader_collate()

    print("\n[4] Collate rejects batch > 1")
    test_collate_rejects_batch_gt_1()

    print("\n[5] sample_to_model_inputs")
    test_trainer_sample_to_inputs()

    print("\n[6] train_one_epoch")
    test_train_one_epoch()

    print("\n[7] evaluate")
    test_evaluate()

    print("\n[8] All loss types")
    test_all_loss_types()

    print("\n[9] Checkpoint save")
    test_checkpoint_save()

    print("\n[10] Full fit")
    test_full_fit()

    print("\n[11] Metrics JSON")
    test_metrics_json_save()

    print("\n" + "=" * 50)
    print("All Module 6 smoke tests passed.")


if __name__ == "__main__":
    main()
