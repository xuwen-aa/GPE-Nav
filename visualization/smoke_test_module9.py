"""
Smoke test for Module 9: Experiment Logging & Visualization
=============================================================

Creates fake traces and metrics, exercises all writers / renderers,
and verifies output files exist.  No AI2-THOR or torch required.

Run:
    python visualization/smoke_test_module9.py
    python -m visualization.smoke_test_module9
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np

from experiment_logging.episode_recorder import (  # noqa: E402
    EpisodeRecorder,
    EpisodeTrace,
    load_trace_json,
    save_trace_json,
)
from experiment_logging.training_logger import (  # noqa: E402
    JsonlMetricLogger,
    append_jsonl,
    read_jsonl,
)
from experiment_logging.result_summarizer import (  # noqa: E402
    save_summary_csv,
    save_summary_json,
    summarize_by_key,
    summarize_episode_records,
)
from visualization.topdown_renderer import (  # noqa: E402
    render_topdown_trace,
)
from visualization.curve_plotter import (  # noqa: E402
    plot_training_curves,
)
from visualization.case_study_builder import (  # noqa: E402
    build_case_study_figure,
)


# ===========================================================================
# Helpers
# ===========================================================================

OUT = Path("outputs/test_module9")


def _clean_outputs() -> None:
    import shutil
    if OUT.exists():
        shutil.rmtree(str(OUT))


def _make_fake_trace() -> EpisodeTrace:
    """Build a synthetic episode trace with 5 poses and 2 decisions."""
    rec = EpisodeRecorder(
        episode_id="ep_test_001",
        scene="FloorPlan1",
        target_category="AlarmClock",
    )
    for step in range(5):
        rec.record_pose(
            step,
            type("P", (), {
                "x": float(step) * 0.25,
                "y": 0.9,
                "z": 0.0,
                "rotation_y": 90.0 if step % 2 == 0 else 0.0,
                "horizon": 0.0,
            })(),
        )

    # Decision 1
    rec.record_decision(
        step=1,
        selected_frontier="f0",
        scores={"f0": 0.9, "f1": 0.4},
        frontiers=[
            type("F", (), {
                "frontier_id": "f0",
                "position": [1.0, 0.9, 0.0],
                "status": "active",
            })(),
            type("F", (), {
                "frontier_id": "f1",
                "position": [0.0, 0.9, 2.0],
                "status": "active",
            })(),
        ],
        target_visible=False,
    )
    # Decision 2
    rec.record_decision(
        step=3,
        selected_frontier="f0",
        scores={"f0": 0.7, "f1": 0.2},
        frontiers=[
            type("F", (), {
                "frontier_id": "f0",
                "position": [1.5, 0.9, 0.5],
                "status": "active",
            })(),
        ],
        target_visible=True,
    )
    return rec.finalize(
        success=True, spl=0.8, steps=5,
        path_length=1.25, stop_reason="success",
        metadata={"room": "kitchen"},
    )


# ===========================================================================
# Tests
# ===========================================================================


def test_trace_save_load() -> None:
    """EpisodeTrace roundtrip: save → load."""
    trace = _make_fake_trace()
    p = OUT / "traces" / "fake_trace.json"
    save_trace_json(trace, p)
    assert p.is_file(), f"Trace not saved: {p}"
    assert p.stat().st_size > 50, f"Trace too small: {p.stat().st_size} bytes"

    loaded = load_trace_json(p)
    assert loaded["episode_id"] == "ep_test_001"
    assert loaded["success"] is True
    assert len(loaded["trajectory"]) == 5
    assert len(loaded["decisions"]) == 2
    print("  [PASS] trace save/load roundtrip")


def test_training_logger() -> None:
    """JsonlMetricLogger and append/read helpers work."""
    log_path = OUT / "logs" / "train_metrics.jsonl"
    with JsonlMetricLogger(log_path) as logger:
        for epoch in range(1, 4):
            logger.log({
                "epoch": epoch,
                "train_loss": round(1.5 - 0.3 * epoch, 4),
                "lr": 0.001,
            })
    records = read_jsonl(log_path)
    assert len(records) == 3
    assert records[0]["epoch"] == 1

    # append_jsonl
    append_jsonl(OUT / "logs" / "val_metrics.jsonl",
                 {"epoch": 1, "val_loss": 1.2, "val_acc1": 0.42})
    val_records = read_jsonl(OUT / "logs" / "val_metrics.jsonl")
    assert len(val_records) == 1
    print("  [PASS] training logger: 3 train + 1 val records")


def test_summarizer() -> None:
    """Result summarizer produces correct aggregates."""
    records: List[Dict[str, Any]] = [
        {"episode_id": "a", "success": True, "spl": 0.8,
         "steps": 5, "path_length": 2.0, "failed_actions": 0,
         "scene": "FloorPlan1"},
        {"episode_id": "b", "success": False, "spl": 0.0,
         "steps": 20, "path_length": 8.0, "failed_actions": 3,
         "scene": "FloorPlan2"},
    ]
    s = summarize_episode_records(records)
    assert s["num_episodes"] == 2
    assert s["success_rate"] == 0.5
    assert abs(s["avg_spl"] - 0.4) < 1e-9

    per_scene = summarize_by_key(records, "scene")
    assert len(per_scene) == 2
    print("  [PASS] summarizer: per-scene breakdown OK")


def test_summary_json_csv() -> None:
    """save_summary_json and save_summary_csv produce non-empty files."""
    per = {"FloorPlan1": {"num_episodes": 1, "success_rate": 1.0}}
    pj = OUT / "eval" / "summary.json"
    save_summary_json(per, pj)
    assert pj.is_file() and pj.stat().st_size > 10

    pc = OUT / "eval" / "per_scene.csv"
    save_summary_csv(per, pc)
    assert pc.is_file() and pc.stat().st_size > 10
    print("  [PASS] summary JSON + CSV")


def test_topdown_render() -> None:
    """render_topdown_trace produces a non-empty image."""
    trace = _make_fake_trace()
    tp = OUT / "traces" / "fake_trace.json"
    save_trace_json(trace, tp)

    # Load as dict for the renderer
    trace_dict = load_trace_json(tp)
    out_png = OUT / "figures" / "topdown.png"
    render_topdown_trace(trace_dict, out_png)
    assert out_png.is_file() and out_png.stat().st_size > 100
    print("  [PASS] topdown render -> PNG")


def test_curve_plotter() -> None:
    """plot_training_curves produces a non-empty image."""
    train_p = OUT / "logs" / "train_metrics.jsonl"
    # Already populated by test_training_logger
    out_png = OUT / "figures" / "training_curve.png"
    plot_training_curves(
        train_jsonl=train_p,
        output_path=out_png,
        metrics=["train_loss"],
    )
    assert out_png.is_file() and out_png.stat().st_size > 100
    print("  [PASS] training curve -> PNG")


def test_case_study() -> None:
    """build_case_study_figure produces a non-empty image."""
    trace = _make_fake_trace()
    tp = OUT / "traces" / "fake_trace.json"
    save_trace_json(trace, tp)

    out_png = OUT / "case_study" / "case_study_compact.png"
    build_case_study_figure(
        trace_json=tp,
        output_path=out_png,
    )
    assert out_png.is_file() and out_png.stat().st_size > 100
    print("  [PASS] case study figure -> PNG")


def test_video_recorder() -> None:
    """FrameVideoRecorder collects frames and exports PNGs (no imageio fallback)."""
    from visualization.video_recorder import FrameVideoRecorder

    rec = FrameVideoRecorder(OUT / "videos" / "test.mp4", fps=5)
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    frame[10:20, 10:20] = 255
    rec.add_frame(frame)
    rec.add_frame(frame)
    rec.close()

    # In fallback mode, frames are saved as PNGs
    frames_dir = OUT / "videos" / "test_frames"
    if frames_dir.exists():
        pngs = list(frames_dir.glob("frame_*.png"))
        assert len(pngs) == 2, f"Expected 2 frames, got {len(pngs)}"
    else:
        # imageio was installed → test.mp4 exists
        mp4 = OUT / "videos" / "test.mp4"
        assert mp4.is_file() and mp4.stat().st_size > 0
    print("  [PASS] video recorder (frames collected)")


def test_all_files_exist() -> None:
    """Final check: all expected outputs are present."""
    expected = [
        OUT / "traces" / "fake_trace.json",
        OUT / "logs" / "train_metrics.jsonl",
        OUT / "logs" / "val_metrics.jsonl",
        OUT / "figures" / "topdown.png",
        OUT / "figures" / "training_curve.png",
        OUT / "case_study" / "case_study_compact.png",
        OUT / "eval" / "summary.json",
        OUT / "eval" / "per_scene.csv",
    ]
    for p in expected:
        assert p.is_file(), f"Missing: {p}"
        assert p.stat().st_size > 0, f"Empty: {p}"
    print("  [PASS] all expected output files present and non-empty")


# ===========================================================================
# Main
# ===========================================================================


def main() -> None:
    print("Module 9 Smoke Test")
    print("=" * 50)

    _clean_outputs()

    print("\n[1] trace save/load")
    test_trace_save_load()

    print("\n[2] training logger")
    test_training_logger()

    print("\n[3] result summarizer")
    test_summarizer()

    print("\n[4] summary JSON + CSV")
    test_summary_json_csv()

    print("\n[5] topdown render")
    test_topdown_render()

    print("\n[6] training curve plot")
    test_curve_plotter()

    print("\n[7] case study figure")
    test_case_study()

    print("\n[8] video recorder")
    test_video_recorder()

    print("\n[9] all output files exist")
    test_all_files_exist()

    print("\n" + "=" * 50)
    print("All Module 9 smoke tests passed.")


if __name__ == "__main__":
    main()
