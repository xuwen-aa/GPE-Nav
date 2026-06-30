"""
visualization/video_recorder.py — Module 9.7: Lightweight Frame Recorder
===========================================================================

Stores frames in memory; exports as a video (if ``imageio`` is available)
or as a directory of numbered PNGs.  No AI2-THOR dependency.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np

_HAS_IMAGEIO: Optional[bool] = None


def _check_imageio() -> bool:
    global _HAS_IMAGEIO
    if _HAS_IMAGEIO is None:
        try:
            import imageio  # noqa: F401
            _HAS_IMAGEIO = True
        except ImportError:
            _HAS_IMAGEIO = False
    return _HAS_IMAGEIO


class FrameVideoRecorder:
    """In-memory frame collector with optional video export.

    If ``imageio`` is not installed, frames are saved as numbered PNGs
    in a sibling directory named ``<stem>_frames/``.
    """

    def __init__(self, output_path: str | Path, fps: int = 10) -> None:
        self._path = Path(output_path)
        self._fps = int(fps)
        self._frames: List[np.ndarray] = []
        self._closed = False

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def add_frame(self, frame: np.ndarray) -> None:
        """Append an RGB frame (H, W, 3) uint8."""
        if self._closed:
            raise RuntimeError("FrameVideoRecorder is already closed")
        self._frames.append(np.asarray(frame))

    def close(self) -> None:
        """Write all collected frames and release memory."""
        if self._closed:
            return
        self._closed = True

        if not self._frames:
            return

        self._path.parent.mkdir(parents=True, exist_ok=True)

        if _check_imageio():
            import imageio
            imageio.mimsave(
                str(self._path), self._frames, fps=self._fps,
            )
        else:
            # Fallback: save frames as numbered PNGs
            stem = self._path.stem
            frames_dir = self._path.parent / f"{stem}_frames"
            frames_dir.mkdir(parents=True, exist_ok=True)
            for i, frame in enumerate(self._frames):
                from PIL import Image as PILImage
                img = PILImage.fromarray(frame)
                img.save(str(frames_dir / f"frame_{i:04d}.png"))

        self._frames.clear()
