from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


_FRAME_PATTERN = re.compile(r"sketch_(\d+)\.png$")


def _sorted_sketch_frames(sketchbook_dir: Path) -> list[Path]:
    frames: list[tuple[int, Path]] = []
    for path in sketchbook_dir.glob("sketch_*.png"):
        match = _FRAME_PATTERN.search(path.name)
        if match:
            frames.append((int(match.group(1)), path))
    frames.sort(key=lambda item: item[0])
    return [path for _, path in frames]


def sketchbook_to_mp4(
    sketchbook_dir: str,
    output_path: str,
    fps: int = 12,
) -> str:
    """
    Convert a sketchbook folder (sketch_1.png ... sketch_N.png) into an MP4.
    """
    source_dir = Path(sketchbook_dir)
    if not source_dir.exists():
        raise FileNotFoundError(f"Sketchbook directory not found: {source_dir}")

    frames = _sorted_sketch_frames(source_dir)
    if not frames:
        raise ValueError(f"No sketch_*.png frames found in: {source_dir}")

    first = np.array(Image.open(frames[0]).convert("L"), dtype=np.uint8)
    height, width = first.shape

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out), fourcc, float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer for: {out}")

    try:
        for frame_path in frames:
            img = np.array(Image.open(frame_path).convert("L"), dtype=np.uint8)
            if img.shape != (height, width):
                img = np.array(
                    Image.fromarray(img, mode="L").resize((width, height), Image.Resampling.BILINEAR),
                    dtype=np.uint8,
                )
            bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            writer.write(bgr)
    finally:
        writer.release()

    return str(out)
