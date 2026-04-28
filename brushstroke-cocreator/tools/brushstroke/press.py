"""
Laban *press*-style brushmarks: stamped ellipses with tapered tails, roughened edges,
light blur, random placement and rotation/scale — matching the intent of `press.py`
without OpenCV (NumPy + Pillow).
"""
from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def create_brush_stamp(rng: np.random.Generator, size: int = 180) -> np.ndarray:
    img = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(img)
    cx = size // 2
    cy = size // 2
    ax = int(rng.integers(size // 6, size // 3))
    ay = int(rng.integers(size // 18, size // 8))
    draw.ellipse([cx - ax, cy - ay, cx + ax, cy + ay], fill=255)

    tail_len = int(rng.integers(size // 6, size // 3))
    tail_width = int(rng.integers(2, 10))
    y_j = int(rng.integers(-8, 9))
    draw.line(
        [(cx + ax, cy), (cx + ax + tail_len, cy + y_j)],
        fill=255,
        width=tail_width,
    )

    arr = np.array(img, dtype=np.uint8)
    noise = (rng.random((size, size)) > 0.985).astype(np.uint8) * 255
    arr = np.clip(arr.astype(np.int16) - noise.astype(np.int16), 0, 255).astype(np.uint8)
    pil = Image.fromarray(arr, mode="L")
    pil = pil.filter(ImageFilter.GaussianBlur(radius=1))
    return np.array(pil)


def transform_stamp(stamp: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    pil = Image.fromarray(stamp, mode="L")
    angle = float(rng.uniform(0, 360))
    scale = float(rng.uniform(0.5, 1.5))
    pil = pil.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=0)
    w, h = pil.size
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    pil = pil.resize((nw, nh), Image.Resampling.BILINEAR)
    return np.array(pil)


def paste(canvas: np.ndarray, stamp: np.ndarray, x: int, y: int) -> None:
    h, w = stamp.shape
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(canvas.shape[1], x + w)
    y2 = min(canvas.shape[0], y + h)

    sx1 = x1 - x
    sy1 = y1 - y
    sx2 = sx1 + (x2 - x1)
    sy2 = sy1 + (y2 - y1)

    region = canvas[y1:y2, x1:x2]
    mask = stamp[sy1:sy2, sx1:sx2]
    canvas[y1:y2, x1:x2] = np.minimum(region, 255 - mask)


def render_stamps_to_canvas(
    placements: list[tuple[np.ndarray, int, int]],
    width: int,
    height: int,
    rng: np.random.Generator,
    paper_grain: bool = True,
) -> np.ndarray:
    paper = np.ones((height, width), dtype=np.uint8) * 255
    for stamp, px, py in placements:
        paste(paper, stamp, px, py)
    if paper_grain:
        grain = rng.normal(0.0, 6.0, size=paper.shape).astype(np.float32)
        paper = np.clip(paper.astype(np.float32) + grain, 0, 255).astype(np.uint8)
    return paper


def export_sketchbook_press(
    output_dir: str,
    count: int = 10,
    width: int = 768,
    height: int = 1024,
) -> list[str]:
    """
    Additive sketchbook: each step adds Poisson-sampled new stamp placements,
    then re-composites the full stack (press / weighted impression).
    """
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    previous = b"seed:sketchbook_press"
    cumulative: list[tuple[np.ndarray, int, int]] = []

    for index in range(1, count + 1):
        seed = zlib.crc32(previous) & 0xFFFFFFFF
        rng = np.random.default_rng(seed & 0xFFFFFFFFFFFFFFFF)
        lam_stamps = float(rng.gamma(2.5, 2.0))
        n_stamps = int(rng.poisson(lam_stamps))
        n_stamps = max(1, min(n_stamps, 24))

        for _ in range(n_stamps):
            stamp = create_brush_stamp(rng)
            stamp = transform_stamp(stamp, rng)
            sh, sw = stamp.shape
            if sw >= width or sh >= height:
                continue
            px = int(rng.integers(0, width - sw))
            py = int(rng.integers(0, height - sh))
            cumulative.append((stamp, px, py))

        canvas = render_stamps_to_canvas(
            cumulative, width=width, height=height, rng=rng, paper_grain=True
        )
        out_path = target / f"sketch_{index}.png"
        Image.fromarray(canvas, mode="L").save(out_path)
        previous = out_path.read_bytes()
        saved.append(str(out_path))

    return saved
