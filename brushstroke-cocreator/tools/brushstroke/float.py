"""
Laban *float*-style brushmark workflow: smooth flowing curves, variable thickness,
optional edge jitter, light dry-brush texture. No OpenCV; uses NumPy + Pillow.
"""
from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
from PIL import Image


def random_curve(
    rng: np.random.Generator,
    width: int,
    height: int,
    num_points: int = 200,
) -> np.ndarray:
    t = np.linspace(0, 1, num_points, dtype=np.float64)
    frequency = float(rng.uniform(0.5, 2.0))
    x = np.sin(2 * np.pi * t * frequency) * 50.0
    y = t * float(height)
    x = x + np.cumsum(rng.normal(0.0, 2.0, size=num_points))
    x = x + float(rng.uniform(width * 0.2, width * 0.8))
    x = np.clip(x, 0, width - 1)
    y = np.clip(y, 0, height - 1)
    return np.stack([x, y], axis=1).astype(np.int32)


def _draw_thick_line(
    canvas: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    thickness: int,
) -> None:
    h, w = canvas.shape
    t = max(1, int(thickness))
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    x, y = x0, y0
    while True:
        for oy in range(-t, t + 1):
            for ox in range(-t, t + 1):
                px, py = x + ox, y + oy
                if 0 <= px < w and 0 <= py < h:
                    canvas[py, px] = 0
        if x == x1 and y == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x += sx
        if e2 < dx:
            err += dx
            y += sy


def draw_stroke(canvas: np.ndarray, pts: np.ndarray, rng: np.random.Generator) -> None:
    for i in range(len(pts) - 1):
        p1 = (int(pts[i, 0]), int(pts[i, 1]))
        p2 = (int(pts[i + 1, 0]), int(pts[i + 1, 1]))
        thickness = int(rng.uniform(3, 15))
        _draw_thick_line(canvas, p1[0], p1[1], p2[0], p2[1], max(1, thickness // 2))
        if rng.random() < 0.3:
            jitter = rng.integers(-2, 3, size=2)
            cx, cy = p1[0] + int(jitter[0]), p1[1] + int(jitter[1])
            r = max(1, thickness // 2)
            _fill_circle(canvas, cx, cy, r)


def _fill_circle(canvas: np.ndarray, cx: int, cy: int, r: int) -> None:
    h, w = canvas.shape
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= r * r:
                px, py = cx + dx, cy + dy
                if 0 <= px < w and 0 <= py < h:
                    canvas[py, px] = 0


def add_dry_brush_effect(canvas: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    noise = rng.normal(0.0, 10.0, size=canvas.shape)
    out = canvas.astype(np.float32) + noise.astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def render_curves_to_canvas(
    curves: list[np.ndarray],
    width: int,
    height: int,
    rng: np.random.Generator,
    dry_brush: bool = True,
) -> np.ndarray:
    canvas = np.ones((height, width), dtype=np.uint8) * 255
    for pts in curves:
        draw_stroke(canvas, pts, rng)
    if dry_brush:
        canvas = add_dry_brush_effect(canvas, rng)
    return canvas


def export_sketchbook_float(
    output_dir: str,
    count: int = 10,
    width: int = 768,
    height: int = 1024,
) -> list[str]:
    """
    Additive sketchbook: each step appends Poisson-sampled new flowing curves,
    then re-renders the full stack (float / gliding motion).
    """
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    previous = b"seed:sketchbook_float"
    cumulative: list[np.ndarray] = []

    for index in range(1, count + 1):
        seed = zlib.crc32(previous) & 0xFFFFFFFF
        rng = np.random.default_rng(seed & 0xFFFFFFFFFFFFFFFF)
        lam_strokes = float(rng.gamma(2.0, 1.0))
        n_strokes = int(rng.poisson(lam_strokes))
        n_strokes = max(1, min(n_strokes, 8))

        for _ in range(n_strokes):
            cumulative.append(random_curve(rng, width, height))

        canvas = render_curves_to_canvas(
            cumulative, width=width, height=height, rng=rng, dry_brush=True
        )
        out_path = target / f"sketch_{index}.png"
        Image.fromarray(canvas, mode="L").save(out_path)
        previous = out_path.read_bytes()
        saved.append(str(out_path))

    return saved
