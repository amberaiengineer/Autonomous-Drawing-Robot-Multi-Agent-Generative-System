"""
Laban *wring*-style brushmarks: loop-like curves with a thick→thin→thick pressure ribbon,
edge breakup, and pooled-ink texture — matching `wring.py` without OpenCV (NumPy + Pillow).
"""
from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter



def generate_curve(
    rng: np.random.Generator,
    width: int,
    height: int,
    n: int = 200,
) -> np.ndarray:
    t = np.linspace(0, 1, n, dtype=np.float64)
    # Smaller wring footprint: reduce oscillation amplitude and random drift.
    x = 75.0 * np.sin(2 * np.pi * t + float(rng.random()))
    y = 95.0 * np.sin(2 * np.pi * t * 0.5 + float(rng.random()))
    x = x + np.cumsum(rng.normal(0.0, 1.0, size=n))
    y = y + np.cumsum(rng.normal(0.0, 1.0, size=n))
    x = x + float(width // 2)
    y = y + float(height // 2)
    x = np.clip(x, 0, width - 1)
    y = np.clip(y, 0, height - 1)
    return np.stack([x, y], axis=1).astype(np.int32)


def thickness_profile(rng: np.random.Generator, n: int) -> np.ndarray:
    t = np.linspace(0, 1, n, dtype=np.float64)
    base = 4.0 + 8.0 * np.abs(np.sin(np.pi * t))
    noise = rng.normal(0.0, 1.0, size=n)
    return np.clip(base + noise, 1, 14).astype(np.int32)


def _draw_thick_line(
    canvas: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    half_width: int,
) -> None:
    h, w = canvas.shape
    t = max(1, int(half_width))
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


def _fill_circle(canvas: np.ndarray, cx: int, cy: int, r: int) -> None:
    h, w = canvas.shape
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= r * r:
                px, py = cx + dx, cy + dy
                if 0 <= px < w and 0 <= py < h:
                    canvas[py, px] = 0


def draw_ribbon(
    canvas: np.ndarray,
    pts: np.ndarray,
    thickness: np.ndarray,
    rng: np.random.Generator,
) -> None:
    for i in range(len(pts) - 1):
        p1 = (int(pts[i, 0]), int(pts[i, 1]))
        p2 = (int(pts[i + 1, 0]), int(pts[i + 1, 1]))
        hw = max(1, int(thickness[i]) // 2)
        _draw_thick_line(canvas, p1[0], p1[1], p2[0], p2[1], hw)
        if rng.random() < 0.2:
            jitter = rng.integers(-3, 4, size=2)
            cx = int(pts[i, 0]) + int(jitter[0])
            cy = int(pts[i, 1]) + int(jitter[1])
            r = max(1, int(thickness[i]) // 3)
            _fill_circle(canvas, cx, cy, r)


def add_ink_texture(canvas: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    noise = rng.normal(0.0, 15.0, size=canvas.shape).astype(np.float32)
    img = canvas.astype(np.float32) + noise
    mid = np.clip(img, 0, 255).astype(np.uint8)
    pil = Image.fromarray(mid, mode="L")
    blurred = pil.filter(ImageFilter.GaussianBlur(radius=4))
    blur = np.array(blurred, dtype=np.float32)
    out = 0.7 * img + 0.3 * blur
    return np.clip(out, 0, 255).astype(np.uint8)


def render_wring_to_canvas(
    ribbons: list[tuple[np.ndarray, np.ndarray]],
    width: int,
    height: int,
    rng: np.random.Generator,
    ink_texture: bool = True,
) -> np.ndarray:
    canvas = np.ones((height, width), dtype=np.uint8) * 255
    for pts, thick in ribbons:
        draw_ribbon(canvas, pts, thick, rng)
    if ink_texture:
        canvas = add_ink_texture(canvas, rng)
    return canvas


def _bbox_with_padding(pts: np.ndarray, thick: np.ndarray, pad: int = 10) -> tuple[int, int, int, int]:
    radius = int(max(1, np.max(thick) // 2))
    x0 = int(np.min(pts[:, 0])) - radius - pad
    y0 = int(np.min(pts[:, 1])) - radius - pad
    x1 = int(np.max(pts[:, 0])) + radius + pad
    y1 = int(np.max(pts[:, 1])) + radius + pad
    return x0, y0, x1, y1


def _is_separate_from_existing(
    pts: np.ndarray,
    thick: np.ndarray,
    existing: list[tuple[np.ndarray, np.ndarray]],
) -> bool:
    cx = float(np.mean(pts[:, 0]))
    cy = float(np.mean(pts[:, 1]))
    bbox = _bbox_with_padding(pts, thick, pad=10)
    for e_pts, e_thick in existing:
        ex = float(np.mean(e_pts[:, 0]))
        ey = float(np.mean(e_pts[:, 1]))
        # Keep ribbon centers reasonably apart.
        if (cx - ex) ** 2 + (cy - ey) ** 2 < 90.0**2:
            return False
        ebox = _bbox_with_padding(e_pts, e_thick, pad=10)
        # Avoid bounding-box overlap to keep ribbons visually separated.
        overlap_x = bbox[0] <= ebox[2] and ebox[0] <= bbox[2]
        overlap_y = bbox[1] <= ebox[3] and ebox[1] <= bbox[3]
        if overlap_x and overlap_y:
            return False
    return True


def export_sketchbook_wring(
    output_dir: str,
    count: int = 10,
    width: int = 768,
    height: int = 1024,
) -> list[str]:
    """
    Additive sketchbook: each step appends Poisson-sampled new wring ribbons,
    then re-renders the full stack.
    """
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    previous = b"seed:sketchbook_wring"
    cumulative: list[tuple[np.ndarray, np.ndarray]] = []

    for index in range(1, count + 1):
        seed = zlib.crc32(previous) & 0xFFFFFFFF
        rng = np.random.default_rng(seed & 0xFFFFFFFFFFFFFFFF)
        lam = float(rng.gamma(2.0, 1.0))
        n_ribbons = int(rng.poisson(lam))
        n_ribbons = max(1, min(n_ribbons, 6))

        for _ in range(n_ribbons):
            # Retry sampling so each new wring ribbon stays separated.
            accepted = False
            for _attempt in range(10):
                n_pts = int(rng.integers(120, 260))
                pts = generate_curve(rng, width, height, n=n_pts)
                thick = thickness_profile(rng, len(pts))
                if _is_separate_from_existing(pts, thick, cumulative):
                    cumulative.append((pts, thick))
                    accepted = True
                    break
            if not accepted:
                # Fallback: skip if we cannot place a separated ribbon.
                continue

        canvas = render_wring_to_canvas(
            cumulative, width=width, height=height, rng=rng, ink_texture=True
        )
        out_path = target / f"sketch_{index}.png"
        Image.fromarray(canvas, mode="L").save(out_path)
        previous = out_path.read_bytes()
        saved.append(str(out_path))

    return saved
