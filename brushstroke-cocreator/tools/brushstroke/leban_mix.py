from __future__ import annotations

import random
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

from tools.brushstroke.dab import generate_dab
from tools.brushstroke.float import add_dry_brush_effect, draw_stroke, random_curve
from tools.brushstroke.press import (
    create_brush_stamp,
    paste as paste_press_stamp,
    transform_stamp,
)
from tools.brushstroke.wring import add_ink_texture, draw_ribbon, generate_curve, thickness_profile


def _stamp_dabs(
    canvas: np.ndarray,
    rng_py: random.Random,
    count: int,
    width: int,
    height: int,
) -> None:
    for _ in range(count):
        dab = generate_dab(size=rng_py.randint(64, 128), rng=rng_py)
        scale = rng_py.uniform(0.45, 1.2)
        new_w = max(8, int(dab.shape[1] * scale))
        new_h = max(8, int(dab.shape[0] * scale))
        dab_img = Image.fromarray(dab, mode="L").resize((new_w, new_h), Image.NEAREST)
        dab_scaled = np.array(dab_img, dtype=np.uint8)
        x = rng_py.randint(0, max(0, width - new_w))
        y = rng_py.randint(0, max(0, height - new_h))
        patch = canvas[y : y + new_h, x : x + new_w]
        patch[dab_scaled > 0] = 0


def render_leban_mix(
    width: int,
    height: int,
    rng: np.random.Generator,
    rng_py: random.Random,
    curves_float: list[np.ndarray],
    stamps_press: list[tuple[np.ndarray, int, int]],
    ribbons_wring: list[tuple[np.ndarray, np.ndarray]],
    dab_count: int,
) -> np.ndarray:
    canvas = np.ones((height, width), dtype=np.uint8) * 255

    for pts in curves_float:
        draw_stroke(canvas, pts, rng)
    for stamp, px, py in stamps_press:
        paste_press_stamp(canvas, stamp, px, py)
    for pts, thick in ribbons_wring:
        draw_ribbon(canvas, pts, thick, rng)

    _stamp_dabs(canvas, rng_py, dab_count, width, height)
    canvas = add_dry_brush_effect(canvas, rng)
    canvas = add_ink_texture(canvas, rng)
    return canvas


def export_sketchbook_leban_mix(
    output_dir: str,
    count: int = 10,
    width: int = 768,
    height: int = 1024,
) -> list[str]:
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    previous = b"seed:sketchbook_leban_mix"

    cumulative_float: list[np.ndarray] = []
    cumulative_press: list[tuple[np.ndarray, int, int]] = []
    cumulative_wring: list[tuple[np.ndarray, np.ndarray]] = []
    cumulative_dab = 0

    for index in range(1, count + 1):
        seed = zlib.crc32(previous) & 0xFFFFFFFF
        rng = np.random.default_rng(seed & 0xFFFFFFFFFFFFFFFF)
        rng_py = random.Random(int(seed))

        n_float = max(1, min(int(rng.poisson(float(rng.gamma(1.8, 1.0)))), 5))
        n_press = max(1, min(int(rng.poisson(float(rng.gamma(2.0, 1.8)))), 12))
        n_wring = max(1, min(int(rng.poisson(float(rng.gamma(1.6, 1.0)))), 3))
        n_dab = max(2, min(int(rng.poisson(float(rng.gamma(2.2, 2.0)))), 24))

        for _ in range(n_float):
            cumulative_float.append(random_curve(rng, width, height))

        for _ in range(n_press):
            stamp = create_brush_stamp(rng)
            stamp = transform_stamp(stamp, rng)
            sh, sw = stamp.shape
            if sw >= width or sh >= height:
                continue
            px = int(rng.integers(0, width - sw))
            py = int(rng.integers(0, height - sh))
            cumulative_press.append((stamp, px, py))

        for _ in range(n_wring):
            n_pts = int(rng.integers(120, 260))
            pts = generate_curve(rng, width, height, n=n_pts)
            thick = thickness_profile(rng, len(pts))
            cumulative_wring.append((pts, thick))

        cumulative_dab += n_dab
        canvas = render_leban_mix(
            width=width,
            height=height,
            rng=rng,
            rng_py=rng_py,
            curves_float=cumulative_float,
            stamps_press=cumulative_press,
            ribbons_wring=cumulative_wring,
            dab_count=cumulative_dab,
        )
        out_path = target / f"sketch_{index}.png"
        Image.fromarray(canvas, mode="L").save(out_path)
        previous = out_path.read_bytes()
        saved.append(str(out_path))

    return saved
