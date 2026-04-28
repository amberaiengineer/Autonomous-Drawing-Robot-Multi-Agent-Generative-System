from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def generate_dab(size: int = 128, rng: random.Random | None = None) -> np.ndarray:
    rng = rng or random.Random()
    canvas = np.zeros((size, size), dtype=np.uint8)

    center = (size // 2, size // 2)
    axes = (
        rng.randint(size // 8, size // 3),
        rng.randint(size // 12, size // 4),
    )
    angle = rng.uniform(0, 180)

    # Draw a rotated filled ellipse as base dab.
    pil = Image.fromarray(canvas, mode="L")
    draw = ImageDraw.Draw(pil)
    bbox = [
        center[0] - axes[0],
        center[1] - axes[1],
        center[0] + axes[0],
        center[1] + axes[1],
    ]
    draw.ellipse(bbox, fill=255)
    pil = pil.rotate(angle, fillcolor=0)
    canvas = np.array(pil, dtype=np.uint8)

    noise = np.random.randint(0, 50, (size, size), dtype=np.uint8)
    canvas = np.clip(canvas.astype(np.int16) - noise.astype(np.int16), 0, 255).astype(np.uint8)
    canvas = (canvas >= 127).astype(np.uint8) * 255

    kernel_size = rng.choice([2, 3, 4])
    if rng.random() > 0.5:
        canvas = _binary_erode(canvas, kernel_size)
    else:
        canvas = _binary_dilate(canvas, kernel_size)

    return canvas


def generate_dab_pattern(
    width: int = 512,
    height: int = 512,
    num_dabs: int = 40,
    seed: int | None = None,
) -> np.ndarray:
    rng = random.Random(seed)
    canvas = np.ones((height, width), dtype=np.uint8) * 255

    for _ in range(num_dabs):
        dab = generate_dab(size=rng.randint(64, 128), rng=rng)
        scale = rng.uniform(0.45, 1.2)
        new_w = max(8, int(dab.shape[1] * scale))
        new_h = max(8, int(dab.shape[0] * scale))
        dab_img = Image.fromarray(dab, mode="L").resize((new_w, new_h), Image.NEAREST)
        dab_scaled = np.array(dab_img, dtype=np.uint8)

        x = rng.randint(0, max(0, width - new_w))
        y = rng.randint(0, max(0, height - new_h))
        patch = canvas[y : y + new_h, x : x + new_w]
        # Stamp black dab over white background.
        patch[dab_scaled > 0] = 0

    return canvas


def export_dab_pattern(
    output_path: str,
    width: int = 512,
    height: int = 512,
    num_dabs: int = 40,
    seed: int | None = None,
) -> str:
    canvas = generate_dab_pattern(
        width=width,
        height=height,
        num_dabs=num_dabs,
        seed=seed,
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas, mode="L").save(out)
    return str(out)


def _binary_erode(binary: np.ndarray, kernel_size: int) -> np.ndarray:
    mask = binary > 0
    pad = kernel_size // 2
    padded = np.pad(mask, pad_width=pad, mode="constant", constant_values=False)
    out = np.ones_like(mask, dtype=bool)
    for dy in range(kernel_size):
        for dx in range(kernel_size):
            out &= padded[dy : dy + mask.shape[0], dx : dx + mask.shape[1]]
    return out.astype(np.uint8) * 255


def _binary_dilate(binary: np.ndarray, kernel_size: int) -> np.ndarray:
    mask = binary > 0
    pad = kernel_size // 2
    padded = np.pad(mask, pad_width=pad, mode="constant", constant_values=False)
    out = np.zeros_like(mask, dtype=bool)
    for dy in range(kernel_size):
        for dx in range(kernel_size):
            out |= padded[dy : dy + mask.shape[0], dx : dx + mask.shape[1]]
    return out.astype(np.uint8) * 255
