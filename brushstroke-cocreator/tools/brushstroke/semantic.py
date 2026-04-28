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

##  Explain the code """" in one paragraph below
# `TOOL_NAMES` is the core action set for this semantic renderer: 
# it defines the four stroke tools (`dab`, `float`, `press`, `wring`) 
# that the policy can choose from, and that same set is reused consistently by the 
# feature-to-bias mapping, graph-based transition prior, diffusion smoothing, and weighted sampling step, 
# ensuring each timestep picks one coherent tool based on both the current canvas state and previous tool context before drawing additively
# onto the evolving sketch.

TOOL_NAMES = ("dab", "float", "press", "wring")

# Graph topology transition prior.
TOOL_GRAPH = {
    "dab": {"dab": 0.1, "float": 0.4, "press": 0.3, "wring": 0.2},
    "float": {"dab": 0.1, "float": 0.2, "press": 0.3, "wring": 0.4},
    "press": {"dab": 0.4, "float": 0.2, "press": 0.1, "wring": 0.3},
    "wring": {"dab": 0.2, "float": 0.5, "press": 0.3, "wring": 0.0},
}


def _extract_features(canvas: np.ndarray) -> dict[str, float]:
    black_ratio = float(np.mean(canvas < 200))
    gy, gx = np.gradient(canvas.astype(np.float32))
    edge_strength = float(np.mean(np.sqrt(gx * gx + gy * gy)) / 255.0)
    orientation_bias = float(abs(np.mean(np.sign(gx))) + abs(np.mean(np.sign(gy)))) * 0.5
    roughness = float(np.std(canvas.astype(np.float32)) / 255.0)
    return {
        "density": black_ratio,
        "edge_strength": edge_strength,
        "orientation_bias": orientation_bias,
        "roughness": roughness,
    }


def _feature_bias(features: dict[str, float]) -> dict[str, float]:
    return {
        "dab": max(0.05, (0.4 - features["density"]) + features["roughness"] * 0.3),
        "float": max(
            0.05, features["edge_strength"] * 0.6 + (1 - features["orientation_bias"]) * 0.4
        ),
        "press": max(0.05, (0.6 - features["density"]) * 0.7),
        "wring": max(0.05, features["roughness"] * 0.7 + features["edge_strength"] * 0.3),
    }


def _propagate(prev_tool: str, node_bias: dict[str, float]) -> dict[str, float]:
    scores: dict[str, float] = {}
    for tool in TOOL_NAMES:
        graph_influence = TOOL_GRAPH.get(prev_tool, {}).get(tool, 0.25)
        scores[tool] = node_bias[tool] * 0.6 + graph_influence * 0.4
    return scores


def _diffuse(node_bias: dict[str, float], steps: int = 2, alpha: float = 0.7) -> dict[str, float]:
    state = node_bias.copy()
    for _ in range(steps):
        new_state: dict[str, float] = {}
        for t in TOOL_NAMES:
            incoming = sum(state[src] * TOOL_GRAPH[src].get(t, 0.0) for src in TOOL_NAMES)
            new_state[t] = alpha * state[t] + (1 - alpha) * incoming
        state = new_state
    return state


def _choose_tool(rng: np.random.Generator, scores: dict[str, float]) -> str:
    names = list(TOOL_NAMES)
    weights = np.array([scores[n] for n in names], dtype=np.float64)
    probs = weights / np.sum(weights)
    idx = int(rng.choice(np.arange(len(names)), p=probs))
    return names[idx]


def _apply_float(canvas: np.ndarray, rng: np.random.Generator, width: int, height: int) -> None:
    n = max(1, min(int(rng.poisson(float(rng.gamma(1.8, 1.0)))), 4))
    for _ in range(n):
        draw_stroke(canvas, random_curve(rng, width, height), rng)


def _apply_press(canvas: np.ndarray, rng: np.random.Generator, width: int, height: int) -> None:
    n = max(1, min(int(rng.poisson(float(rng.gamma(2.0, 1.5)))), 8))
    for _ in range(n):
        stamp = transform_stamp(create_brush_stamp(rng), rng)
        sh, sw = stamp.shape
        if sw >= width or sh >= height:
            continue
        px = int(rng.integers(0, width - sw))
        py = int(rng.integers(0, height - sh))
        paste_press_stamp(canvas, stamp, px, py)


def _wring_bbox_with_padding(pts: np.ndarray, thick: np.ndarray, pad: int = 14) -> tuple[int, int, int, int]:
    radius = int(max(1, np.max(thick) // 2))
    x0 = int(np.min(pts[:, 0])) - radius - pad
    y0 = int(np.min(pts[:, 1])) - radius - pad
    x1 = int(np.max(pts[:, 0])) + radius + pad
    y1 = int(np.max(pts[:, 1])) + radius + pad
    return x0, y0, x1, y1


def _wring_is_separate(
    pts: np.ndarray,
    thick: np.ndarray,
    existing: list[tuple[np.ndarray, np.ndarray]],
) -> bool:
    cx = float(np.mean(pts[:, 0]))
    cy = float(np.mean(pts[:, 1]))
    bbox = _wring_bbox_with_padding(pts, thick, pad=14)
    for e_pts, e_thick in existing:
        ex = float(np.mean(e_pts[:, 0]))
        ey = float(np.mean(e_pts[:, 1]))
        if (cx - ex) ** 2 + (cy - ey) ** 2 < 110.0**2:
            return False
        ebox = _wring_bbox_with_padding(e_pts, e_thick, pad=14)
        overlap_x = bbox[0] <= ebox[2] and ebox[0] <= bbox[2]
        overlap_y = bbox[1] <= ebox[3] and ebox[1] <= bbox[3]
        if overlap_x and overlap_y:
            return False
    return True


def _apply_wring(canvas: np.ndarray, rng: np.random.Generator, width: int, height: int) -> None:
    n = max(1, min(int(rng.poisson(float(rng.gamma(1.5, 1.0)))), 3))
    accepted: list[tuple[np.ndarray, np.ndarray]] = []
    for _ in range(n):
        for _attempt in range(12):
            pts = generate_curve(rng, width, height, n=int(rng.integers(120, 240)))
            thick = thickness_profile(rng, len(pts))
            if not _wring_is_separate(pts, thick, accepted):
                continue
            draw_ribbon(canvas, pts, thick, rng)
            accepted.append((pts, thick))
            break


def _apply_dab(canvas: np.ndarray, seed: int, width: int, height: int) -> None:
    rng_py = random.Random(seed)
    n = max(2, min(int(np.random.default_rng(seed).poisson(10)), 20))
    for _ in range(n):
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


def export_sketchbook_semantic(
    output_dir: str,
    count: int = 10,
    width: int = 768,
    height: int = 1024,
    input_path: str | None = None,
) -> list[str]:
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)

    # Always start from an empty canvas. Input image is used as reference only.
    canvas = np.ones((height, width), dtype=np.uint8) * 255
    reference_canvas: np.ndarray | None = None
    if input_path:
        src = Image.open(input_path).convert("L").resize((width, height), Image.Resampling.BILINEAR)
        reference_canvas = np.array(src, dtype=np.uint8)

    saved: list[str] = []
    previous = b"seed:sketchbook_semantic"
    prev_tool = "dab"

    for i in range(1, count + 1):
        seed = zlib.crc32(previous) & 0xFFFFFFFF
        rng = np.random.default_rng(seed)
        features = _extract_features(canvas)
        if reference_canvas is not None:
            ref = _extract_features(reference_canvas)
            # Bias decisions toward matching reference style statistics.
            features = {
                k: float(0.7 * features[k] + 0.3 * ref[k]) for k in features
            }
        node_bias = _feature_bias(features)
        node_bias = _diffuse(node_bias, steps=2)
        scores = _propagate(prev_tool, node_bias)
        tool = _choose_tool(rng, scores)
        prev_tool = tool

        if tool == "float":
            _apply_float(canvas, rng, width, height)
            canvas = add_dry_brush_effect(canvas, rng)
        elif tool == "press":
            _apply_press(canvas, rng, width, height)
        elif tool == "wring":
            _apply_wring(canvas, rng, width, height)
            canvas = add_ink_texture(canvas, rng)
        else:
            _apply_dab(canvas, seed, width, height)

        out_path = target / f"sketch_{i}.png"
        Image.fromarray(canvas, mode="L").save(out_path)
        previous = out_path.read_bytes()
        saved.append(str(out_path))

    return saved