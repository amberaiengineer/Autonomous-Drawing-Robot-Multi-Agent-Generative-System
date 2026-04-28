from __future__ import annotations

import importlib
import os
import random
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from tools.brushstroke.dab import generate_dab


DEFAULT_ENGINE_REPO = "https://github.com/nv-tlabs/brushstroke_engine.git"


@dataclass
class ToolConnectionStatus:
    ok: bool
    mode: str
    details: str


class BrushstrokeClient:
    """Adapter for Brushstroke Engine with safe local fallback."""

    def __init__(self) -> None:
        self.engine_repo = os.getenv("BRUSHSTROKE_ENGINE_REPO", DEFAULT_ENGINE_REPO)
        self._engine_module_name = os.getenv("BRUSHSTROKE_ENGINE_MODULE", "brushstroke_engine")
        self._engine = self._try_load_engine()

    def _try_load_engine(self):
        try:
            return importlib.import_module(self._engine_module_name)
        except Exception:
            return None

    def health_check(self) -> ToolConnectionStatus:
        if self._engine is None:
            return ToolConnectionStatus(
                ok=True,
                mode="mock",
                details=(
                    "Engine module not installed; using mock renderer. "
                    f"Target repo: {self.engine_repo}"
                ),
            )
        return ToolConnectionStatus(
            ok=True,
            mode="engine",
            details=f"Loaded module '{self._engine_module_name}'.",
        )

    def render_strokes(self, prompt: str, seed: int = 0) -> list[dict]:
        # Monochrome primitives only: black dot + black line.
        rng = random.Random(seed)
        offset = abs(seed) % 8
        dot_count = rng.choices([1, 2, 3, 4, 5], weights=[2, 4, 5, 3, 1], k=1)[0]
        line_count = rng.choices([1, 2, 3, 4], weights=[4, 4, 2, 1], k=1)[0]
        marks: list[dict] = []

        for i in range(dot_count):
            marks.append(
                {
                    "type": "dot",
                    "x": (offset + i * 2) % 12,
                    "y": ((offset // 2) + i * 3) % 12,
                    "size": 4 + ((offset + i) % 6),
                    "prompt": prompt,
                }
            )

        for j in range(line_count):
            marks.append(
                {
                    "type": "line",
                    "x1": 12 + ((offset + j * 3) % 16) * 10,
                    "y1": 12 + ((offset + j * 5) % 16) * 10,
                    "x2": 220 - ((offset + j * 7) % 14) * 8,
                    "y2": 220 - ((offset + j * 4) % 14) * 8,
                    "thickness": 1 + ((offset + j) % 3),
                    "prompt": prompt,
                }
            )

        if self._engine is None:
            return marks
        for mark in marks:
            mark["source"] = self._engine_module_name
        return marks

    def render_laban_stroke(self, action: str, seed: int = 0) -> list[dict]:
        """Generate one monochrome, single-component Laban stroke study."""
        rng = random.Random(seed)
        action_key = action.strip().lower()
        profiles = {
            "floating": {"component": "line", "thickness": (1, 1), "spread": 10},
            "dabbing": {"component": "dot", "size": (4, 6)},
            "wringing": {"component": "line", "thickness": (3, 4), "spread": 16},
            "thrusting": {"component": "line", "thickness": (3, 4), "spread": 6},
            "pressing": {"component": "dot", "size": (8, 11)},
            "flicking": {"component": "line", "thickness": (1, 2), "spread": 22},
            "slashing": {"component": "line", "thickness": (2, 4), "spread": 26},
            "gliding": {"component": "line", "thickness": (1, 2), "spread": 14},
        }
        profile = profiles.get(action_key, profiles["gliding"])
        if profile["component"] == "dot":
            return [
                {
                    "type": "dot",
                    "x": rng.randint(1, 12),
                    "y": rng.randint(1, 12),
                    "size": rng.randint(*profile["size"]),
                    "prompt": action_key,
                }
            ]

        x1 = rng.randint(10, 240)
        y1 = rng.randint(10, 240)
        dx = rng.randint(-profile["spread"], profile["spread"]) * 4
        dy = rng.randint(-profile["spread"], profile["spread"]) * 4
        return [
                {
                    "type": "line",
                    "x1": x1,
                    "y1": y1,
                    "x2": max(0, min(255, x1 + dx)),
                    "y2": max(0, min(255, y1 + dy)),
                    "thickness": rng.randint(*profile["thickness"]),
                    "prompt": action_key,
                }
        ]

    def export_demo_sketch(self, output_path: str, prompt: str = "demo sketch") -> str:
        strokes = self.render_strokes(prompt=prompt)
        canvas = _render_strokes_to_rgb(strokes=strokes, width=256, height=256)
        resolved = Path(output_path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        _write_png(path=resolved, rgb=canvas, width=256, height=256)
        return str(resolved)

    def export_sketchbook(
        self,
        output_dir: str,
        count: int = 10,
        base_prompt: str = "sketchbook sequence",
    ) -> list[str]:
        target = Path(output_dir)
        target.mkdir(parents=True, exist_ok=True)

        saved_files: list[str] = []
        cumulative_strokes: list[dict] = []
        previous_image_bytes = b"seed:sketchbook"

        for index in range(1, count + 1):
            seed = zlib.crc32(previous_image_bytes) & 0xFFFFFFFF
            prompt = f"{base_prompt} step={index}"
            if saved_files:
                prev_name = Path(saved_files[-1]).name
                prompt = f"{prompt} from={prev_name}"

            new_strokes = self.render_strokes(prompt=prompt, seed=seed)
            cumulative_strokes.extend(new_strokes)
            canvas = _render_strokes_to_rgb(
                strokes=cumulative_strokes,
                width=256,
                height=256,
            )
            output_path = target / f"sketch_{index}.png"
            _write_png(path=output_path, rgb=canvas, width=256, height=256)
            previous_image_bytes = output_path.read_bytes()
            saved_files.append(str(output_path))

        return saved_files

    def export_laban_strokes(self, output_dir: str) -> list[str]:
        actions = [
            "floating",
            "dabbing",
            "wringing",
            "thrusting",
            "pressing",
            "flicking",
            "slashing",
            "gliding",
        ]
        target = Path(output_dir)
        target.mkdir(parents=True, exist_ok=True)
        saved_files: list[str] = []

        for idx, action in enumerate(actions, start=1):
            marks = self.render_laban_stroke(action=action, seed=1000 + idx * 97)
            canvas = _render_strokes_to_rgb(strokes=marks, width=256, height=256)
            output_path = target / f"{action}.png"
            _write_png(path=output_path, rgb=canvas, width=256, height=256)
            saved_files.append(str(output_path))

        return saved_files

    def export_sketchbook_dab(
        self,
        output_dir: str,
        count: int = 10,
        base_prompt: str = "sketchbook dab sequence",
        width: int = 256,
        height: int = 256,
    ) -> list[str]:
        """Additive sketchbook with dots, lines, and procedural dabs; counts sampled per step."""
        target = Path(output_dir)
        target.mkdir(parents=True, exist_ok=True)

        saved_files: list[str] = []
        cumulative_strokes: list[dict] = []
        previous_image_bytes = b"seed:sketchbook_dab"

        for index in range(1, count + 1):
            seed = zlib.crc32(previous_image_bytes) & 0xFFFFFFFF
            prompt = f"{base_prompt} step={index}"
            if saved_files:
                prev_name = Path(saved_files[-1]).name
                prompt = f"{prompt} from={prev_name}"

            new_strokes = self.render_brushmarks_probabilistic(
                prompt=prompt,
                seed=seed,
                canvas_width=width,
                canvas_height=height,
            )
            cumulative_strokes.extend(new_strokes)
            canvas = _render_strokes_to_rgb(
                strokes=cumulative_strokes,
                width=width,
                height=height,
            )
            output_path = target / f"sketch_{index}.png"
            _write_png(path=output_path, rgb=canvas, width=width, height=height)
            previous_image_bytes = output_path.read_bytes()
            saved_files.append(str(output_path))

        return saved_files

    def render_brushmarks_probabilistic(
        self,
        prompt: str,
        seed: int,
        canvas_width: int = 256,
        canvas_height: int = 256,
    ) -> list[dict]:
        """Sample dot/line/dab counts from a hierarchical probability space (Gamma–Poisson)."""
        rng_py = random.Random(seed)
        rng_np = np.random.default_rng(seed & 0xFFFFFFFF)

        # Rates drawn from Gamma → Poisson counts (no fixed integers).
        lam_dots = float(rng_np.gamma(shape=2.5, scale=1.2))
        lam_lines = float(rng_np.gamma(shape=2.2, scale=1.0))
        lam_dabs = float(rng_np.gamma(shape=1.5, scale=0.8))

        dot_count = int(rng_np.poisson(lam_dots))
        line_count = int(rng_np.poisson(lam_lines))
        dab_count = int(rng_np.poisson(lam_dabs))

        dot_count = max(0, min(dot_count, 12))
        line_count = max(0, min(line_count, 10))
        dab_count = max(0, min(dab_count, 6))

        offset = abs(seed) % 8
        marks: list[dict] = []

        for i in range(dot_count):
            marks.append(
                {
                    "type": "dot",
                    "x": (offset + i * 2 + rng_py.randint(0, 3)) % 14,
                    "y": ((offset // 2) + i * 3 + rng_py.randint(0, 2)) % 14,
                    "size": 3 + rng_py.randint(1, 8),
                    "prompt": prompt,
                }
            )

        for j in range(line_count):
            marks.append(
                {
                    "type": "line",
                    "x1": rng_py.randint(8, canvas_width - 40),
                    "y1": rng_py.randint(8, canvas_height - 40),
                    "x2": rng_py.randint(8, canvas_width - 8),
                    "y2": rng_py.randint(8, canvas_height - 8),
                    "thickness": rng_py.randint(1, 4),
                    "prompt": prompt,
                }
            )

        for _ in range(dab_count):
            dab_size = rng_py.randint(24, 72)
            dab_img = generate_dab(size=dab_size, rng=rng_py)
            scale = rng_py.uniform(0.35, 1.0)
            new_w = max(8, int(dab_img.shape[1] * scale))
            new_h = max(8, int(dab_img.shape[0] * scale))

            dab_small = np.array(
                Image.fromarray(dab_img, mode="L").resize((new_w, new_h), Image.NEAREST),
                dtype=np.uint8,
            )
            ox = rng_py.randint(0, max(0, canvas_width - new_w))
            oy = rng_py.randint(0, max(0, canvas_height - new_h))
            marks.append(
                {
                    "type": "dab",
                    "dab": dab_small,
                    "x": ox,
                    "y": oy,
                    "prompt": prompt,
                }
            )

        if self._engine is None:
            return marks
        for mark in marks:
            if mark.get("type") != "dab":
                mark["source"] = self._engine_module_name
        return marks


def _render_strokes_to_rgb(strokes: list[dict], width: int, height: int) -> bytearray:
    # White background RGB buffer.
    rgb = bytearray([255, 255, 255] * width * height)
    for stroke in strokes:
        stroke_type = str(stroke.get("type", "dot")).lower()
        if stroke_type == "line":
            _draw_line(
                rgb=rgb,
                width=width,
                height=height,
                x1=int(stroke.get("x1", 0)),
                y1=int(stroke.get("y1", 0)),
                x2=int(stroke.get("x2", width - 1)),
                y2=int(stroke.get("y2", height - 1)),
                thickness=max(1, int(stroke.get("thickness", 1))),
            )
        elif stroke_type == "dab":
            dab = stroke.get("dab")
            if dab is not None:
                ox = int(stroke.get("x", 0))
                oy = int(stroke.get("y", 0))
                _stamp_dab_bitmap(rgb=rgb, width=width, height=height, dab=dab, ox=ox, oy=oy)
        else:
            # Dot uses grid coordinates for quick composition.
            x = int(stroke.get("x", 0))
            y = int(stroke.get("y", 0))
            size = max(2, int(stroke.get("size", 6)))
            center_x = x * 16 + size
            center_y = y * 16 + size
            _draw_dot(
                rgb=rgb,
                width=width,
                height=height,
                cx=center_x,
                cy=center_y,
                radius=size,
            )
    return rgb


def _set_black(rgb: bytearray, width: int, height: int, px: int, py: int) -> None:
    if px < 0 or py < 0 or px >= width or py >= height:
        return
    idx = (py * width + px) * 3
    rgb[idx] = 0
    rgb[idx + 1] = 0
    rgb[idx + 2] = 0


def _draw_dot(
    rgb: bytearray,
    width: int,
    height: int,
    cx: int,
    cy: int,
    radius: int,
) -> None:
    r2 = radius * radius
    for py in range(cy - radius, cy + radius + 1):
        for px in range(cx - radius, cx + radius + 1):
            dx = px - cx
            dy = py - cy
            if dx * dx + dy * dy <= r2:
                _set_black(rgb, width, height, px, py)


def _draw_line(
    rgb: bytearray,
    width: int,
    height: int,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    thickness: int,
) -> None:
    dx = abs(x2 - x1)
    dy = abs(y2 - y1)
    sx = 1 if x1 < x2 else -1
    sy = 1 if y1 < y2 else -1
    err = dx - dy
    while True:
        for oy in range(-thickness, thickness + 1):
            for ox in range(-thickness, thickness + 1):
                _set_black(rgb, width, height, x1 + ox, y1 + oy)
        if x1 == x2 and y1 == y2:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x1 += sx
        if e2 < dx:
            err += dx
            y1 += sy


def _stamp_dab_bitmap(
    rgb: bytearray,
    width: int,
    height: int,
    dab: np.ndarray,
    ox: int,
    oy: int,
) -> None:
    h, w = dab.shape[:2]
    for dy in range(h):
        for dx in range(w):
            if dab[dy, dx] > 127:
                px, py = ox + dx, oy + dy
                _set_black(rgb, width, height, px, py)


def _chunk(tag: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
    return struct.pack("!I", len(payload)) + tag + payload + struct.pack("!I", crc)


def _write_png(path: Path, rgb: bytearray, width: int, height: int) -> None:
    raw = bytearray()
    row_len = width * 3
    for y in range(height):
        raw.append(0)  # Filter type 0 (None)
        start = y * row_len
        raw.extend(rgb[start : start + row_len])
    compressed = zlib.compress(bytes(raw), level=9)

    signature = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        signature
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", compressed)
        + _chunk(b"IEND", b"")
    )
    path.write_bytes(png)
