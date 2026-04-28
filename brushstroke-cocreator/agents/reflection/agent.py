from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from PIL import Image

from agents.reflection.relection import extract_correction_signal, run_sketch_reflection
from core.state.global_state import GlobalState


def _extract_tool_history(state: GlobalState) -> list[str]:
    tools: list[str] = []
    for prompt in state.memory.recent_prompts:
        match = re.search(r"tool=(dab|float|press|wring)\b", prompt)
        if match:
            tools.append(match.group(1))
    return tools


def _resolve_visual_arrays(state: GlobalState) -> tuple[np.ndarray | None, np.ndarray | None]:
    canvas = getattr(state, "canvas", None)
    target = getattr(state, "target", None)

    if isinstance(canvas, np.ndarray) and isinstance(target, np.ndarray):
        return canvas, target

    target_image_path = getattr(state, "target_image_path", None)
    if isinstance(target_image_path, str) and target_image_path:
        try:
            target = np.array(Image.open(target_image_path).convert("L"), dtype=np.uint8)
        except Exception:
            target = None

    canvas_image_path = getattr(state, "canvas_image_path", None)
    if isinstance(canvas_image_path, str) and canvas_image_path:
        try:
            canvas = np.array(Image.open(canvas_image_path).convert("L"), dtype=np.uint8)
        except Exception:
            canvas = None

    # Optional fallback: if a latest rendered canvas path is provided in candidate-like data.
    if canvas is None and state.candidates:
        latest = state.candidates[-1]
        latest_path = getattr(latest, "image_path", None)
        if isinstance(latest_path, str) and Path(latest_path).exists():
            try:
                canvas = np.array(Image.open(latest_path).convert("L"), dtype=np.uint8)
            except Exception:
                canvas = None

    if isinstance(canvas, np.ndarray) and isinstance(target, np.ndarray):
        return canvas, target
    return None, None


def run_reflection(state: GlobalState) -> GlobalState:
    tool_history = _extract_tool_history(state)
    canvas, target = _resolve_visual_arrays(state)

    if canvas is not None and target is not None:
        try:
            result = run_sketch_reflection(canvas, target, tool_history)
            reflection_text = result.get("reflection", "").strip()
            correction_signal = result.get("correction_signal", "neutral")
            if reflection_text:
                state.memory.reflection_notes.append(reflection_text)
            state.objective = f"{state.objective} correction={correction_signal}"
            return state
        except Exception:
            # Keep reflection stage robust even if the LLM/visual path fails.
            pass

    # Fallback: preserve previous lightweight behavior.
    if state.memory.reflection_notes:
        note = state.memory.reflection_notes[-1]
        correction_signal = extract_correction_signal(note)
        state.objective = f"{state.objective} refine:{note} correction={correction_signal}"
    return state
