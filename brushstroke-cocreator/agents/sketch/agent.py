"""
Imitation planner agent for sketchbook generation.

Behavior:
- Given an input reference image, generate a 10-step sketchbook that moves toward
  the reference style.
- Always start from an empty canvas.
- Add marks step-by-step using the semantic tool-selection policy.

Example:
uv run python apps/cli.py sketchbook-agent --input input/Leban/float.png --count 10 --output-dir output/sketchbook_agent/float
"""


# The policy adapts to the reference image.

from __future__ import annotations

import json
import re
from typing import TypedDict, Any
from collections import defaultdict

import numpy as np
from PIL import Image
from langgraph.graph import END, START, StateGraph
from pathlib import Path

from actors.sketch_actor import SketchActor
from agents.reflection.relection import run_sketch_reflection
from core.state.global_state import GlobalState
from tools.brushstroke.semantic import (
    TOOL_GRAPH,
    _extract_features,
    _apply_float,
    _apply_press,
    _apply_wring,
    _apply_dab,
)
from tools.brushstroke.float import add_dry_brush_effect
from tools.brushstroke.wring import add_ink_texture
"""
✔ "Forward simulation imitation planner"
At each step:
Try all tools mentally.
Predict the effect.
Compare to your drawing.
Choose the best action.
Execute.
Learn from the result (optional extension).
"""

# =========================================================
# TOOL REGISTRY
# =========================================================

TOOL_NAMES = ("dab", "float", "press", "wring")
WRING_PENALTY = 0.06
STOCHASTIC_TEMPERATURE = 0.6
CORRECTION_TO_TOOL = {
    "float_bias": "float",
    "press_bias": "press",
    "dab_bias": "dab",
    "wring_bias": "wring",
}


# =========================================================
# STATE
# =========================================================

class SketchAgentState(TypedDict):
    model: GlobalState
    selected_tool: str


# =========================================================
# UTILITIES
# =========================================================

def _get_canvas(model: GlobalState) -> np.ndarray:
    if hasattr(model, "canvas") and model.canvas is not None:
        return model.canvas

    if model.candidates:
        try:
            img = Image.open(model.candidates[-1]).convert("L")
            return np.array(img, dtype=np.uint8)
        except Exception:
            pass

    return np.ones((1024, 768), dtype=np.uint8) * 255


def _get_target(model: GlobalState) -> np.ndarray | None:
    if not getattr(model, "target_image_path", None):
        return None
    try:
        return np.array(Image.open(model.target_image_path).convert("L"))
    except Exception:
        return None


def _extract_tool_history_from_memory(model: GlobalState) -> list[str]:
    tools: list[str] = []
    for prompt in model.memory.recent_prompts:
        match = re.search(r"\btool=(dab|float|press|wring)\b", prompt)
        if match:
            tools.append(match.group(1))
    return tools


# =========================================================
# SIMULATION LAYER (KEY ADDITION)
# =========================================================

def _simulate_tool(canvas: np.ndarray, tool: str) -> np.ndarray:
    """
    Cheap structural proxy of tool effect.
    (No rendering engine needed)
    """

    sim = canvas.copy().astype(np.float32)

    if tool == "dab":
        sim += np.random.normal(0, 5, sim.shape)

    elif tool == "float":
        sim = np.roll(sim, shift=2, axis=1)  # directional flow

    elif tool == "press":
        sim = np.clip(sim * 0.95, 0, 255)  # compression

    elif tool == "wring":
        sim = np.roll(sim, shift=3, axis=0) + np.sin(sim / 20) * 5

    return np.clip(sim, 0, 255)


def _similarity(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        b = np.array(Image.fromarray(b).resize(a.shape[::-1]))

    a = a.astype(np.float32) / 255.0
    b = b.astype(np.float32) / 255.0

    return float(1.0 - np.mean((a - b) ** 2))


# =========================================================
# TRUE IMITATION PLANNER
# =========================================================

def _plan_tool(model: GlobalState) -> str:
    canvas = _get_canvas(model)
    target = _get_target(model)
    tool_history = _extract_tool_history_from_memory(model)

# Fallback if no target.
    if target is None:
        return "dab"

    best_tool = "dab"
    best_score = -1.0
    correction_match = re.search(
        r"\bcorrection=(float_bias|press_bias|dab_bias|wring_bias|neutral)\b",
        model.objective,
    )
    preferred_tool = (
        CORRECTION_TO_TOOL.get(correction_match.group(1))
        if correction_match and correction_match.group(1) != "neutral"
        else None
    )
    last_tool = tool_history[-1] if tool_history else None
    repeated_streak = len(tool_history) >= 2 and tool_history[-1] == tool_history[-2]

    # -------------------------------------------------
    # Evaluate all tools before acting.
    # -------------------------------------------------
    for tool in TOOL_NAMES:
        sim_canvas = _simulate_tool(canvas, tool)
        score = _similarity(sim_canvas, target)
        if tool == "wring":
            score -= WRING_PENALTY
        if preferred_tool and tool == preferred_tool:
            # Small bias so reflection signal nudges, not overrides, planning.
            score += 0.02
        if last_tool and tool == last_tool:
            # Encourage switching tools across steps when gains are marginal.
            score -= 0.03
            if repeated_streak:
                score -= 0.02

        if score > best_score:
            best_score = score
            best_tool = tool

    return best_tool


def _plan_tool_from_arrays(
    canvas: np.ndarray,
    target: np.ndarray,
    tool_history: list[str] | None = None,
    remaining_steps: int = 1,
    rng: np.random.Generator | None = None,
    decision_trace: dict[str, Any] | None = None,
) -> str:
    if not tool_history:
        return "dab"

    best_tool = "dab"
    best_score = -1.0
    preferred_tool: str | None = None
    correction_signal = "neutral"
    last_tool = tool_history[-1] if tool_history else None
    repeated_streak = bool(tool_history and len(tool_history) >= 2 and tool_history[-1] == tool_history[-2])

    try:
        reflection = run_sketch_reflection(canvas, target, tool_history or [])
        correction_signal = reflection.get("correction_signal", "neutral")
        preferred_tool = CORRECTION_TO_TOOL.get(correction_signal)
    except Exception:
        # Reflection is optional in export mode; fallback to pure planner.
        preferred_tool = None

    # Look ahead a few steps so planning aligns with final reference similarity.
    lookahead_depth = max(1, min(3, remaining_steps))
    planner_rng = rng or np.random.default_rng()

    def _rollout_score(
        current_canvas: np.ndarray,
        depth: int,
        previous_tool: str | None,
        streak_active: bool,
    ) -> float:
        if depth <= 0:
            return _similarity(current_canvas, target)

        local_best = -1e9
        for rollout_tool in TOOL_NAMES:
            next_canvas = _simulate_tool(current_canvas, rollout_tool)
            rollout_score = _similarity(next_canvas, target)
            if rollout_tool == "wring":
                rollout_score -= WRING_PENALTY
            if preferred_tool and rollout_tool == preferred_tool:
                rollout_score += 0.02
            if previous_tool and rollout_tool == previous_tool:
                rollout_score -= 0.03
                if streak_active:
                    rollout_score -= 0.02

            future = _rollout_score(
                next_canvas,
                depth - 1,
                rollout_tool,
                previous_tool == rollout_tool,
            )
            # Blend immediate and future quality; bias toward final outcome.
            rollout_score = 0.35 * rollout_score + 0.65 * future
            local_best = max(local_best, rollout_score)
        return local_best

    tool_scores: list[float] = []
    for tool in TOOL_NAMES:
        sim_canvas = _simulate_tool(canvas, tool)
        score = _similarity(sim_canvas, target)
        if tool == "wring":
            score -= WRING_PENALTY
        if preferred_tool and tool == preferred_tool:
            score += 0.02
        if last_tool and tool == last_tool:
            score -= 0.03
            if repeated_streak:
                score -= 0.02
        score = 0.35 * score + 0.65 * _rollout_score(
            sim_canvas,
            lookahead_depth - 1,
            tool,
            last_tool == tool,
        )
        tool_scores.append(score)
        if score > best_score:
            best_score = score
            best_tool = tool

    # Stochastic policy: sample by score so runs vary, but still favor reference closeness.
    scores = np.array(tool_scores, dtype=np.float64)
    scores = scores - float(np.max(scores))
    probs = np.exp(scores / STOCHASTIC_TEMPERATURE)
    probs = probs / float(np.sum(probs))
    choice_idx = int(planner_rng.choice(len(TOOL_NAMES), p=probs))
    if decision_trace is not None:
        decision_trace["correction_signal"] = correction_signal
        decision_trace["preferred_tool"] = preferred_tool
        decision_trace["scores"] = {tool: float(score) for tool, score in zip(TOOL_NAMES, tool_scores)}
        decision_trace["probabilities"] = {tool: float(prob) for tool, prob in zip(TOOL_NAMES, probs)}
        decision_trace["best_tool"] = best_tool
        decision_trace["selected_tool"] = TOOL_NAMES[choice_idx]
        decision_trace["stochastic_temperature"] = STOCHASTIC_TEMPERATURE
    return TOOL_NAMES[choice_idx]


# =========================================================
# GRAPH NODES
# =========================================================

def node_select_tool(state: SketchAgentState) -> SketchAgentState:
    model = state["model"]
    tool = _plan_tool(model)
    return {"model": model, "selected_tool": tool}


def node_render(state: SketchAgentState) -> SketchAgentState:
    model = state["model"]
    tool = state["selected_tool"]

    actor = SketchActor()

    temp = model.model_copy(deep=True)
    temp.objective = f"{model.objective} tool={tool}"

    temp = actor.run(temp)

    if temp.candidates:
        model.candidates.append(temp.candidates[-1])

    if temp.memory.recent_prompts:
        model.memory.recent_prompts.append(temp.memory.recent_prompts[-1])

    return {"model": model, "selected_tool": tool}


# =========================================================
# GRAPH
# =========================================================

def _build_graph():
    g = StateGraph(SketchAgentState)

    g.add_node("select_tool", node_select_tool)
    g.add_node("render", node_render)

    g.add_edge(START, "select_tool")
    g.add_edge("select_tool", "render")
    g.add_edge("render", END)

    return g.compile()


_SKETCH_GRAPH = _build_graph()


# =========================================================
# ENTRY
# =========================================================

def run_sketch(state: GlobalState) -> GlobalState:
    result = _SKETCH_GRAPH.invoke({
        "model": state,
        "selected_tool": "dab",
    })
    return result["model"]

# =========================================================
# SKETCHBOOK EXPORT (10 STEPS)
# =========================================================

def export_sketchbook_agent(
    input_path: str = "input/Leban/dab.png",
    output_dir: str = "output/sketchbook_imitation_agent/dab/",
    count: int = 10,
    width: int = 768,
    height: int = 1024,
    start_tool: str = "dab",
    left_to_right: bool = False,
) -> list[str]:
    """
    Runs a 10-step sketchbook using this file's imitation planner.
    Start from empty canvas; use input image as reference target only.
    """
    target = np.array(
        Image.open(input_path).convert("L").resize((width, height), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )
    canvas = np.ones((height, width), dtype=np.uint8) * 255
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    tool_history: list[str] = []
    decisions: list[dict[str, Any]] = []
    master_rng = np.random.default_rng()
    if start_tool not in TOOL_NAMES:
        raise ValueError(
            f"Invalid start_tool='{start_tool}'. Choose one of: {', '.join(TOOL_NAMES)}"
        )

    for i in range(1, count + 1):
        seed = int(master_rng.integers(0, 2**32 - 1))
        rng = np.random.default_rng(seed)
        prev_canvas = canvas.copy()
        step_trace: dict[str, Any] = {
            "step": i,
            "seed": seed,
            "remaining_steps": count - i + 1,
            "history_before": list(tool_history),
        }
        tool = (
            start_tool
            if not tool_history
            else _plan_tool_from_arrays(
                canvas,
                target,
                tool_history,
                remaining_steps=count - i + 1,
                rng=master_rng,
                decision_trace=step_trace,
            )
        )
        if not tool_history:
            step_trace["correction_signal"] = "neutral"
            step_trace["preferred_tool"] = None
            step_trace["scores"] = {}
            step_trace["probabilities"] = {}
            step_trace["best_tool"] = start_tool
            step_trace["selected_tool"] = start_tool
            step_trace["stochastic_temperature"] = STOCHASTIC_TEMPERATURE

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

        if left_to_right:
            # Keep progressive reveal: only allow new marks up to current frontier.
            frontier = max(1, min(width, int(round(width * (i / count)))))
            canvas[:, frontier:] = prev_canvas[:, frontier:]
            step_trace["frontier_x"] = frontier

        out_path = out_dir / f"sketch_{i}.png"
        Image.fromarray(canvas, mode="L").save(out_path)
        saved.append(str(out_path))
        tool_history.append(tool)
        step_trace["output_path"] = str(out_path)
        decisions.append(step_trace)

    print(f"tool_sequence={' -> '.join(tool_history)}")
    trace_path = out_dir / "decision_trace.json"
    trace_payload = {
        "reference_image": input_path,
        "output_dir": str(out_dir),
        "start_tool": start_tool,
        "left_to_right": left_to_right,
        "tool_sequence": tool_history,
        "decisions": decisions,
    }
    trace_path.write_text(json.dumps(trace_payload, indent=2), encoding="utf-8")
    print(f"decision_trace={trace_path}")
    return saved