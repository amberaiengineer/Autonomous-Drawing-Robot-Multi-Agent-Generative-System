from __future__ import annotations

from typing import TypedDict, List, Optional
import numpy as np
from PIL import Image
from langgraph.graph import StateGraph, START, END

try:
    from langchain_openai import ChatOpenAI
    from langchain_core.messages import HumanMessage
except Exception:
    ChatOpenAI = None
    HumanMessage = None


# =========================================================
# MODEL
# =========================================================

llm = ChatOpenAI(model="gpt-4o") if ChatOpenAI is not None else None


# =========================================================
# STATE
# =========================================================

class SketchReflectionState(TypedDict):
    canvas: np.ndarray
    target: np.ndarray
    tool_history: List[str]
    reflection: str
    correction_signal: str


# =========================================================
# VISUAL COMPARISON
# =========================================================

def _load_image(img: np.ndarray) -> np.ndarray:
    return img.astype(np.float32) / 255.0


def _visual_diff(a: np.ndarray, b: np.ndarray) -> dict:
    """
    Lightweight structural error signals (not semantic).
    """
    if a.shape != b.shape:
        b = np.array(Image.fromarray((b * 255).astype(np.uint8)).resize(a.shape[::-1]))
        b = b.astype(np.float32) / 255.0

    diff = a - b

    return {
        "mse": float(np.mean(diff ** 2)),
        "density_error": float(abs(np.mean(a > 0.5) - np.mean(b > 0.5))),
        "edge_mismatch": float(np.std(diff)),
    }


# =========================================================
# REFLECTION (VISUAL THINKING)
# =========================================================

def reflect_sketch(state: SketchReflectionState):
    canvas = _load_image(state["canvas"])
    target = _load_image(state["target"])

    metrics = _visual_diff(canvas, target)

    tool_trace = " -> ".join(state.get("tool_history", []))

    prompt = f"""
You are the internal reflection system of a sketching agent.

Your job is NOT to describe images, but to diagnose drawing failure.

Tool history:
{tool_trace}

Visual error signals:
- MSE: {metrics['mse']:.4f}
- Density mismatch: {metrics['density_error']:.4f}
- Edge mismatch: {metrics['edge_mismatch']:.4f}

Task:
- Identify what structural aspect of the drawing is wrong
- Decide what KIND of correction is needed
  (examples: "increase flow", "add structure", "reduce density", "increase edges")

Output format:

Reflection:
- ...

Correction:
- one short actionable drawing intention for next step
"""

    if llm is not None and HumanMessage is not None:
        response = llm.invoke([HumanMessage(content=prompt)])
        return {"reflection": response.content}

    # Fallback when LLM dependencies are unavailable.
    dominant_metric = max(metrics, key=metrics.get)
    correction_hint = {
        "mse": "add structure",
        "density_error": "reduce density",
        "edge_mismatch": "increase edges",
    }.get(dominant_metric, "increase flow")
    return {
        "reflection": (
            "Reflection:\n"
            f"- dominant_error={dominant_metric}\n\n"
            "Correction:\n"
            f"- {correction_hint}"
        )
    }


# =========================================================
# CORRECTION TRANSLATION (TO TOOL BIAS SIGNAL)
# =========================================================

def extract_correction_signal(text: str) -> str:
    """
    Converts reflection into a compact control signal.
    """
    text = text.lower()

    if "flow" in text:
        return "float_bias"
    if "structure" in text:
        return "press_bias"
    if "density" in text:
        return "dab_bias"
    if "edge" in text:
        return "wring_bias"

    return "neutral"


def generate_control_signal(state: SketchReflectionState):
    signal = extract_correction_signal(state.get("reflection", ""))

    return {
        "correction_signal": signal
    }


# =========================================================
# GRAPH
# =========================================================

builder = StateGraph(SketchReflectionState)

builder.add_node("reflect", reflect_sketch)
builder.add_node("signal", generate_control_signal)

builder.add_edge(START, "reflect")
builder.add_edge("reflect", "signal")
builder.add_edge("signal", END)

graph = builder.compile()


# =========================================================
# USAGE (INNER LOOP FOR SKETCH AGENT)
# =========================================================

def run_sketch_reflection(canvas, target, tool_history):
    return graph.invoke({
        "canvas": canvas,
        "target": target,
        "tool_history": tool_history,
        "reflection": "",
        "correction_signal": "",
    })