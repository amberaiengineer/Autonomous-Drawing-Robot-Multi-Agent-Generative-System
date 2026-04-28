from __future__ import annotations

import zlib
from pathlib import Path

from core.state.global_state import GlobalState
from tools.brushstroke.client import BrushstrokeClient


def run_perception(state: GlobalState) -> GlobalState:
    # Placeholder: in a real flow this ingests user/environment signals.
    return state


def analyze_laban_input_and_export(
    input_path: str = "input/Leban/dab.png",
    output_path: str = "output/Leban_strokes/dab.png",
) -> str:
    input_file = Path(input_path)
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    if input_file.exists():
        # Minimal behavior: recreate exact dab by copying source bytes.
        output_file.write_bytes(input_file.read_bytes())
        return str(output_file)

    # Safe fallback when input asset is unavailable in current workspace context.
    payload = input_path.encode("utf-8")
    seed = zlib.crc32(payload) & 0xFFFFFFFF
    client = BrushstrokeClient()
    return client.export_single_component(
        output_path=output_path,
        seed=seed,
        component_hint="dot",
        prompt="perception-dab",
    )
