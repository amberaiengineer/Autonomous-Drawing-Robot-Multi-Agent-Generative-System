# brushstroke-cocreator

Minimal LangGraph + Ray scaffold for a brushstroke co-creation loop.

If your shell is in the parent folder (`brushstroke_actor/`), either `cd brushstroke-cocreator` before running commands below, or stay at the repo root and use:

`uv run --project brushstroke-cocreator python apps/cli.py …`

(A thin `apps/cli.py` at the repo root forwards into this package.)

## What is included
- LangGraph workflow skeleton in `graph/workflows/sketch_loop.py`
- Single primary actor (`SketchActor`) wired to a tool client
- Pydantic state models under `core/state`
- Reflection and evaluation placeholders
- Single app entrypoint in `apps/cli.py`

## Quick start
1. Install `uv` (if not already installed).
2. Sync dependencies:

```bash
uv sync
```

3. Run:

```bash
uv run python apps/cli.py run
```

4. Verify agent-tool connection:

```bash
uv run python apps/cli.py check-tools
```

## Notes
- Ray is initialized in local mode for development.
- Tool client auto-detects `brushstroke_engine` module and falls back to mock mode.

## create a small demo
output a sketch under output/sketch_1.png

access to all tools and create a sketch
```bash
uv run python apps/cli.py check-tools
```
create a series of sketches based on previous one 
sketch 1 fed to sketch 2, sketch2 fed 2 sketch 3
create 10 sketches, each step adds new marks instead of rearranging prior marks
output under output/sketchbook/sketch_1.png,..., sketch_10.png

```bash
uv run python apps/cli.py sketchbook --count 10 --output-dir output/sketchbook
```

one sketchbook contains 4 types of stroke (dab + float + press + wring):
```bash
uv run python apps/cli.py sketchbook-leban --count 10 --output-dir output/sketchbook_Leban-mix
```

semantic tool selection (one tool per step, based on previous sketch):
```bash
uv run python apps/cli.py sketchbook-semantic --count 10 --output-dir output/sketchbook_semantic
```


## Brushmark definition (press)

The reference script `tools/brushstroke/press.py` uses OpenCV (ellipse stamps, tail, blur, paste). The additive sketchbook uses the same visual intent in **`tools/brushstroke/press_workflow.py`** (NumPy + Pillow only). Canvas defaults to **768×1024**. Each step draws a Poisson number of new stamps (Gamma rate), composites them with prior stamps, then saves `sketch_{i}.png`.

**Leban language sketchbooks:** pick the CLI subcommand and point `--output-dir` at a folder named for that stroke (example: `press`).

```bash
uv run python apps/cli.py sketchbook-press --count 10 --output-dir output/Leban/press
```

Optional: `--width` and `--height` override canvas size.

Related sketchbook commands:


The brushstroke tool client resolves the engine repo from `BRUSHSTROKE_ENGINE_REPO`, defaulting to `DEFAULT_ENGINE_REPO` in `tools/brushstroke/client.py` (`https://github.com/nv-tlabs/brushstroke_engine.git`).



## How the sketch agent connects to tools and chooses actions

- **Tool registry**: expose `dab`, `float`, `press`, `wring` with parameter schema and safety constraints.
- **Policy layer**: extract features from the previous canvas, score tools, and choose one tool per timestep using transition priors.
- **Execution layer**: run the selected tool, draw additively, save frame output, and log decision metadata for replay/debugging.

- **Adaptive Layer**:
P(next_tool | current_tool)
Static system → adaptive system
Hand-tuned graph → data-shaped graph
One-step agent → learning policy
