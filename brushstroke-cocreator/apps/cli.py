import argparse
import sys
from pathlib import Path

import ray

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.state.global_state import GlobalState
from graph.workflows.sketch_loop import build_sketch_loop
from agents.curator.curator import sketchbook_to_mp4
from agents.perception.agent import analyze_laban_input_and_export
from agents.sketch.agent import export_sketchbook_agent
from tools.brushstroke.client import BrushstrokeClient
from tools.brushstroke.dab import export_dab_pattern
from tools.brushstroke.float import export_sketchbook_float
from tools.brushstroke.leban_mix import export_sketchbook_leban_mix
from tools.brushstroke.press import export_sketchbook_press
from tools.brushstroke.semantic import export_sketchbook_semantic
from tools.brushstroke.wring import export_sketchbook_wring


def run_once(max_rounds: int) -> None:
    ray.init(ignore_reinit_error=True)
    app = build_sketch_loop()
    initial = GlobalState(max_rounds=max_rounds).model_dump()
    result = app.invoke(initial)
    final = GlobalState.model_validate(result)
    print(f"rounds={final.round_index} candidates={len(final.candidates)}")
    ray.shutdown()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="brushstroke cocreator CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run", help="run sketch loop")
    run_parser.add_argument("--max-rounds", type=int, default=3)

    demo_parser = sub.add_parser("demo", help="run demo loop")
    demo_parser.add_argument("--max-rounds", type=int, default=3)
    demo_export = sub.add_parser("demo-export", help="export demo sketch png")
    demo_export.add_argument("--output", type=str, default="output/sketch_1.png")
    sketchbook = sub.add_parser("sketchbook", help="export chained sketch series")
    sketchbook.add_argument("--count", type=int, default=10)
    sketchbook.add_argument("--output-dir", type=str, default="output/sketchbook")
    sketchbook_dab = sub.add_parser(
        "sketchbook-dab",
        help="sketchbook with probabilistic dots, lines, and dabs",
    )
    sketchbook_dab.add_argument("--count", type=int, default=10)
    sketchbook_dab.add_argument(
        "--output-dir",
        type=str,
        default="output/sketchbook/dab",
    )
    sketchbook_float = sub.add_parser(
        "sketchbook-float",
        help="float-style flowing curves (variable thickness, dry brush), additive sketchbook",
    )
    sketchbook_float.add_argument("--count", type=int, default=10)
    sketchbook_float.add_argument(
        "--output-dir",
        type=str,
        default="output/sketchbook/float",
    )
    sketchbook_float.add_argument("--width", type=int, default=768)
    sketchbook_float.add_argument("--height", type=int, default=1024)
    sketchbook_press = sub.add_parser(
        "sketchbook-press",
        help="press-style ellipse stamps with tails (rotation, scale), additive sketchbook",
    )
    sketchbook_press.add_argument("--count", type=int, default=10)
    sketchbook_press.add_argument(
        "--output-dir",
        type=str,
        default="output/sketchbook/press",
    )
    sketchbook_press.add_argument("--width", type=int, default=768)
    sketchbook_press.add_argument("--height", type=int, default=1024)
    sketchbook_wring = sub.add_parser(
        "sketchbook-wring",
        help="wring-style ribbon curves (variable thickness, ink texture), additive sketchbook",
    )
    sketchbook_wring.add_argument("--count", type=int, default=10)
    sketchbook_wring.add_argument(
        "--output-dir",
        type=str,
        default="output/sketchbook/wring",
    )
    sketchbook_wring.add_argument("--width", type=int, default=768)
    sketchbook_wring.add_argument("--height", type=int, default=1024)
    sketchbook_leban = sub.add_parser(
        "sketchbook-leban",
        help="single sketchbook combining dab, float, press, and wring strokes",
    )
    sketchbook_leban.add_argument("--count", type=int, default=10)
    sketchbook_leban.add_argument(
        "--output-dir",
        type=str,
        default="output/sketchbook_Leban",
    )
    sketchbook_leban.add_argument("--width", type=int, default=768)
    sketchbook_leban.add_argument("--height", type=int, default=1024)
    sketchbook_semantic = sub.add_parser(
        "sketchbook-semantic",
        help="10-step semantic tool selection (dab/float/press/wring), one tool per step",
    )
    sketchbook_semantic.add_argument("--count", type=int, default=10)
    sketchbook_semantic.add_argument(
        "--output-dir",
        type=str,
        default="output/sketchbook_semantic",
    )
    sketchbook_semantic.add_argument("--width", type=int, default=768)
    sketchbook_semantic.add_argument("--height", type=int, default=1024)
    sketchbook_agent = sub.add_parser(
        "sketchbook-agent",
        help="export 10-step sketchbook via agents/sketch/agent.py",
    )
    sketchbook_agent.add_argument("--input", type=str, default="input/Leban/dab.png")
    sketchbook_agent.add_argument("--count", type=int, default=10)
    sketchbook_agent.add_argument(
        "--output-dir",
        type=str,
        default="output/sketchbook_agent",
    )
    sketchbook_agent.add_argument("--width", type=int, default=768)
    sketchbook_agent.add_argument("--height", type=int, default=1024)
    sketchbook_agent.add_argument(
        "--left-to-right",
        action="store_true",
        help="draw progressively from left to right",
    )
    sketchbook_agent.add_argument(
        "--start",
        type=str,
        default="dab",
        choices=["dab", "float", "press", "wring"],
        help="start tool for the first sketchbook step",
    )
    curate_sketchbook = sub.add_parser(
        "curate-sketchbook",
        help="turn a sketchbook folder into MP4 video",
    )
    curate_sketchbook.add_argument(
        "--input-dir",
        type=str,
        default="output/meta_sketchbook",
    )
    curate_sketchbook.add_argument(
        "--output",
        type=str,
        default="output/meta_sketchbook/sketchbook.mp4",
    )
    curate_sketchbook.add_argument("--fps", type=int, default=12)
    laban = sub.add_parser("laban-strokes", help="export one image per Laban stroke")
    laban.add_argument("--output-dir", type=str, default="output/Leban_strokes")
    perception = sub.add_parser(
        "perception-dab",
        help="perception agent analyzes input/Leban/dab.png and exports dab stroke",
    )
    perception.add_argument("--input", type=str, default="input/Leban/dab.png")
    perception.add_argument("--output", type=str, default="output/Leban_strokes/dab.png")
    primitive = sub.add_parser(
        "primitive-dab",
        help="use existing line/dot primitives to draw dab output",
    )
    primitive.add_argument("--input", type=str, default="input/Leban/dab.png")
    primitive.add_argument("--output", type=str, default="output/Leban/dab.png")
    primitive.add_argument("--trials", type=int, default=10)
    primitive.add_argument("--metric", type=str, default="mse")
    primitive.add_argument("--min-thickness", type=int, default=1)
    primitive.add_argument("--max-thickness", type=int, default=4)
    primitive.add_argument("--curve-prob", type=float, default=0.35)
    pattern = sub.add_parser(
        "dab-pattern",
        help="generate procedural dab pattern from dots/lines style",
    )
    pattern.add_argument("--output", type=str, default="output/Leban/pattern.png")
    pattern.add_argument("--width", type=int, default=512)
    pattern.add_argument("--height", type=int, default=512)
    pattern.add_argument("--num-dabs", type=int, default=40)
    pattern.add_argument("--seed", type=int, default=42)
    sub.add_parser("check-tools", help="verify agent-tool connection")
    return parser


def check_tools() -> int:
    client = BrushstrokeClient()
    status = client.health_check()
    print(f"tool_connection_ok={status.ok} mode={status.mode}")
    print(status.details)
    return 0 if status.ok else 1


def export_demo(output_path: str) -> int:
    client = BrushstrokeClient()
    saved = client.export_demo_sketch(output_path=output_path)
    print(f"saved_demo_sketch={saved}")
    return 0


def export_sketchbook(output_dir: str, count: int) -> int:
    client = BrushstrokeClient()
    saved_files = client.export_sketchbook(output_dir=output_dir, count=count)
    if saved_files:
        print(f"saved_sketchbook_count={len(saved_files)}")
        print(f"saved_sketchbook_first={saved_files[0]}")
        print(f"saved_sketchbook_last={saved_files[-1]}")
    return 0


def export_sketchbook_dab(output_dir: str, count: int) -> int:
    client = BrushstrokeClient()
    saved_files = client.export_sketchbook_dab(output_dir=output_dir, count=count)
    if saved_files:
        print(f"saved_sketchbook_dab_count={len(saved_files)}")
        print(f"saved_sketchbook_dab_first={saved_files[0]}")
        print(f"saved_sketchbook_dab_last={saved_files[-1]}")
    return 0


def run_sketchbook_float(output_dir: str, count: int, width: int, height: int) -> int:
    saved_files = export_sketchbook_float(
        output_dir=output_dir,
        count=count,
        width=width,
        height=height,
    )
    if saved_files:
        print(f"saved_sketchbook_float_count={len(saved_files)}")
        print(f"saved_sketchbook_float_first={saved_files[0]}")
        print(f"saved_sketchbook_float_last={saved_files[-1]}")
    return 0


def run_sketchbook_press(output_dir: str, count: int, width: int, height: int) -> int:
    saved_files = export_sketchbook_press(
        output_dir=output_dir,
        count=count,
        width=width,
        height=height,
    )
    if saved_files:
        print(f"saved_sketchbook_press_count={len(saved_files)}")
        print(f"saved_sketchbook_press_first={saved_files[0]}")
        print(f"saved_sketchbook_press_last={saved_files[-1]}")
    return 0


def run_sketchbook_wring(output_dir: str, count: int, width: int, height: int) -> int:
    saved_files = export_sketchbook_wring(
        output_dir=output_dir,
        count=count,
        width=width,
        height=height,
    )
    if saved_files:
        print(f"saved_sketchbook_wring_count={len(saved_files)}")
        print(f"saved_sketchbook_wring_first={saved_files[0]}")
        print(f"saved_sketchbook_wring_last={saved_files[-1]}")
    return 0


def run_sketchbook_leban(output_dir: str, count: int, width: int, height: int) -> int:
    saved_files = export_sketchbook_leban_mix(
        output_dir=output_dir,
        count=count,
        width=width,
        height=height,
    )
    if saved_files:
        print(f"saved_sketchbook_leban_count={len(saved_files)}")
        print(f"saved_sketchbook_leban_first={saved_files[0]}")
        print(f"saved_sketchbook_leban_last={saved_files[-1]}")
    return 0


def run_sketchbook_semantic(output_dir: str, count: int, width: int, height: int) -> int:
    saved_files = export_sketchbook_semantic(
        output_dir=output_dir,
        count=count,
        width=width,
        height=height,
    )
    if saved_files:
        print(f"saved_sketchbook_semantic_count={len(saved_files)}")
        print(f"saved_sketchbook_semantic_first={saved_files[0]}")
        print(f"saved_sketchbook_semantic_last={saved_files[-1]}")
    return 0


def run_sketchbook_agent(
    input_path: str,
    output_dir: str,
    count: int,
    width: int,
    height: int,
    start_tool: str,
    left_to_right: bool,
) -> int:
    saved_files = export_sketchbook_agent(
        input_path=input_path,
        output_dir=output_dir,
        count=count,
        width=width,
        height=height,
        start_tool=start_tool,
        left_to_right=left_to_right,
    )
    if saved_files:
        print(f"saved_sketchbook_agent_count={len(saved_files)}")
        print(f"saved_sketchbook_agent_first={saved_files[0]}")
        print(f"saved_sketchbook_agent_last={saved_files[-1]}")
    return 0


def run_curate_sketchbook(input_dir: str, output_path: str, fps: int) -> int:
    saved = sketchbook_to_mp4(sketchbook_dir=input_dir, output_path=output_path, fps=fps)
    print(f"saved_sketchbook_video={saved}")
    return 0


def export_laban_strokes(output_dir: str) -> int:
    client = BrushstrokeClient()
    saved_files = client.export_laban_strokes(output_dir=output_dir)
    print(f"saved_laban_count={len(saved_files)}")
    if saved_files:
        print(f"saved_laban_first={saved_files[0]}")
        print(f"saved_laban_last={saved_files[-1]}")
    return 0


def run_perception_dab(input_path: str, output_path: str) -> int:
    saved = analyze_laban_input_and_export(input_path=input_path, output_path=output_path)
    print(f"saved_perception_dab={saved}")
    return 0


def run_primitive_dab(
    input_path: str,
    output_path: str,
    trials: int,
    metric: str,
    min_thickness: int,
    max_thickness: int,
    curve_prob: float,
) -> int:
    client = BrushstrokeClient()
    saved, score = client.optimize_dab_with_existing_primitives(
        input_path=input_path,
        output_path=output_path,
        trials=trials,
        metric=metric,
        min_thickness=min_thickness,
        max_thickness=max_thickness,
        curve_prob=curve_prob,
    )
    print(f"saved_primitive_dab={saved}")
    print(
        f"primitive_dab_metric={metric} score={score:.6f} trials={trials} "
        f"thickness={min_thickness}-{max_thickness} curve_prob={curve_prob}"
    )
    return 0


def run_dab_pattern(
    output_path: str,
    width: int,
    height: int,
    num_dabs: int,
    seed: int,
) -> int:
    saved = export_dab_pattern(
        output_path=output_path,
        width=width,
        height=height,
        num_dabs=num_dabs,
        seed=seed,
    )
    print(f"saved_dab_pattern={saved}")
    return 0


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "run":
        run_once(max_rounds=args.max_rounds)
    elif args.command == "demo":
        run_once(max_rounds=args.max_rounds)
    elif args.command == "demo-export":
        raise SystemExit(export_demo(output_path=args.output))
    elif args.command == "sketchbook":
        raise SystemExit(export_sketchbook(output_dir=args.output_dir, count=args.count))
    elif args.command == "sketchbook-dab":
        raise SystemExit(export_sketchbook_dab(output_dir=args.output_dir, count=args.count))
    elif args.command == "sketchbook-float":
        raise SystemExit(
            run_sketchbook_float(
                output_dir=args.output_dir,
                count=args.count,
                width=args.width,
                height=args.height,
            )
        )
    elif args.command == "sketchbook-press":
        raise SystemExit(
            run_sketchbook_press(
                output_dir=args.output_dir,
                count=args.count,
                width=args.width,
                height=args.height,
            )
        )
    elif args.command == "sketchbook-wring":
        raise SystemExit(
            run_sketchbook_wring(
                output_dir=args.output_dir,
                count=args.count,
                width=args.width,
                height=args.height,
            )
        )
    elif args.command == "sketchbook-leban":
        raise SystemExit(
            run_sketchbook_leban(
                output_dir=args.output_dir,
                count=args.count,
                width=args.width,
                height=args.height,
            )
        )
    elif args.command == "sketchbook-semantic":
        raise SystemExit(
            run_sketchbook_semantic(
                output_dir=args.output_dir,
                count=args.count,
                width=args.width,
                height=args.height,
            )
        )
    elif args.command == "sketchbook-agent":
        raise SystemExit(
            run_sketchbook_agent(
                input_path=args.input,
                output_dir=args.output_dir,
                count=args.count,
                width=args.width,
                height=args.height,
                start_tool=args.start,
                left_to_right=args.left_to_right,
            )
        )
    elif args.command == "laban-strokes":
        raise SystemExit(export_laban_strokes(output_dir=args.output_dir))
    elif args.command == "perception-dab":
        raise SystemExit(run_perception_dab(input_path=args.input, output_path=args.output))
    elif args.command == "primitive-dab":
        raise SystemExit(
            run_primitive_dab(
                input_path=args.input,
                output_path=args.output,
                trials=args.trials,
                metric=args.metric,
                min_thickness=args.min_thickness,
                max_thickness=args.max_thickness,
                curve_prob=args.curve_prob,
            )
        )
    elif args.command == "dab-pattern":
        raise SystemExit(
            run_dab_pattern(
                output_path=args.output,
                width=args.width,
                height=args.height,
                num_dabs=args.num_dabs,
                seed=args.seed,
            )
        )
    elif args.command == "check-tools":
        raise SystemExit(check_tools())
    elif args.command == "curate-sketchbook":
        raise SystemExit(
            run_curate_sketchbook(
                input_dir=args.input_dir,
                output_path=args.output,
                fps=args.fps,
            )
        )


if __name__ == "__main__":
    main()
