from core.state.global_state import GlobalState
from graph.workflows.sketch_loop import build_sketch_loop


def test_sketch_loop_runs_rounds() -> None:
    app = build_sketch_loop()
    initial = GlobalState(max_rounds=2).model_dump()
    result = app.invoke(initial)
    final = GlobalState.model_validate(result)
    assert final.round_index == 2
    assert len(final.candidates) >= 1
