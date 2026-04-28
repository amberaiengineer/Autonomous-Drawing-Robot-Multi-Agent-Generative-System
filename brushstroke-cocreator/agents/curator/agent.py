from core.state.global_state import GlobalState


def run_curator(state: GlobalState) -> GlobalState:
    state.candidates = sorted(
        state.candidates,
        key=lambda candidate: candidate.score,
        reverse=True,
    )
    return state
