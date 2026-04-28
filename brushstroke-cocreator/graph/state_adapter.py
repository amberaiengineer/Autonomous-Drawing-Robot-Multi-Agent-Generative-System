from core.state.global_state import GlobalState


def to_graph_state(model: GlobalState) -> dict:
    return model.model_dump()


def from_graph_state(payload: dict) -> GlobalState:
    return GlobalState.model_validate(payload)
