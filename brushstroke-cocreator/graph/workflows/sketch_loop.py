from langgraph.graph import END, START, StateGraph

from agents.critic.agent import run_critic
from agents.curator.agent import run_curator
from agents.perception.agent import run_perception
from agents.reflection.agent import run_reflection
from agents.sketch.agent import run_sketch
from core.state.global_state import GlobalState
from graph.state_adapter import from_graph_state, to_graph_state


def _as_model(state: dict) -> GlobalState:
    return from_graph_state(state)


def _as_dict(state: GlobalState) -> dict:
    return to_graph_state(state)


def node_perception(state: dict) -> dict:
    model = run_perception(_as_model(state))
    return _as_dict(model)


def node_sketch(state: dict) -> dict:
    model = _as_model(state)
    model = run_sketch(model)
    model.round_index += 1
    return _as_dict(model)


def node_critic(state: dict) -> dict:
    return _as_dict(run_critic(_as_model(state)))


def node_reflection(state: dict) -> dict:
    return _as_dict(run_reflection(_as_model(state)))


def node_curator(state: dict) -> dict:
    return _as_dict(run_curator(_as_model(state)))


def route_after_curator(state: dict) -> str:
    model = _as_model(state)
    return END if model.round_index >= model.max_rounds else "sketch"


def build_sketch_loop():
    graph = StateGraph(dict)
    graph.add_node("perception", node_perception)
    graph.add_node("sketch", node_sketch)
    graph.add_node("critic", node_critic)
    graph.add_node("reflection", node_reflection)
    graph.add_node("curator", node_curator)

    graph.add_edge(START, "perception")
    graph.add_edge("perception", "sketch")
    graph.add_edge("sketch", "critic")
    graph.add_edge("critic", "reflection")
    graph.add_edge("reflection", "curator")
    graph.add_conditional_edges("curator", route_after_curator)

    return graph.compile()
