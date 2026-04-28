from core.reflection.reflection_engine import reflect_on_candidate
from core.state.global_state import GlobalState


def run_critic(state: GlobalState) -> GlobalState:
    if not state.candidates:
        return state
    top = max(state.candidates, key=lambda c: c.score)
    feedback = f"Candidate {top.candidate_id} needs smoother transitions."
    notes = reflect_on_candidate(feedback)["issues"]
    state.memory.reflection_notes.extend(notes)
    return state
