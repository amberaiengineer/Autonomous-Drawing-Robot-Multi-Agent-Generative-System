import uuid

import ray

from actors.base import BaseActor
from core.evaluation.metrics import score_candidate
from core.state.global_state import GlobalState
from core.state.sketch import SketchCandidate
from tools.brushstroke.client import BrushstrokeClient


@ray.remote
def evaluate_remote(candidate: SketchCandidate) -> float:
    return score_candidate(candidate)


class SketchActor(BaseActor):
    def __init__(self, client: BrushstrokeClient | None = None) -> None:
        self.client = client or BrushstrokeClient()

    def run(self, state: GlobalState) -> GlobalState:
        prompt = f"{state.objective} round={state.round_index}"
        strokes = self.client.render_strokes(prompt=prompt)
        candidate = SketchCandidate(
            candidate_id=str(uuid.uuid4()),
            prompt=prompt,
            strokes=strokes,
        )
        candidate.score = ray.get(evaluate_remote.remote(candidate))
        state.candidates.append(candidate)
        state.memory.recent_prompts.append(prompt)
        return state
