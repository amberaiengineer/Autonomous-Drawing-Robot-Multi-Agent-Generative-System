from core.state.sketch import SketchCandidate


def score_candidate(candidate: SketchCandidate) -> float:
    complexity = len(candidate.strokes)
    prompt_bonus = min(len(candidate.prompt) / 100.0, 1.0)
    return complexity * 0.1 + prompt_bonus
