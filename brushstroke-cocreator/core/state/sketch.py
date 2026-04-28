from pydantic import BaseModel, Field


class SketchCandidate(BaseModel):
    candidate_id: str
    prompt: str
    strokes: list[dict] = Field(default_factory=list)
    score: float = 0.0
