from pydantic import BaseModel, Field

from core.state.identity import IdentityState
from core.state.memory import MemoryState
from core.state.sketch import SketchCandidate


class GlobalState(BaseModel):
    run_id: str = "demo-run"
    objective: str = "Generate expressive brushstroke sketch."
    round_index: int = 0
    max_rounds: int = 3
    identity: IdentityState = Field(default_factory=IdentityState)
    memory: MemoryState = Field(default_factory=MemoryState)
    candidates: list[SketchCandidate] = Field(default_factory=list)
