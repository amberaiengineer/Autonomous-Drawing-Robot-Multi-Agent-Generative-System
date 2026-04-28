from pydantic import BaseModel, Field


class MemoryState(BaseModel):
    recent_prompts: list[str] = Field(default_factory=list)
    reflection_notes: list[str] = Field(default_factory=list)
