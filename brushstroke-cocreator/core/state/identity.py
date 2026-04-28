import numpy as np
from pydantic import BaseModel, Field


class IdentityState(BaseModel):
    artist_id: str = "default-artist"
    style_tags: list[str] = Field(default_factory=list)
    preferences: dict[str, float] = Field(default_factory=dict)
    visual_embedding_centroid: list[float] = Field(
        default_factory=lambda: [0.0, 0.0, 0.0]
    )
    style_signature: list[float] = Field(default_factory=list)

    def update(self, new_embedding: list[float], alpha: float = 0.2) -> None:
        old = np.array(self.visual_embedding_centroid)
        new = np.array(new_embedding)
        updated = (1 - alpha) * old + alpha * new
        self.visual_embedding_centroid = updated.tolist()