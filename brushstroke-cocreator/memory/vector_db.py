class VectorDB:
    def upsert(self, key: str, vector: list[float]) -> None:
        _ = (key, vector)

    def query(self, vector: list[float], top_k: int = 3) -> list[str]:
        _ = (vector, top_k)
        return []
