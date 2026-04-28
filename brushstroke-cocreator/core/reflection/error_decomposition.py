def decompose_error(note: str) -> list[str]:
    if not note:
        return []
    return [chunk.strip() for chunk in note.split(".") if chunk.strip()]
