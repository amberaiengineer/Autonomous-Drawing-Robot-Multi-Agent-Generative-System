class PhotoAlbum:
    def __init__(self) -> None:
        self._photos: list[str] = []

    def add(self, image_path: str) -> None:
        self._photos.append(image_path)

    def list_all(self) -> list[str]:
        return list(self._photos)
