from abc import ABC, abstractmethod

from core.state.global_state import GlobalState


class BaseActor(ABC):
    @abstractmethod
    def run(self, state: GlobalState) -> GlobalState:
        raise NotImplementedError
