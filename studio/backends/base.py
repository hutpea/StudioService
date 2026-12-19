"""Backend: one model family the gateway can load, call and unload (image, mesh, voice, sfx, ...).

The gateway only talks to this interface; how a backend runs its model (a child process in its own Python
environment, see process.py, or anything else) is its own business."""
from abc import ABC, abstractmethod


class BackendError(RuntimeError):
    pass


class Backend(ABC):
    def __init__(self, name: str, exclusive: bool, idle_unload_seconds: float):
        self.name = name
        self.exclusive = exclusive                    # shares the GPU: unloaded before another exclusive one loads
        self.idle_unload_seconds = idle_unload_seconds
        self.last_used = 0.0

    @property
    @abstractmethod
    def loaded(self) -> bool:
        ...

    @abstractmethod
    def load(self) -> dict:
        """Make the backend ready for calls (no-op when it already is). Returns what it loaded."""

    @abstractmethod
    def unload(self) -> bool:
        """Give back all the memory it holds. Returns False when nothing was loaded."""

    @abstractmethod
    def call(self, op: str, **args) -> dict:
        """Run one operation of the backend's engine (e.g. generate) and return its result."""

    def describe(self) -> dict:
        return {"name": self.name, "loaded": self.loaded, "exclusive": self.exclusive,
                "idle_unload_seconds": self.idle_unload_seconds}
