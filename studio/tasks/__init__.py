"""The kinds of job Studio runs (one Task class each) and the registry the API looks them up in."""
from .audio import SfxTask, VoiceTask
from .base import InvalidRequest, Task, TaskInput
from .image import ImageTask
from .mesh import MeshTask

ALL_TASKS = (ImageTask, MeshTask, VoiceTask, SfxTask)


class TaskRegistry:
    """task= value -> Task. Only tasks whose backends are all configured are offered."""

    def __init__(self, tasks, available_backends):
        self._by_name: dict[str, Task] = {}
        self.unavailable: dict[str, list] = {}
        for task in tasks:
            missing = [b for b in task.backends if b not in available_backends]
            for name in task.names:
                if missing:
                    self.unavailable[name] = missing
                else:
                    self._by_name[name] = task

    def get(self, name: str) -> Task:
        task = self._by_name.get(name)
        if task is None:
            why = (f"needs backend(s) {self.unavailable[name]} (not in studio.toml)" if name in self.unavailable
                   else "unknown")
            raise InvalidRequest(f"task {name!r} {why}; available: {self.names}")
        return task

    @property
    def names(self) -> list[str]:
        return list(self._by_name)

    def describe(self) -> list[dict]:
        seen, out = set(), []
        for task in self._by_name.values():
            if id(task) not in seen:
                seen.add(id(task))
                out.append(task.describe())
        return out


__all__ = ["ALL_TASKS", "InvalidRequest", "Task", "TaskInput", "TaskRegistry", "ImageTask", "MeshTask",
           "VoiceTask", "SfxTask"]
