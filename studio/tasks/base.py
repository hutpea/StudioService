"""Task: what one kind of job asks for and how it is made.

A task reads its own fields from the request (parse, called when the job is submitted, so a bad call fails at once
with 400) and later runs on the job queue (run), asking the GpuArbiter for the backends it needs. The API and the
queue know only this interface: a new kind of job is a new Task class registered in server.py."""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

from PIL import Image

from ..gpu import GpuArbiter
from ..jobs import Job


class InvalidRequest(ValueError):
    """A request the task cannot run (answered with HTTP 400)."""


@dataclass
class TaskInput:
    """The fields of a multipart call and the paths of its uploaded files (saved in the job's folder), by field."""
    task: str
    fields: dict
    files: dict = field(default_factory=dict)     # field name -> list of saved paths

    def text(self, name: str, default: Optional[str] = None, *aliases: str) -> Optional[str]:
        for key in (name, *aliases):
            value = self.fields.get(key)
            if value is not None and str(value).strip():
                return str(value).strip()
        return default

    def required_text(self, name: str, *aliases: str) -> str:
        value = self.text(name, None, *aliases)
        if value is None:
            raise InvalidRequest(f"{name} is required")
        return value

    def number(self, name: str, default, low, high, cast=float):
        raw = self.fields.get(name)
        try:
            value = cast(default if raw is None or str(raw).strip() == "" else raw)
        except (TypeError, ValueError):
            raise InvalidRequest(f"{name} must be a number")
        if not low <= value <= high:
            raise InvalidRequest(f"{name} must be between {low} and {high}")
        return value

    def choice(self, name: str, default: str, options) -> str:
        value = (self.text(name) or default).lower()
        if value not in options:
            raise InvalidRequest(f"{name} must be one of {list(options)}")
        return value

    def flag(self, name: str, default: bool = False) -> bool:
        value = self.text(name)
        return default if value is None else value.lower() in ("1", "true", "yes", "on")

    def pictures(self, name: str = "images") -> list[str]:
        paths = self.files.get(name, [])
        for i, path in enumerate(paths):
            try:
                with Image.open(path) as im:
                    im.verify()
            except Exception:
                raise InvalidRequest(f"{name}[{i}] is not a picture")
        return paths


class Task(ABC):
    names: tuple = ()          # the task= values this class serves
    backends: tuple = ()       # the backends it needs (it is offered only when all are configured)
    output: str = "image"      # the job output POST /api/run answers with (a kind of jobs.OUTPUTS)
    summary: str = ""

    @abstractmethod
    def parse(self, inp: TaskInput) -> Any:
        """Validate the call; return the request run() will get as job.request. Raise InvalidRequest."""

    @abstractmethod
    def run(self, job: Job, gpu: GpuArbiter) -> dict:
        """Make the job's outputs (job.path(kind)) and return its result."""

    def describe(self) -> dict:
        return {"tasks": list(self.names), "backends": list(self.backends), "output": self.output,
                "summary": self.summary}
