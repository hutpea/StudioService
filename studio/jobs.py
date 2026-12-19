"""Jobs: their record (Job) and the thread-safe store that owns them and their files (JobStore)."""
import os
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

# what a job can leave behind, and the file and media type each is served as (GET /api/jobs/{id}/{kind})
OUTPUTS = {
    "image": ("image.png", "image/png"),
    "model": ("model.glb", "model/gltf-binary"),
    "audio": ("audio.wav", "audio/wav"),
}


@dataclass
class Job:
    id: str
    task: str                       # image | edit | 3d | tts | sfx
    request: Any                    # the task's validated request (see studio/tasks)
    folder: str
    status: str = "queued"          # queued | running | done | error
    error: Optional[str] = None
    created: float = field(default_factory=time.time)
    started: Optional[float] = None
    finished: Optional[float] = None
    result: Optional[dict] = None
    finished_event: threading.Event = field(default_factory=threading.Event, repr=False)

    def finish(self) -> None:
        self.finished = time.time()
        self.finished_event.set()

    def wait(self, timeout: float) -> bool:
        """Block until the job is done or failed; False on timeout."""
        return self.finished_event.wait(timeout)

    def path(self, kind: str) -> str:
        """Where this job writes its output of that kind (see OUTPUTS)."""
        return os.path.join(self.folder, OUTPUTS[kind][0])

    def url(self, kind: str) -> str:
        return f"/api/jobs/{self.id}/{kind}"

    def to_json(self) -> dict:
        return {"id": self.id, "task": self.task, "status": self.status, "error": self.error,
                "created": self.created, "started": self.started, "finished": self.finished,
                "result": self.result}


class JobStore:
    def __init__(self, root: str):
        self.root = root
        os.makedirs(root, exist_ok=True)
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def new_folder(self) -> tuple[str, str]:
        jid = uuid.uuid4().hex[:12]
        folder = os.path.join(self.root, jid)
        os.makedirs(folder)
        return jid, folder

    def add(self, job: Job) -> None:
        with self._lock:
            self._jobs[job.id] = job

    def get(self, jid: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(jid)

    def pending_count(self) -> int:
        with self._lock:
            return sum(1 for j in self._jobs.values() if j.status in ("queued", "running"))

    def delete(self, jid: str) -> bool:
        with self._lock:
            job = self._jobs.get(jid)
            if job is None or job.status == "running":
                return False
            del self._jobs[jid]
        shutil.rmtree(job.folder, ignore_errors=True)
        return True

    def purge_older_than(self, seconds: float) -> None:
        cutoff = time.time() - seconds
        with self._lock:
            old = [j.id for j in self._jobs.values() if j.finished and j.finished < cutoff]
        for jid in old:
            self.delete(jid)
