"""JobQueue: runs submitted jobs one at a time in a background thread (the GPU does one thing at a time), each by its
Task, and drops finished jobs after their time to live."""
import queue
import threading
import time
import traceback

from .gpu import GpuArbiter
from .jobs import Job, JobStore
from .tasks import TaskRegistry


class JobQueue:
    def __init__(self, store: JobStore, tasks: TaskRegistry, gpu: GpuArbiter, ttl_seconds: float):
        self.store, self.tasks, self.gpu, self.ttl = store, tasks, gpu, ttl_seconds
        self._queue: "queue.Queue[str]" = queue.Queue()
        self._thread = threading.Thread(target=self._run, daemon=True, name="studio-jobs")

    def start(self) -> None:
        self._thread.start()

    def submit(self, job: Job) -> None:
        self.store.add(job)
        self._queue.put(job.id)

    def _run(self) -> None:
        while True:
            job = self.store.get(self._queue.get())
            if job is not None:
                self._execute(job)
            self.store.purge_older_than(self.ttl)

    def _execute(self, job: Job) -> None:
        job.status, job.started = "running", time.time()
        try:
            result = self.tasks.get(job.task).run(job, self.gpu)
            job.result = {**result, "seconds": round(time.time() - job.started, 1)}
            job.status = "done"
        except Exception as e:
            traceback.print_exc()
            job.status, job.error = "error", f"{type(e).__name__}: {e}"
        finally:
            job.finish()
            print(f"[job {job.id}] {job.task} {job.status} in {job.finished - job.started:.1f}s "
                  f"{job.error or ''}", flush=True)
