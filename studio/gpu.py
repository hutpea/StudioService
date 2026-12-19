"""GpuArbiter: the one place that decides which backend holds the GPU.

An exclusive backend is loaded only after every other exclusive backend has been unloaded, so the RTX 3060's 12 GB
holds one heavy model at a time. A backend that has been idle for its idle_unload_seconds is unloaded too, so Unity
and other programs get the memory back between batches."""
import contextlib
import subprocess
import threading
import time
from typing import Iterator

from .backends import Backend


class UnknownBackend(KeyError):
    pass


class GpuArbiter:
    def __init__(self, backends: dict[str, Backend], idle_check_seconds: float = 10):
        self.backends = backends
        self._lock = threading.RLock()
        self._busy: set[str] = set()
        self._idle_check = idle_check_seconds

    def get(self, name: str) -> Backend:
        try:
            return self.backends[name]
        except KeyError:
            raise UnknownBackend(f"no backend named {name!r} (configured: {list(self.backends)})")

    @contextlib.contextmanager
    def use(self, name: str) -> Iterator[Backend]:
        """Hold a loaded backend for the duration of the block; other exclusive backends are unloaded first."""
        backend = self.get(name)
        with self._lock:
            if backend.exclusive:
                for other in self.backends.values():
                    if other is not backend and other.exclusive and other.loaded:
                        print(f"[gpu] unloading {other.name} for {backend.name}", flush=True)
                        other.unload()
            backend.load()
            self._busy.add(name)
        try:
            yield backend
        finally:
            with self._lock:
                self._busy.discard(name)
                backend.last_used = time.time()

    def unload(self, name: str = None) -> list[str]:
        """Unload one backend, or all of them. Returns the names that were loaded."""
        with self._lock:
            targets = [self.get(name)] if name else list(self.backends.values())
            return [b.name for b in targets if b.name not in self._busy and b.unload()]

    def start_idle_reaper(self) -> None:
        threading.Thread(target=self._reap_idle, daemon=True, name="gpu-idle").start()

    def _reap_idle(self) -> None:
        while True:
            time.sleep(self._idle_check)
            now = time.time()
            with self._lock:
                for b in self.backends.values():
                    if (b.loaded and b.name not in self._busy and b.idle_unload_seconds > 0
                            and now - b.last_used > b.idle_unload_seconds):
                        print(f"[gpu] {b.name} idle for {b.idle_unload_seconds:.0f}s, unloading", flush=True)
                        b.unload()

    def describe(self) -> dict:
        return {"loaded": [b.name for b in self.backends.values() if b.loaded], "busy": sorted(self._busy),
                "device": gpu_info()}


def gpu_info() -> dict:
    """GPU name and memory from nvidia-smi (the gateway does not import torch)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.strip()
        name, used, total = (x.strip() for x in out.splitlines()[0].split(","))
        return {"name": name, "used_gb": round(int(used) / 1024, 2), "total_gb": round(int(total) / 1024, 2)}
    except Exception as e:
        return {"error": str(e)}
