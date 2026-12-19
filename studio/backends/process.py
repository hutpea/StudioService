"""ProcessBackend: runs a backend's engine in a child process, with that backend's own Python (so a backend can pin
its own torch / transformers), and talks to it with one JSON object per line (workers/protocol.py).

Unloading ends the child, so Windows takes back every byte of RAM and VRAM the model used. The gateway process
itself never imports torch."""
import json
import os
import subprocess
import threading
import time
from typing import Optional

from ..config import ROOT, BackendConfig
from .base import Backend, BackendError


class ProcessBackend(Backend):
    def __init__(self, config: BackendConfig):
        super().__init__(config.name, config.exclusive, config.idle_unload_seconds)
        self.config = config
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.RLock()
        self.load_info: Optional[dict] = None

    @property
    def loaded(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def describe(self) -> dict:
        return {**super().describe(), "load_info": self.load_info if self.loaded else None,
                "python": self.config.python, "worker": os.path.basename(self.config.worker)}

    def load(self) -> dict:
        with self._lock:
            if self.loaded:
                return self.load_info
            self._start()
            try:
                self.load_info = self._request({"op": "load"})
            except Exception:
                self.unload()
                raise
            self.last_used = time.time()
            return self.load_info

    def call(self, op: str, **args) -> dict:
        with self._lock:
            self.load()
            try:
                return self._request({"op": op, "args": args})
            finally:
                self.last_used = time.time()

    def unload(self) -> bool:
        with self._lock:
            if self._proc is None:
                return False
            proc, self._proc = self._proc, None
            try:
                if proc.poll() is None:
                    try:
                        proc.stdin.write(json.dumps({"op": "exit"}) + "\n")
                        proc.stdin.flush()
                    except OSError:
                        pass
                    try:
                        proc.wait(20)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(10)
            finally:
                for pipe in (proc.stdin, proc.stdout):
                    try:
                        pipe.close()
                    except OSError:
                        pass
            print(f"[{self.name}] unloaded", flush=True)
            return True

    def _start(self) -> None:
        cfg = self.config
        if not os.path.exists(cfg.python):
            raise BackendError(f"{self.name}: Python not found at {cfg.python} (see README.md, Setup)")
        env = {**os.environ, **cfg.env, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
        env.pop("PYTHONHOME", None)
        env["PYTHONPATH"] = ROOT        # the workers import workers/ and engines/ from the Studio folder
        self._proc = subprocess.Popen(
            [cfg.python, cfg.worker, json.dumps(cfg.options)], cwd=ROOT, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", bufsize=1,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        threading.Thread(target=self._pump_log, args=(self._proc,), daemon=True, name=f"{self.name}-log").start()
        print(f"[{self.name}] worker started (pid {self._proc.pid})", flush=True)

    def _pump_log(self, proc: subprocess.Popen) -> None:
        """The worker's stderr (its own prints and its libraries') goes to the gateway's log, prefixed."""
        for line in proc.stderr:
            line = line.rstrip()
            if line:
                print(f"[{self.name}] {line}", flush=True)

    def _request(self, message: dict) -> dict:
        proc = self._proc
        if proc is None or proc.poll() is not None:
            raise BackendError(f"{self.name}: worker is not running")
        try:
            proc.stdin.write(json.dumps(message) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
        except OSError:
            line = ""
        if not line:
            code = proc.wait(10) if proc.poll() is None else proc.returncode
            self._proc = None
            raise BackendError(f"{self.name}: worker process ended (exit code {code}); see the log above")
        reply = json.loads(line)
        if not reply.get("ok"):
            raise BackendError(f"{self.name}: {reply.get('error')}")
        return reply.get("result") or {}
