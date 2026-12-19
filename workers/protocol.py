"""The worker side of a ProcessBackend (studio/backends/process.py): one JSON object per line on stdin, one reply per
line on stdout. Standard library only, since each worker runs in its backend's own Python environment.

    {"op": "load"}                       -> {"ok": true, "result": {...}}    load the engine's model
    {"op": "<name>", "args": {...}}      -> {"ok": true, "result": {...}}    call Engine.<name>(**args)
    {"op": "exit"} or stdin closed       -> the process ends (and the OS takes back all its memory)

The real stdout is kept for replies only: everything else written to stdout (prints, progress bars of the model
libraries) is sent to stderr, which the gateway copies to its log."""
import json
import os
import sys
import traceback
from abc import ABC, abstractmethod


class Engine(ABC):
    """A model a worker serves. Operations are its public methods listed in `operations`."""
    operations: tuple = ()

    def __init__(self, options: dict):
        self.options = options

    @abstractmethod
    def load(self) -> dict:
        """Load the model; return what was loaded (shown in GET /api/backends)."""


def _reply_channel():
    """Keep the real stdout for replies and point fd 1 (and sys.stdout) at stderr."""
    reply = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return reply


def serve(engine_factory) -> None:
    """Run the request loop. engine_factory(options) builds the Engine (imports heavy libraries lazily)."""
    reply = _reply_channel()
    options = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    engine = None

    def send(**msg):
        reply.write(json.dumps(msg) + "\n")
        reply.flush()

    for line in sys.stdin:
        if not line.strip():
            continue
        msg = json.loads(line)
        op = msg.get("op")
        if op == "exit":
            break
        try:
            if engine is None:
                engine = engine_factory(options)
            if op == "load":
                send(ok=True, result=engine.load())
            elif op in engine.operations:
                send(ok=True, result=getattr(engine, op)(**msg.get("args", {})))
            else:
                send(ok=False, error=f"unknown operation {op!r}; this worker has {list(engine.operations)}")
        except Exception as e:
            traceback.print_exc()
            send(ok=False, error=f"{type(e).__name__}: {e}")
