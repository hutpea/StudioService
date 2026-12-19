"""Studio settings, read once from studio.toml (path in STUDIO_CONFIG, default <root>/studio.toml).
The [server] table of <root>/studio.local.toml, which git ignores, overrides it: the API key lives there."""
import os
import tomllib
from dataclasses import dataclass, field

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def resolve(path: str) -> str:
    """A path from the config: absolute as given, else relative to the Studio folder."""
    return os.path.normpath(path if os.path.isabs(path) else os.path.join(ROOT, path))


@dataclass(frozen=True)
class BackendConfig:
    """One backend: the worker script it runs, in which Python, and when the gateway may unload it."""
    name: str
    python: str
    worker: str
    idle_unload_seconds: float = 300
    exclusive: bool = True                 # only one exclusive backend is loaded at a time (they share the GPU)
    options: dict = field(default_factory=dict)   # passed to the worker as JSON (its engine's own settings)
    env: dict = field(default_factory=dict)       # extra environment variables for the worker process (*_HOME
                                                  # values are paths, resolved like the others)


@dataclass(frozen=True)
class ServerConfig:
    host: str = "0.0.0.0"
    ports: tuple = (8810, 8800)
    jobs_dir: str = resolve("jobs")
    job_ttl_hours: float = 24
    api_key: str = ""                  # required from other machines when set; this PC (loopback) never needs it


@dataclass(frozen=True)
class StudioConfig:
    server: ServerConfig
    backends: dict           # name -> BackendConfig
    licenses: dict           # file name served at /licenses/<name> -> path

    @staticmethod
    def load(path: str = None) -> "StudioConfig":
        path = path or os.environ.get("STUDIO_CONFIG", os.path.join(ROOT, "studio.toml"))
        with open(path, "rb") as f:
            raw = tomllib.load(f)
        s = raw.get("server", {})
        local = os.path.join(ROOT, "studio.local.toml")
        if os.path.exists(local):
            with open(local, "rb") as f:
                s = {**s, **tomllib.load(f).get("server", {})}
        ports = os.environ.get("STUDIO_PORTS")          # e.g. "8820" for a test instance next to a running one
        server = ServerConfig(host=s.get("host", "0.0.0.0"),
                              ports=tuple(int(p) for p in ports.split(",")) if ports else tuple(s.get("ports", (8810,))),
                              jobs_dir=resolve(s.get("jobs_dir", "jobs")),
                              job_ttl_hours=float(s.get("job_ttl_hours", 24)),
                              api_key=os.environ.get("STUDIO_API_KEY", s.get("api_key", "")))
        backends = {}
        for name, b in raw.get("backends", {}).items():
            backends[name] = BackendConfig(
                name=name, python=resolve(b["python"]), worker=resolve(b["worker"]),
                idle_unload_seconds=float(b.get("idle_unload_seconds", 300)),
                exclusive=bool(b.get("exclusive", True)),
                options={k: (resolve(v) if k.endswith("_dir") and isinstance(v, str) else v)
                         for k, v in b.get("options", {}).items()},
                env={k: (resolve(v) if k.endswith("_HOME") else str(v)) for k, v in b.get("env", {}).items()})
        licenses = {k: resolve(v) for k, v in raw.get("licenses", {}).items()}
        return StudioConfig(server=server, backends=backends, licenses=licenses)
