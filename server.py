"""Start Studio: envs\\gateway\\Scripts\\python.exe server.py  (or start.ps1).

The composition root: reads studio.toml, builds the backends, the GPU arbiter, the tasks, the job queue and the
HTTP app, and serves it on every configured port."""
import asyncio

from studio.config import StudioConfig

HOST = "127.0.0.1"          # this PC only: not a setting, since the API has no authentication


def build(config: StudioConfig):
    from studio.api import create_app
    from studio.backends import ProcessBackend
    from studio.gpu import GpuArbiter
    from studio.jobqueue import JobQueue
    from studio.jobs import JobStore
    from studio.tasks import ALL_TASKS, TaskRegistry

    backends = {name: ProcessBackend(cfg) for name, cfg in config.backends.items()}
    gpu = GpuArbiter(backends)
    tasks = TaskRegistry([cls() for cls in ALL_TASKS], backends.keys())
    store = JobStore(config.server.jobs_dir)
    jobs = JobQueue(store, tasks, gpu, ttl_seconds=config.server.job_ttl_hours * 3600)
    return create_app(config, store, jobs, tasks, gpu), jobs, gpu


async def serve(app, ports) -> None:
    import uvicorn
    servers = [uvicorn.Server(uvicorn.Config(app, host=HOST, port=p, log_level="warning")) for p in ports]
    for s in servers[1:]:
        s.install_signal_handlers = lambda: None       # the first server handles Ctrl+C and stops the others
    first = asyncio.ensure_future(servers[0].serve())
    rest = [asyncio.ensure_future(s.serve()) for s in servers[1:]]
    await first
    for s in servers[1:]:
        s.should_exit = True
    await asyncio.gather(*rest, return_exceptions=True)


def main():
    config = StudioConfig.load()
    app, jobs, gpu = build(config)
    jobs.start()
    gpu.start_idle_reaper()
    print(f"[studio] backends {list(config.backends)}, listening on "
          f"{', '.join(f'http://localhost:{p}' for p in config.server.ports)}", flush=True)
    try:
        asyncio.run(serve(app, config.server.ports))
    finally:
        gpu.unload()                                    # end every worker process with the gateway


if __name__ == "__main__":
    main()
