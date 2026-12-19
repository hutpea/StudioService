"""HTTP routes. The old services' calls keep their shape, so the game's scripts work unchanged:
GET /api/health, POST /api/generate (multipart, task=image|edit|3d|tts|sfx), GET /api/jobs/{id},
GET /api/jobs/{id}/image|model|audio, DELETE /api/jobs/{id}, POST /api/unload, GET /licenses/{name}.
New: POST /api/run (the same form; waits and answers with the result file itself), GET /api/backends, GET /api/tasks.

Calls from other machines need the API key (studio.local.toml, [server] api_key) as the X-API-Key header or ?key=; calls from
this PC never do, so the game's scripts run unchanged.

The routes only translate HTTP: a Task validates and runs each job, the GpuArbiter owns the backends."""
import hmac
import ipaddress
import json
import os
import shutil

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile

from .config import StudioConfig
from .gpu import GpuArbiter, UnknownBackend
from .jobqueue import JobQueue
from .jobs import OUTPUTS, Job, JobStore
from .tasks import InvalidRequest, TaskInput, TaskRegistry


def save_uploads(form, folder: str) -> tuple[dict, dict]:
    """Split a multipart form into its text fields and its files, saved in the job's folder (<field><n><ext>)."""
    fields, files = {}, {}
    for key, value in form.multi_items():
        if isinstance(value, UploadFile):
            n = len(files.setdefault(key, []))
            ext = os.path.splitext(value.filename or "")[1].lower() or ".bin"
            path = os.path.join(folder, f"in_{key}{n}{ext}")
            with open(path, "wb") as f:
                shutil.copyfileobj(value.file, f)
            files[key].append(path)
        else:
            fields[key] = value
    return fields, files


def is_local(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def presented_key(request: Request) -> str:
    auth = request.headers.get("authorization", "")
    return (request.headers.get("x-api-key") or request.query_params.get("key")
            or (auth[7:] if auth.lower().startswith("bearer ") else ""))


def create_app(config: StudioConfig, store: JobStore, jobs: JobQueue, tasks: TaskRegistry,
               gpu: GpuArbiter) -> FastAPI:
    app = FastAPI(title="Studio: local image, 3D, voice and sound effect API")
    api_key = config.server.api_key

    @app.middleware("http")
    async def require_key(request: Request, call_next):
        open_path = request.url.path == "/api/health"
        if (api_key and not open_path and not is_local(request.client.host if request.client else "")
                and not hmac.compare_digest(presented_key(request), api_key)):
            return JSONResponse({"detail": "missing or wrong API key (X-API-Key header or ?key=)"}, status_code=401)
        return await call_next(request)

    @app.get("/api/health")
    def health():
        state = gpu.describe()
        return {"status": "ready", "queue_size": store.pending_count(), "tasks": tasks.names,
                "loaded": state["loaded"], "busy": state["busy"], "gpu": state["device"]}

    @app.get("/api/backends")
    def backends():
        return [b.describe() for b in gpu.backends.values()]

    @app.get("/api/tasks")
    def task_list():
        return {"tasks": tasks.describe(), "unavailable": tasks.unavailable}

    @app.post("/api/unload")
    def unload(backend: str = None):
        try:
            return {"unloaded": gpu.unload(backend)}
        except UnknownBackend as e:
            raise HTTPException(404, str(e))

    async def submit(request: Request) -> Job:
        """Validate the multipart call with its Task and queue the job (400 on a bad call)."""
        form = await request.form()
        task_name = str(form.get("task") or "image").strip().lower()
        jid, folder = store.new_folder()
        try:
            task = tasks.get(task_name)
            fields, files = save_uploads(form, folder)
            job = Job(id=jid, task=task_name, folder=folder, request=task.parse(TaskInput(task_name, fields, files)))
        except InvalidRequest as e:
            shutil.rmtree(folder, ignore_errors=True)
            raise HTTPException(400, str(e))
        except Exception:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        finally:
            await form.close()
        jobs.submit(job)
        return job

    @app.post("/api/generate")
    async def generate(request: Request):
        job = await submit(request)
        return {"id": job.id, "status": "queued", "queue_size": store.pending_count()}

    @app.post("/api/run")
    async def run(request: Request, timeout: float = 1800, response: str = "file"):
        """One call, one result: queue the job, wait for it, answer with its output file (response=file, the
        default; the job's result is in the X-Studio-Result header) or with the job and absolute download URLs
        (response=json). The job stays for job_ttl_hours, so its files can still be fetched by id."""
        job = await submit(request)
        if not await run_in_threadpool(job.wait, timeout):
            raise HTTPException(504, f"job {job.id} still {job.status} after {timeout:.0f}s; poll /api/jobs/{job.id}")
        if job.status == "error":
            raise HTTPException(500, {"id": job.id, "error": job.error})
        kind = tasks.get(job.task).output
        if response == "json":
            base = str(request.base_url).rstrip("/")
            files = {k: base + job.url(k) for k in OUTPUTS if os.path.exists(job.path(k))}
            return {**job.to_json(), "output": kind, "files": files}
        name, media = OUTPUTS[kind]
        return FileResponse(job.path(kind), media_type=media, filename=f"{job.id}{os.path.splitext(name)[1]}",
                            headers={"X-Studio-Job": job.id,
                                     "X-Studio-Result": json.dumps(job.result, ensure_ascii=True, default=str)})

    def job_or_404(jid: str) -> Job:
        job = store.get(jid)
        if job is None:
            raise HTTPException(404, "no such job")
        return job

    @app.get("/api/jobs/{jid}")
    def job_status(jid: str):
        return job_or_404(jid).to_json()

    @app.get("/api/jobs/{jid}/{kind}")
    def job_output(jid: str, kind: str):
        if kind not in OUTPUTS:
            raise HTTPException(404, f"outputs are {list(OUTPUTS)}")
        job = job_or_404(jid)
        path = job.path(kind)
        if not os.path.exists(path):
            raise HTTPException(409, f"job is {job.status} and has no {kind}")
        name, media = OUTPUTS[kind]
        return FileResponse(path, media_type=media, filename=f"{jid}{os.path.splitext(name)[1]}")

    @app.delete("/api/jobs/{jid}")
    def job_delete(jid: str):
        if not store.delete(jid):
            raise HTTPException(409, "job is running or does not exist")
        return {"deleted": jid}

    @app.get("/licenses/{name}")
    def license_text(name: str):
        path = config.licenses.get(name)
        if not path or not os.path.exists(path):
            raise HTTPException(404, f"no such licence; available: {list(config.licenses)}")
        return FileResponse(path, media_type="text/plain")

    return app
