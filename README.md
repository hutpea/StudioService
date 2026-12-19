# Studio: one local API for pictures, 3D, voice and sound effects

Replaced the former FluxKleinService (port 8810) and Hunyuan3DService (port 8800) with a single gateway (their code,
environments and weights now live here; the old folders were deleted on 2026-12-10), and adds voice (TTS) and sound
effects. Studio listens on **both 8810 and 8800** with the old calls
unchanged, so `Tools/gen_icons.py`, `gen_ai_items.py`, `gen_ai_models.py` and the rest work as before.

| task= | Backend | Model | Licence |
|---|---|---|---|
| `image`, `edit` | image | FLUX.2 [klein] 4B, fp8 | Apache 2.0 |
| `3d` | mesh (+ image for a prompt-only call) | Hunyuan3D-2mini (or 2.1) | Tencent Hunyuan 3D Community (not EU/UK/KR) |
| `tts` | voice | Qwen3-TTS 12Hz 1.7B (VoiceDesign, CustomVoice, Base) | Apache 2.0 |
| `sfx` | sfx | MOSS-SoundEffect v2.0 | Apache 2.0 |

It runs on your own PC, for your own scripts: it listens on `127.0.0.1` only, no other machine can reach it, and calls
need no key.

## Setup

Needs Windows, an NVIDIA GPU (built and measured on 12 GB), [git](https://git-scm.com/) and
[uv](https://docs.astral.sh/uv/) (uv fetches the right Python versions itself). Leave tens of GB free on the disk.

```powershell
git clone https://github.com/hutpea/StudioService.git
cd StudioService
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

`setup.ps1` clones the upstream code into `vendor/`, builds the four Python environments in `envs/`, downloads the
model weights from Hugging Face into `models/` (no account needed) and writes the fp8 copy of FLUX. Run it again if a
download breaks off: finished parts are kept. To download less, from a PowerShell prompt:

```powershell
.\setup.ps1 -Groups image,voice   # only these weights: image, mesh, mesh21, voice, sfx
.\setup.ps1 -SkipModels           # no weights
```

Then start it, and test it from a second window:

```powershell
powershell -ExecutionPolicy Bypass -File .\start.ps1     # first window, stays open

# second window, in the same folder
curl.exe http://localhost:8810/api/health
envs\gateway\Scripts\python.exe test_client.py --only image
```

## Start

```powershell
.\start.ps1                 # http://localhost:8810 and http://localhost:8800
.\start.ps1 -Ports 8820     # another port
```

Nothing loads at start: a backend starts on its first job
and is unloaded after 5 minutes idle (`idle_unload_seconds` in `studio.toml`).

## Design

```
HTTP (studio/api.py)  ->  Task (studio/tasks/*)  ->  GpuArbiter (studio/gpu.py)  ->  Backend (studio/backends/*)
   translates HTTP         validates + runs a job      one heavy model on the GPU     child process, own Python
                                                                                         |  JSON lines on stdin/stdout
                                                                         workers/*_worker.py  ->  engines/<model>/
```

- **Gateway** (`server.py`, `studio/`): no torch. `JobQueue` runs one job at a time. `GpuArbiter.use(name)` unloads every
  other exclusive backend before loading the one asked for, so the 12 GB GPU holds one model at a time; a
  `task=3d` from a prompt draws its concept on `image`, then the arbiter swaps to `mesh`.
- **Backends** run as child processes, each with the Python environment named in `studio.toml`, so their libraries
  never clash (FLUX needs torch 2.11 / transformers 5, Hunyuan3D torch 2.5 / transformers 4.46, the audio models
  torch 2.9 / transformers 4.57). Unloading ends the process: Windows takes back every byte of RAM and VRAM.
- **Engines** (`engines/flux`, `engines/hunyuan`, `engines/voice`, `engines/sfx`): the only code that knows each model.
  **Workers** (`workers/*_worker.py`) wrap an engine in the line protocol (`workers/protocol.py`).

### Adding a backend

1. `engines/<name>/`: the model code. 2. `workers/<name>_worker.py`: an `Engine` subclass with `operations` and
`load()`, then `serve(MyEngine)`. 3. A `[backends.<name>]` table in `studio.toml` (python, worker, options, env).
4. A `Task` subclass in `studio/tasks/` (`parse` validates the form, `run` calls `gpu.use("<name>")`), added to
`ALL_TASKS`. Nothing else changes.

## Calling it

Full usage guide (Vietnamese, every field and example): [docs/API.md](docs/API.md).

One request, one result: `POST /api/run` takes the same form as `/api/generate`, waits, and answers with the file
itself (PNG, GLB or WAV; the job's details are in the `X-Studio-Result` header):

```powershell
curl.exe -X POST http://localhost:8810/api/run -F task=sfx -F "prompt=a sword clashes against a shield" -F seconds=2 -o clash.wav
curl.exe -X POST http://localhost:8810/api/run -F task=image -F "prompt=bone chess pawn icon" -o pawn.png
curl.exe -X POST "http://localhost:8810/api/run?response=json" -F task=tts -F "text=Checkmate." -F "voice=old wizard"
```

`?response=json` answers with the job and absolute download URLs instead;
`?timeout=<s>` (default 1800) answers 504 with the job id when it runs longer, and the job can then be polled.
Python: `requests.post(f"{base}/api/run", data={...}, files=[...]).content`.

## API

| Call | What |
|---|---|
| `GET /api/health` | `status` (ready), `queue_size`, `tasks`, `loaded`, GPU memory (same fields the scripts read) |
| `GET /api/tasks` / `GET /api/backends` | each task's fields / each backend's state |
| `POST /api/generate` | multipart, `task=` one of the table above, fields below. Returns `{"id"}` |
| `POST /api/run` | the same form; waits and returns the result file (or JSON with `?response=json`) |
| `GET /api/jobs/{id}` | `status` queued / running / done / error, `error`, `result` |
| `GET /api/jobs/{id}/image` `/model` `/audio` | PNG / GLB / WAV |
| `DELETE /api/jobs/{id}` | delete a finished job |
| `POST /api/unload[?backend=name]` | unload now |
| `GET /licenses/{name}` | `flux2-klein-4b.txt`, `hunyuan3d-2.txt`, `hunyuan3d-2.1.txt`, `qwen3-tts.txt`, `moss-soundeffect-v2.txt` |

Fields:
- `image`: `prompt`, `aspect` (`1:1`, `16:9`, ...), `megapixels` (0.05-2), `seed`, `steps` (default 4). `edit`: the same
  plus 1-4 pictures in `images`, `aspect=auto` keeps the first one's shape. `model`, `upsample` are ignored.
- `3d`: `images=<file>` or only a `prompt` (concept drawn at 1 MP), `faces` (40000), `quality` low/medium/high,
  `seed`, `shape_model` mini/2.1. Untextured GLB; texturing stays in the Blender CLI step.
- `tts`: `text`, `language` (Auto, English, Chinese, Japanese, Korean, German, French, Russian, Portuguese, Spanish,
  Italian; **no Vietnamese**), `seed`, and the voice, by `mode` (auto picks from the fields):
  - `voice=<description>` (design): e.g. "an ancient undead lich, deep, slow and raspy male voice, menacing"
  - `speaker=<preset>` + optional `instruct` (custom): Ryan, Aiden (English), Vivian, Serena, Uncle_Fu, Dylan, Eric,
    Ono_Anna, Sohee
  - `audio=<clip>` + `ref_text` (clone): a few seconds of a voice. For one consistent character voice: design a line
    once, then clone from it for every other line.
- `sfx`: `prompt` (English or Chinese), `seconds` (0.5-30, default 4), `steps` (default 50), `cfg_scale` (4), `seed`,
  `negative_prompt`. 48 kHz mono WAV.

```powershell
curl.exe -X POST http://localhost:8810/api/generate -F task=sfx -F "prompt=a stone chess piece slams on a wooden board" -F seconds=2
curl.exe -X POST http://localhost:8810/api/generate -F task=tts -F "text=Checkmate." -F "voice=old male wizard, deep and slow"
```

## Speed and memory (RTX 3060 12 GB, Unity open)

| Job | Time | Peak VRAM |
|---|---|---|
| image 1 MP | ~17 s (+ ~30 s first load) | 6.3 GB |
| edit 1 MP, 1 reference | ~30 s | 6.3 GB |
| 3d from a prompt, quality low | ~140 s (concept + model swap + mesh) | ~5 GB |
| tts, one line (2-8 s of speech) | 5-18 s (+ ~5 s when the mode changes) | 4.0-4.3 GB |
| sfx 2 s, 50 steps | ~37-53 s (+ ~25 s load) | 3.4 GB |

The sound-effect model always denoises a 30 s window, so a short effect costs about as much as a long one. Upstream
keeps it all on the GPU with the DiT in fp32 (14.5 GB peak, ~5 min per effect here); `engines/sfx/moss.py` casts the
DiT to bf16 and moves each part to the GPU only while it runs (same output, correlation 0.99997).

## Layout

Everything Studio needs is inside this folder (paths in `studio.toml` are relative to it). `setup.ps1` builds all of
it; the last column says from what (the exact commands are in the script):

| Folder | What | Rebuild |
|---|---|---|
| `envs/gateway` | the gateway (Python 3.12, no torch) | `uv venv envs/gateway --python 3.12`, `uv pip install -r requirements-gateway.txt` |
| `envs/image` | FLUX backend (Python 3.11, torch 2.11 cu128) | `uv venv envs/image --python 3.11`, `uv pip install -r requirements-image.txt` |
| `envs/mesh` | Hunyuan3D backend (Python 3.11, torch 2.5 cu124) | `uv venv envs/mesh --python 3.11`, `uv pip install -r requirements-mesh.txt` |
| `envs/audio` | voice and sfx backends (Python 3.12, torch 2.9 cu128) | see `requirements-audio.txt` |
| `models/` | FLUX.2-klein-4B (bf16 source: only scheduler, tokenizer, vae, configs are read) and its fp8 copy `klein-4b-fp8`, `tencent/Hunyuan3D-2mini` (+ 2.1), Qwen3-TTS, MOSS-SoundEffect | `python tools/download_models.py [image mesh mesh21 voice sfx]`, then `envs\image\Scripts\python.exe tools/prepare_weights.py` for the fp8 copy |
| `vendor/` | upstream code: Hunyuan3D-2 (mini), Hunyuan3D-2.1, MOSS-TTS | git clones of Tencent-Hunyuan/Hunyuan3D-2, Hunyuan3D-2.1, OpenMOSS/MOSS-TTS |
| `hf_cache/` | per-backend Hugging Face cache (mesh: DINOv2, rembg u2net) | filled on first use |

`test_client.py --base http://localhost:8810 [--only image,edit,3d,tts,sfx]`: end-to-end test of every task.
