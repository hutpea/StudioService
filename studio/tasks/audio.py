"""Audio tasks: VoiceTask (task=tts, spoken lines on the voice backend) and SfxTask (task=sfx, sound effects on the
sfx backend). Both write a WAV (GET /api/jobs/{id}/audio)."""
from dataclasses import asdict, dataclass
from typing import Optional

from ..gpu import GpuArbiter
from ..jobs import Job
from .base import InvalidRequest, Task, TaskInput

VOICE_MODES = ("auto", "design", "custom", "clone")


@dataclass
class VoiceRequest:
    text: str
    mode: str                     # design (voice from a description) | custom (preset speaker) | clone (reference)
    language: str                 # Auto, English, Chinese, Japanese, Korean, German, French, Russian, ...
    instruct: Optional[str]       # design: the voice; custom: how to say it (tone, emotion)
    speaker: Optional[str]        # custom: Ryan, Aiden, Vivian, Serena, Uncle_Fu, Dylan, Eric, Ono_Anna, Sohee
    ref_audio: Optional[str]      # clone: path of the reference clip
    ref_text: Optional[str]       # clone: what the reference clip says (better clone; optional)
    seed: int


class VoiceTask(Task):
    names = ("tts",)
    backends = ("voice",)
    output = "audio"
    summary = ("tts: text, and one of: voice=<description> (mode design), speaker=<preset> (+ instruct, mode "
               "custom), audio=<reference clip> (+ ref_text, mode clone); language (default Auto), seed")

    def parse(self, inp: TaskInput) -> VoiceRequest:
        text = inp.required_text("text", "prompt")
        if len(text) > 2000:
            raise InvalidRequest("text is limited to 2000 characters per job")
        refs = inp.files.get("audio", [])
        instruct = inp.text("voice", None, "instruct")
        speaker = inp.text("speaker")
        mode = inp.choice("mode", "auto", VOICE_MODES)
        if mode == "auto":
            mode = "clone" if refs else "custom" if speaker else "design"
        if mode == "design" and not instruct:
            raise InvalidRequest("mode design needs voice=<a description of the voice>, e.g. 'old male wizard, "
                                 "deep and slow, a little hoarse'")
        if mode == "custom" and not speaker:
            raise InvalidRequest("mode custom needs speaker=<preset name>")
        if mode == "clone" and not refs:
            raise InvalidRequest("mode clone needs a reference clip in the 'audio' field")
        return VoiceRequest(text=text, mode=mode, language=inp.text("language", "Auto"), instruct=instruct,
                            speaker=speaker, ref_audio=refs[0] if refs else None, ref_text=inp.text("ref_text"),
                            seed=inp.number("seed", 0, 0, 2**32 - 1, int))

    def run(self, job: Job, gpu: GpuArbiter) -> dict:
        with gpu.use("voice") as voice:
            info = voice.call("speak", out_path=job.path("audio"), **asdict(job.request))
        return {**info, "audio_url": job.url("audio")}


@dataclass
class SfxRequest:
    prompt: str
    seconds: float
    steps: int
    cfg_scale: float
    seed: int
    negative_prompt: str


class SfxTask(Task):
    names = ("sfx",)
    backends = ("sfx",)
    output = "audio"
    summary = ("sfx: prompt (English or Chinese), seconds (0.5-30, default 4), steps (default 50, model card 100), "
               "cfg_scale (default 4), seed, negative_prompt. 48 kHz mono WAV")

    def parse(self, inp: TaskInput) -> SfxRequest:
        return SfxRequest(prompt=inp.required_text("prompt", "text"),
                          seconds=round(inp.number("seconds", 4.0, 0.5, 30.0), 1),
                          steps=inp.number("steps", 50, 4, 200, int),
                          cfg_scale=inp.number("cfg_scale", 4.0, 1.0, 15.0),
                          seed=inp.number("seed", 0, 0, 2**32 - 1, int),
                          negative_prompt=inp.text("negative_prompt", ""))

    def run(self, job: Job, gpu: GpuArbiter) -> dict:
        with gpu.use("sfx") as sfx:
            info = sfx.call("generate", out_path=job.path("audio"), **asdict(job.request))
        return {**info, "audio_url": job.url("audio")}
