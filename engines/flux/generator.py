"""ImageGenerator: text (+ optional reference pictures) -> picture with FLUX.2 [klein] 4B, in the process that calls it
(the service runs it inside ImageModelProcess, see model_process.py, and ends that process to unload).

Where the ~7.1 GB of fp8 weights live is a Placement:
  stream  - nothing stays loaded but the VAE: each job reads the text encoder, then the transformer, from disk straight
            onto the GPU and drops it after use. Least RAM (~1.5 GB) and ~4.4 GB VRAM peak; the file cache makes the
            reads cheap after the first job.
  offload - weights in RAM (~12 GB private), each part moved to the GPU while it runs (diffusers model CPU offload).
  gpu     - everything resident on the GPU (~7.2 GB, 9.6 GB peak at 1024x1024): fastest only when nothing else
            wants VRAM (with Unity open, Windows pages it and a job takes 60-130 s).
"""
import gc
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import psutil
import torch
from PIL import Image

from . import klein
from .settings import FluxSettings

GB = 2 ** 30


@dataclass
class ImageRequestSpec:
    prompt: str
    width: int
    height: int
    steps: int
    seed: int
    references: list           # list[str]: paths of reference pictures (empty for plain text -> image)


class NotEnoughMemory(RuntimeError):
    pass


def free_memory_gb() -> tuple[float, float]:
    return torch.cuda.mem_get_info()[0] / GB, psutil.virtual_memory().available / GB


class Placement(ABC):
    name = ""
    vram_gb = 0.0               # free memory needed to load (checked before loading)
    ram_gb = 0.0

    def __init__(self, settings: FluxSettings):
        self.settings = settings

    def fits(self) -> bool:
        vram, ram = free_memory_gb()
        return vram >= self.vram_gb and ram >= self.ram_gb

    def _base_pipeline(self, device: str, text_encoder=None, transformer=None):
        from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler, Flux2KleinPipeline
        from transformers import AutoTokenizer
        src = self.settings.source_dir
        pipe = Flux2KleinPipeline(
            scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(src, subfolder="scheduler"),
            vae=AutoencoderKLFlux2.from_pretrained(src, subfolder="vae", torch_dtype=torch.bfloat16).to(device),
            text_encoder=text_encoder, tokenizer=AutoTokenizer.from_pretrained(os.path.join(src, "tokenizer")),
            transformer=transformer, is_distilled=True)
        pipe.set_progress_bar_config(disable=True)
        return pipe

    def _load_text_encoder(self, device: str):
        return klein.load_text_encoder(self.settings.source_dir, self.settings.fp8_dir, device)

    def _load_transformer(self, device: str):
        tr = klein.load_transformer(self.settings.source_dir, self.settings.fp8_dir, device)
        if tr.dtype != torch.bfloat16:
            raise RuntimeError(f"transformer reports dtype {tr.dtype}, expected bfloat16")
        return tr

    @abstractmethod
    def build(self):
        """Load what this placement keeps loaded; returns the pipeline."""

    def run(self, pipe, spec: ImageRequestSpec, refs: list, generator: torch.Generator) -> Image.Image:
        return pipe(prompt=spec.prompt, image=refs or None, width=spec.width, height=spec.height,
                    num_inference_steps=spec.steps, guidance_scale=1.0, generator=generator).images[0]


class GpuPlacement(Placement):
    name = "gpu"

    @property
    def vram_gb(self):
        return self.settings.gpu_vram_gb

    @property
    def ram_gb(self):
        return self.settings.load_ram_gb

    def build(self):
        return self._base_pipeline("cuda", self._load_text_encoder("cuda"), self._load_transformer("cuda"))


class OffloadPlacement(Placement):
    name = "offload"

    @property
    def vram_gb(self):
        return self.settings.offload_vram_gb

    @property
    def ram_gb(self):
        return self.settings.offload_ram_gb

    def build(self):
        pipe = self._base_pipeline("cpu", self._load_text_encoder("cpu"), self._load_transformer("cpu"))
        pipe.enable_model_cpu_offload()
        return pipe


class StreamPlacement(Placement):
    name = "stream"

    @property
    def vram_gb(self):
        return self.settings.stream_vram_gb

    @property
    def ram_gb(self):
        return self.settings.load_ram_gb

    def build(self):
        return self._base_pipeline("cuda")

    def run(self, pipe, spec, refs, generator):
        try:
            pipe.text_encoder = self._load_text_encoder("cuda")
            with torch.no_grad():
                embeds, _ = pipe.encode_prompt(prompt=spec.prompt, device=torch.device("cuda"))
        finally:
            pipe.text_encoder = None
            self._release()
        try:
            pipe.transformer = self._load_transformer("cuda")
            return pipe(prompt_embeds=embeds, image=refs or None, width=spec.width, height=spec.height,
                        num_inference_steps=spec.steps, guidance_scale=1.0, generator=generator).images[0]
        finally:
            pipe.transformer = None
            self._release()

    @staticmethod
    def _release():
        gc.collect()                    # the models hold reference cycles: free their VRAM now
        torch.cuda.empty_cache()


PLACEMENTS = {p.name: p for p in (StreamPlacement, OffloadPlacement, GpuPlacement)}
AUTO_ORDER = ("stream", "gpu")          # auto: the lean one first


class ImageGenerator:
    def __init__(self, settings: FluxSettings):
        self.settings = settings
        self._pipe = None
        self._placement: Optional[Placement] = None
        self.last_used = 0.0
        self.load_seconds: Optional[float] = None

    @property
    def loaded(self) -> bool:
        return self._pipe is not None

    @property
    def placement(self) -> Optional[str]:
        return self._placement.name if self._placement else None

    def _choose_placement(self) -> Placement:
        wanted = self.settings.placement
        names = AUTO_ORDER if wanted == "auto" else (wanted,)
        if any(n not in PLACEMENTS for n in names):
            raise ValueError(f"placement must be auto or one of {list(PLACEMENTS)}, got {wanted!r}")
        candidates = [PLACEMENTS[n](self.settings) for n in names]
        for p in candidates:
            if p.fits():
                return p
        vram, ram = free_memory_gb()
        needs = ", ".join(f"{p.name} needs {p.vram_gb} GB VRAM + {p.ram_gb} GB RAM" for p in candidates)
        raise NotEnoughMemory(f"not enough free memory to load FLUX.2 klein: {vram:.1f} GB VRAM and {ram:.1f} GB "
                              f"RAM free ({needs}). Close spare Unity editors or other programs that use the GPU.")

    def ensure_loaded(self) -> None:
        if self._pipe is not None:
            return
        if not klein.weights_ready(self.settings.fp8_dir):
            raise RuntimeError("fp8 weights missing: run download_models.py, then prepare_weights.py")
        t0 = time.time()
        placement = self._choose_placement()
        self._pipe, self._placement = placement.build(), placement
        self.load_seconds = round(time.time() - t0, 1)
        self.last_used = time.time()
        print(f"[flux] loaded ({placement.name}) in {self.load_seconds}s", flush=True)

    def generate(self, spec: ImageRequestSpec, out_path: str) -> dict:
        self.ensure_loaded()
        refs = [Image.open(p).convert("RGB") for p in spec.references]
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        image = self._placement.run(self._pipe, spec, refs, torch.Generator("cpu").manual_seed(spec.seed))
        seconds = time.time() - t0
        image.save(out_path)
        self.last_used = time.time()
        return {"width": image.width, "height": image.height, "steps": spec.steps, "seed": spec.seed,
                "references": len(refs), "generate_seconds": round(seconds, 2), "placement": self.placement,
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / GB, 2),
                "process_ram_gb": round(psutil.Process().memory_info().rss / GB, 2),
                "vram_after_gb": round(torch.cuda.memory_allocated() / GB, 2)}
