"""SfxGenerator: text -> sound effect (48 kHz mono WAV, up to 30 s) with MOSS-SoundEffect v2.0 (DiT + flow matching,
Qwen3 text encoder, DAC VAE). Only this module knows the moss_soundeffect_v2 package.

Memory: upstream keeps everything on the GPU with the 1.4B DiT in fp32 (~11 GB resident, 14.5 GB peak: more than the
RTX 3060 has, so Windows pages and a job takes minutes). Here the model is built in RAM, the DiT is cast to bf16 (it
runs under bf16 autocast anyway), and the pipeline's own VRAM management moves each part to the GPU only while it
runs: the text encoder for the prompt, then the DiT for the steps, then the VAE to decode."""
import time
from dataclasses import dataclass

import soundfile as sf
import torch


@dataclass(frozen=True)
class SfxSettings:
    model_dir: str

    @classmethod
    def from_options(cls, options: dict) -> "SfxSettings":
        return cls(model_dir=options["model_dir"])


class SfxGenerator:
    def __init__(self, settings: SfxSettings):
        self.settings = settings
        self._pipe = None
        self.load_seconds = None

    def load(self) -> None:
        if self._pipe is not None:
            return
        from moss_soundeffect_v2 import MossSoundEffectPipeline
        t0 = time.time()
        pipe = MossSoundEffectPipeline.from_pretrained(self.settings.model_dir, torch_dtype=torch.bfloat16,
                                                       device="cpu")
        engine = pipe.engine
        self._to_bf16(engine.dit)
        engine.device = "cuda"                       # where load_models_to_device puts the part that runs
        engine.vram_management_enabled = True        # ... and every other part goes back to RAM
        self._pipe = pipe
        self.load_seconds = round(time.time() - t0, 1)

    @staticmethod
    def _to_bf16(module: torch.nn.Module) -> None:
        """Real floating tensors only: the rotary frequencies are a complex buffer and must stay complex."""
        for t in list(module.parameters()) + list(module.buffers()):
            if t.is_floating_point():
                t.data = t.data.to(torch.bfloat16)

    def generate(self, out_path: str, prompt: str, seconds: float, steps: int, cfg_scale: float, seed: int,
                 negative_prompt: str = "") -> dict:
        self.load()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        audio = self._pipe(prompt=prompt, seconds=seconds, num_inference_steps=steps, cfg_scale=cfg_scale,
                           seed=seed, negative_prompt=negative_prompt)
        wav = audio[0].detach().float().cpu().numpy().T          # (C, T) -> (T, C)
        sr = self._pipe.sample_rate
        sf.write(out_path, wav, sr)
        del audio
        torch.cuda.empty_cache()                     # between jobs the process holds no VRAM but its CUDA context
        return {"sample_rate": sr, "duration": round(wav.shape[0] / sr, 2), "steps": steps, "seed": seed,
                "generate_seconds": round(time.time() - t0, 2),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                "model": "moss-soundeffect-v2.0"}
