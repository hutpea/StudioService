"""VoiceGenerator: text -> speech (WAV) with Qwen3-TTS 1.7B. Three checkpoints, one per mode, loaded one at a time:
  design - VoiceDesign: the voice is described in words (instruct), e.g. "old male wizard, deep, slow, hoarse"
  custom - CustomVoice: one of 9 preset speakers, instruct says how to speak (tone, emotion)
  clone  - Base: the voice of a short reference clip (ref_audio, with its transcript ref_text when known)
Only this module knows the qwen_tts package."""
import gc
import time
from dataclasses import dataclass

import soundfile as sf
import torch

MODES = ("design", "custom", "clone")


@dataclass(frozen=True)
class VoiceSettings:
    design_dir: str
    custom_dir: str
    clone_dir: str
    default_mode: str = "design"

    @classmethod
    def from_options(cls, options: dict) -> "VoiceSettings":
        return cls(design_dir=options["design_dir"], custom_dir=options["custom_dir"],
                   clone_dir=options["clone_dir"], default_mode=options.get("default_mode", "design"))

    def model_dir(self, mode: str) -> str:
        return {"design": self.design_dir, "custom": self.custom_dir, "clone": self.clone_dir}[mode]


class VoiceGenerator:
    def __init__(self, settings: VoiceSettings):
        self.settings = settings
        self._model = None
        self.mode = None

    def load(self, mode: str) -> float:
        """Load the checkpoint of a mode (unloading the other one first). Returns the seconds it took."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {list(MODES)}")
        if mode == self.mode:
            return 0.0
        from qwen_tts import Qwen3TTSModel
        self._model, self.mode = None, None
        gc.collect()
        torch.cuda.empty_cache()
        t0 = time.time()
        self._model = Qwen3TTSModel.from_pretrained(self.settings.model_dir(mode), device_map="cuda:0",
                                                    dtype=torch.bfloat16, attn_implementation="sdpa")
        self.mode = mode
        return round(time.time() - t0, 1)

    def speak(self, out_path: str, text: str, mode: str, language: str, instruct: str = None, speaker: str = None,
              ref_audio: str = None, ref_text: str = None, seed: int = 0) -> dict:
        load_seconds = self.load(mode)
        torch.manual_seed(seed)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        m = self._model
        if mode == "design":
            wavs, sr = m.generate_voice_design(text=text, language=language, instruct=instruct)
        elif mode == "custom":
            speakers = {s.lower(): s for s in m.get_supported_speakers()}
            if speaker.lower() not in speakers:
                raise ValueError(f"speaker must be one of {sorted(speakers.values())}")
            wavs, sr = m.generate_custom_voice(text=text, language=language, speaker=speakers[speaker.lower()],
                                               instruct=instruct or "")
        else:
            wavs, sr = m.generate_voice_clone(text=text, language=language, ref_audio=ref_audio, ref_text=ref_text,
                                              x_vector_only_mode=not ref_text)
        seconds = time.time() - t0
        sf.write(out_path, wavs[0], sr)
        return {"mode": mode, "sample_rate": int(sr), "duration": round(len(wavs[0]) / sr, 2),
                "generate_seconds": round(seconds, 2), "load_seconds": load_seconds,
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "seed": seed,
                "model": f"qwen3-tts-1.7b-{mode}"}
