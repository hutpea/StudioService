"""FluxSettings: where the weights are and how much memory each placement needs (from studio.toml options)."""
from dataclasses import dataclass, fields


@dataclass(frozen=True)
class FluxSettings:
    source_dir: str                  # the bf16 download (diffusers layout): scheduler, tokenizer, vae, configs
    fp8_dir: str                     # the fp8 copy tools/prepare_weights.py writes
    placement: str = "auto"          # stream | offload | gpu | auto (stream, else gpu); see generator.py
    # free memory a placement needs (GB), checked before loading; the fp8 weights are ~7.4 GB in total
    gpu_vram_gb: float = 9.5
    stream_vram_gb: float = 6.5      # peak at 1024x1024 (text encoder, then transformer + activations)
    offload_vram_gb: float = 4.5
    offload_ram_gb: float = 13.0
    load_ram_gb: float = 2.0         # stream and gpu read the weights from disk straight onto the GPU

    @classmethod
    def from_options(cls, options: dict) -> "FluxSettings":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in options.items() if k in known})
