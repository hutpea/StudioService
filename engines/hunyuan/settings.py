"""Hunyuan3D settings: the shape models, the quality presets and the paths (from studio.toml options)."""
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class ShapeModelSpec:
    """One Hunyuan3D shape model: the Hugging Face repo and subfolder of its DiT, and the upstream code that runs it
    (its config.yaml names classes of that package: Hunyuan3D-2mini needs the 2.0 code, 2.1 its own)."""
    key: str
    repo: str
    subfolder: str
    ram_gb: float     # free RAM needed while loading (fp16 build + memory-mapped checkpoint), checked before loading
    code_dir: str     # folder put on sys.path, relative to vendor_dir
    package: str      # its Python package with pipelines / postprocessors


SHAPE_MODELS = {
    "mini": ShapeModelSpec("mini", "tencent/Hunyuan3D-2mini", "hunyuan3d-dit-v2-mini", ram_gb=6,
                           code_dir="Hunyuan3D-2", package="hy3dgen.shapegen"),
    "2.1": ShapeModelSpec("2.1", "tencent/Hunyuan3D-2.1", "hunyuan3d-dit-v2-1", ram_gb=12,
                          code_dir="Hunyuan3D-2.1/hy3dshape", package="hy3dshape"),
}


@dataclass(frozen=True)
class QualityPreset:
    steps: int
    octree_resolution: int
    guidance_scale: float = 5.0


QUALITY = {
    "low": QualityPreset(steps=25, octree_resolution=256),
    "medium": QualityPreset(steps=40, octree_resolution=320),
    "high": QualityPreset(steps=50, octree_resolution=384),
}


@dataclass(frozen=True)
class HunyuanSettings:
    models_dir: str                  # HY3DGEN_MODELS: tencent/<repo>/<subfolder>
    vendor_dir: str                  # upstream code: Hunyuan3D-2 (for mini) and Hunyuan3D-2.1
    default_model: str = "mini"
    # keep the weights in RAM and move each part to the GPU only while it runs (needed when other apps hold VRAM)
    cpu_offload: bool = False

    @classmethod
    def from_options(cls, options: dict) -> "HunyuanSettings":
        s = cls(models_dir=options["models_dir"], vendor_dir=options["vendor_dir"],
                default_model=options.get("default_model", "mini"), cpu_offload=bool(options.get("cpu_offload")))
        if s.default_model not in SHAPE_MODELS:
            raise ValueError(f"default_model must be one of {list(SHAPE_MODELS)}")
        if not os.path.isdir(s.models_dir):
            raise FileNotFoundError(f"models_dir {s.models_dir} does not exist")
        return s
