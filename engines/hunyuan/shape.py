"""ShapeGenerator: image -> untextured mesh (GLB) with Hunyuan3D shape models. Only this module knows Hunyuan3D."""
import contextlib
import functools
import gc
import importlib
import os
import sys
import threading

import psutil
from PIL import Image

from .settings import QUALITY, SHAPE_MODELS, HunyuanSettings, ShapeModelSpec


class _UpstreamCode:
    """The pipeline and mesh clean-up classes of one upstream package (hy3dshape for 2.1, hy3dgen.shapegen for 2.0)."""

    def __init__(self, vendor_dir: str, spec: ShapeModelSpec):
        path = os.path.join(vendor_dir, spec.code_dir)
        if path not in sys.path:
            sys.path.insert(0, path)
        pipelines = importlib.import_module(spec.package + ".pipelines")
        post = importlib.import_module(spec.package + ".postprocessors")
        self.pipeline_cls = pipelines.Hunyuan3DDiTFlowMatchingPipeline
        self.floaters, self.degenerate, self.reducer = \
            post.FloaterRemover(), post.DegenerateFaceRemover(), post.FaceReducer()


class ShapeGenerator:
    def __init__(self, settings: HunyuanSettings):
        self.settings = settings
        os.environ.setdefault("HY3DGEN_MODELS", settings.models_dir)
        import torch  # imported late so the env is set first
        from rembg import new_session, remove
        self._torch = torch
        self._rembg_session, self._rembg_remove = new_session(), remove
        self._code: dict[str, _UpstreamCode] = {}
        self._pipeline = None
        self._loaded_key = None
        self._lock = threading.Lock()

    @property
    def loaded_model(self):
        return self._loaded_key

    def gpu_info(self) -> dict:
        t = self._torch
        if not t.cuda.is_available():
            return {"cuda": False}
        free, total = t.cuda.mem_get_info()
        return {"cuda": True, "name": t.cuda.get_device_name(0),
                "vram_free_gb": round(free / 2**30, 2), "vram_total_gb": round(total / 2**30, 2),
                "ram_free_gb": round(psutil.virtual_memory().available / 2**30, 1)}

    def _upstream(self, spec: ShapeModelSpec) -> _UpstreamCode:
        if spec.key not in self._code:
            self._code[spec.key] = _UpstreamCode(self.settings.vendor_dir, spec)
        return self._code[spec.key]

    @contextlib.contextmanager
    def _low_memory_load(self):
        """Upstream builds the whole model in fp32 and then reads the checkpoint into a second copy: for 2.1 that
        is ~22 GB of RAM at once, enough to take the PC down. Here the model is built in fp16 (it runs in fp16
        anyway) and the checkpoint is memory-mapped, so the peak is about the model's fp16 size."""
        t = self._torch
        real_load, real_dtype = t.load, t.get_default_dtype()
        t.load = functools.partial(real_load, mmap=True)
        t.set_default_dtype(t.float16)
        try:
            yield
        finally:
            t.load = real_load
            t.set_default_dtype(real_dtype)

    @staticmethod
    def _check_ram(spec: ShapeModelSpec) -> None:
        free_gb = psutil.virtual_memory().available / 2**30
        if free_gb < spec.ram_gb:
            raise MemoryError(f"model {spec.key} needs about {spec.ram_gb} GB of free RAM to load, only "
                              f"{free_gb:.1f} GB free: close other programs (Unity editors...) or use model mini")

    def load(self, key: str) -> None:
        """Load a shape model (mini | 2.1), unloading any other first: only one fits at a time."""
        if key == self._loaded_key:
            return
        spec = SHAPE_MODELS[key]
        code = self._upstream(spec)
        self._pipeline, self._loaded_key = None, None
        gc.collect()
        self._torch.cuda.empty_cache()
        self._check_ram(spec)
        with self._low_memory_load():
            pipe = code.pipeline_cls.from_pretrained(spec.repo, subfolder=spec.subfolder, use_safetensors=False,
                                                     device="cpu" if self.settings.cpu_offload else "cuda")
        gc.collect()
        if self.settings.cpu_offload:
            pipe.enable_model_cpu_offload()
        self._pipeline, self._loaded_key = pipe, key

    def _cut_out(self, image: Image.Image) -> Image.Image:
        if image.mode == "RGBA":
            return image
        return self._rembg_remove(image.convert("RGB"), session=self._rembg_session, bgcolor=[255, 255, 255, 0])

    def generate(self, image_path: str, out_path: str, *, faces: int, quality: str, seed: int,
                 model: str = None) -> dict:
        model = model or self.settings.default_model
        if model not in SHAPE_MODELS:
            raise ValueError(f"shape_model must be one of {list(SHAPE_MODELS)}")
        if quality not in QUALITY:
            raise ValueError(f"quality must be one of {list(QUALITY)}")
        with self._lock, self._torch.inference_mode():
            self.load(model)
            code = self._code[model]
            image = self._cut_out(Image.open(image_path))
            q = QUALITY[quality]
            gen = self._torch.Generator(device="cpu").manual_seed(seed)
            mesh = self._pipeline(image=image, num_inference_steps=q.steps, octree_resolution=q.octree_resolution,
                                  guidance_scale=q.guidance_scale, num_chunks=8000, generator=gen,
                                  output_type="trimesh")[0]
            mesh = code.floaters(mesh)
            mesh = code.degenerate(mesh)
            if len(mesh.faces) > faces:
                mesh = code.reducer(mesh, max_facenum=faces)
            mesh.export(out_path)
            self._torch.cuda.empty_cache()
            return {"faces": int(len(mesh.faces)), "vertices": int(len(mesh.vertices)),
                    "watertight": bool(mesh.is_watertight), "shape_model": model}
