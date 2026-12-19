"""MeshTask (task=3d): picture -> untextured GLB on the mesh backend. A call with only a prompt has its concept
drawn on the image backend first (the GpuArbiter swaps the two models on the GPU)."""
from dataclasses import dataclass
from typing import Optional

from PIL import Image

from ..gpu import GpuArbiter
from ..jobs import Job
from .base import Task, TaskInput
from .image import ImageRequest, draw, image_request

QUALITIES = ("low", "medium", "high")


@dataclass
class MeshRequest:
    picture: Optional[str]              # the caller's picture, or
    concept: Optional[ImageRequest]     # the concept to draw first when the call had only a prompt
    faces: int
    quality: str
    seed: int
    shape_model: Optional[str]          # None = the backend's default
    textured_requested: bool


class MeshTask(Task):
    names = ("3d",)
    backends = ("image", "mesh")
    output = "model"
    summary = ("3d: one picture in 'images', or only a prompt (concept drawn first at 1 MP); faces (default 40000), "
               "quality low/medium/high, seed, shape_model mini/2.1. Untextured GLB")

    def parse(self, inp: TaskInput) -> MeshRequest:
        pictures = inp.pictures("images")
        concept = None if pictures else image_request(inp, [], aspect="1:1", megapixels=1.0)
        return MeshRequest(picture=pictures[0] if pictures else None, concept=concept,
                           faces=inp.number("faces", 40000, 1000, 300000, int),
                           quality=inp.choice("quality", "high", QUALITIES),
                           seed=inp.number("seed", 0, 0, 2**63 - 1, int), shape_model=inp.text("shape_model"),
                           textured_requested=inp.flag("textured"))

    @staticmethod
    def keep_picture(path: str, job: Job) -> None:
        """The caller's picture becomes the job's image output (GET /api/jobs/{id}/image), as a PNG that keeps its
        transparency: a cut-out picture skips the backend's background removal."""
        with Image.open(path) as im:
            im.convert("RGBA" if "A" in im.getbands() or "transparency" in im.info else "RGB").save(job.path("image"))

    def run(self, job: Job, gpu: GpuArbiter) -> dict:
        r: MeshRequest = job.request
        concept_info = None
        if r.concept:
            concept_info = draw(gpu, r.concept, job.path("image"))
        else:
            self.keep_picture(r.picture, job)
        with gpu.use("mesh") as mesh:
            info = mesh.call("generate", image_path=job.path("image"), out_path=job.path("model"), faces=r.faces,
                             quality=r.quality, seed=r.seed, model=r.shape_model)
        return {**info, "model_url": job.url("model"), "concept_url": job.url("image"), "concept": concept_info,
                "textured": False, "textured_requested": r.textured_requested, "quality": r.quality,
                "seed": r.seed}
