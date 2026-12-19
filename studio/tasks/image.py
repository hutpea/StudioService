"""ImageTask: text -> picture (task=image) and picture(s) + text -> edited picture (task=edit), on the image backend."""
from dataclasses import asdict, dataclass

from PIL import Image

from ..gpu import GpuArbiter
from ..jobs import Job
from .base import InvalidRequest, Task, TaskInput
from .sizing import size_for

MAX_MEGAPIXELS = 2.0
MAX_REFERENCES = 4
DEFAULT_STEPS = 4          # FLUX.2 klein is step-distilled for 4 steps


@dataclass
class ImageRequest:
    prompt: str
    width: int
    height: int
    steps: int
    seed: int
    references: list           # paths of the reference pictures (empty for text -> image)


def image_request(inp: TaskInput, references: list, aspect: str = None, megapixels: float = None) -> ImageRequest:
    """The picture a call asks for (shared with MeshTask, which draws its concept the same way)."""
    prompt = inp.required_text("prompt")
    mp = megapixels if megapixels is not None else inp.number("megapixels", 1.0, 0.05, MAX_MEGAPIXELS)
    if len(references) > MAX_REFERENCES:
        raise InvalidRequest(f"at most {MAX_REFERENCES} reference pictures")
    ref_size = Image.open(references[0]).size if references else None
    try:
        w, h = size_for(aspect or inp.text("aspect", "1:1"), mp, ref_size)
    except ValueError as e:
        raise InvalidRequest(str(e))
    return ImageRequest(prompt=prompt, width=w, height=h, steps=inp.number("steps", DEFAULT_STEPS, 1, 50, int),
                        seed=inp.number("seed", 0, 0, 2**63 - 1, int), references=references)


def draw(gpu: GpuArbiter, request: ImageRequest, out_path: str) -> dict:
    with gpu.use("image") as image:
        return image.call("generate", out_path=out_path, **asdict(request))


class ImageTask(Task):
    names = ("image", "edit")
    backends = ("image",)
    summary = ("image: prompt, aspect (1:1, 16:9, ...), megapixels (0.05-2), seed, steps. "
               "edit: the same plus 1-4 pictures in 'images' (aspect=auto keeps the first one's shape)")

    def parse(self, inp: TaskInput) -> ImageRequest:
        # model (klein / p-h3 / ...) and upsample are accepted for compatibility with the old API and ignored
        refs = inp.pictures("images")
        if inp.task == "edit" and not refs:
            raise InvalidRequest("task=edit needs at least one picture in the 'images' field")
        return image_request(inp, refs)

    def run(self, job: Job, gpu: GpuArbiter) -> dict:
        info = draw(gpu, job.request, job.path("image"))
        return {**info, "image_url": job.url("image")}
