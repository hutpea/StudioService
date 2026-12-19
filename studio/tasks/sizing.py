"""Picture size from the old API's `aspect` ("1:1", "16:9", "auto") and `megapixels` fields."""
import math
from typing import Optional

MULTIPLE = 16          # FLUX.2 latents: VAE factor 8 x patch 2


def parse_aspect(aspect: str, reference_size: Optional[tuple[int, int]]) -> float:
    """Width / height. "auto" follows the first reference picture (1:1 without one)."""
    a = (aspect or "1:1").strip().lower()
    if a == "auto":
        return reference_size[0] / reference_size[1] if reference_size else 1.0
    try:
        w, h = (float(x) for x in a.split(":"))
        if w <= 0 or h <= 0:
            raise ValueError
    except ValueError:
        raise ValueError(f"aspect must look like 16:9 or be auto, got {aspect!r}")
    if not 0.25 <= w / h <= 4:
        raise ValueError("aspect must be between 1:4 and 4:1")
    return w / h


def size_for(aspect: str, megapixels: float, reference_size: Optional[tuple[int, int]] = None) -> tuple[int, int]:
    ratio = parse_aspect(aspect, reference_size)
    pixels = megapixels * 1024 * 1024
    w = math.sqrt(pixels * ratio)
    h = w / ratio
    return (max(MULTIPLE, int(round(w / MULTIPLE)) * MULTIPLE), max(MULTIPLE, int(round(h / MULTIPLE)) * MULTIPLE))
