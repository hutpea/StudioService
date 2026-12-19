"""FP8 weight storage for Linear layers (the RTX 3060 has no fp8 math, so weights are stored in fp8 with one bf16 scale
per output row and widened to bf16 just before each matmul). Halves the memory of the 4B transformer and the Qwen3
text encoder against bf16 with little loss in quality. Only this module knows the on-disk fp8 format."""
import re
from typing import Iterable

import torch
import torch.nn.functional as F
from torch import nn

FP8 = torch.float8_e4m3fn
FP8_MAX = torch.finfo(FP8).max
SCALE_SUFFIX = ".fp8_scale"


class Fp8Linear(nn.Module):
    """nn.Linear with an fp8 weight (out, in) and a per-row scale (out, 1)."""

    def __init__(self, in_features: int, out_features: int, bias: bool, compute_dtype=torch.bfloat16):
        super().__init__()
        self.in_features, self.out_features, self.compute_dtype = in_features, out_features, compute_dtype
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=FP8), requires_grad=False)
        self.fp8_scale = nn.Parameter(torch.empty(out_features, 1, dtype=compute_dtype), requires_grad=False)
        self.bias = nn.Parameter(torch.empty(out_features, dtype=compute_dtype), requires_grad=False) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.to(self.compute_dtype) * self.fp8_scale
        return F.linear(x.to(self.compute_dtype), w, self.bias)

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}, bias={self.bias is not None}, fp8"


def quantize(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """bf16/fp32 (out, in) -> (fp8 weight, bf16 per-row scale)."""
    w = weight.float()
    scale = (w.abs().amax(dim=1, keepdim=True) / FP8_MAX).clamp(min=1e-12)
    return (w / scale).to(FP8), scale.to(torch.bfloat16)


def linear_names(model: nn.Module, skip_patterns: Iterable[str]) -> list[str]:
    """Names of the nn.Linear modules to store in fp8 (a name matching any skip regex stays bf16)."""
    skip = [re.compile(p) for p in skip_patterns]
    return [n for n, m in model.named_modules()
            if isinstance(m, nn.Linear) and not any(p.search(n) for p in skip)]


def swap_linears(model: nn.Module, names: Iterable[str]) -> None:
    """Replace the named nn.Linear modules (usually on the meta device) by empty Fp8Linear ones."""
    for name in names:
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        old = getattr(parent, child)
        with torch.device("meta"):
            setattr(parent, child, Fp8Linear(old.in_features, old.out_features, old.bias is not None))
