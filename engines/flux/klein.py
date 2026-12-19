"""The FLUX.2 [klein] 4B parts as this service stores them: the diffusion transformer and the Qwen3-4B text encoder,
both with fp8 Linear weights (see fp8.py). Only this module and generator.py know the model's architecture.

The pipeline reads the text encoder's hidden states 9, 18 and 27 (output of layer 26) and never its last layer or LM
head, so only its first TEXT_LAYERS decoder layers are kept (28, not 27: the last hidden state comes out normed)."""
import glob
import json
import os

import torch
from accelerate import init_empty_weights
from safetensors import safe_open

from . import fp8

TEXT_LAYERS = 28
TRANSFORMER_STEM, TEXT_ENCODER_STEM, MANIFEST = "transformer", "text_encoder", "manifest.json"   # <stem>-0000N.safetensors
# kept in bf16: embeddings and norms (small, and precision matters there)
TRANSFORMER_SKIP = ("pos_embed", "norm", "embedder", "^proj_out$", "^x_embedder$", "^context_embedder$")
TEXT_ENCODER_SKIP = ("embed", "norm")


def transformer_skeleton(source_dir: str):
    from diffusers import Flux2Transformer2DModel
    config = Flux2Transformer2DModel.load_config(os.path.join(source_dir, "transformer"))
    with init_empty_weights():
        return Flux2Transformer2DModel.from_config(config)


def text_encoder_config(source_dir: str):
    from transformers import Qwen3Config
    config = Qwen3Config.from_pretrained(os.path.join(source_dir, "text_encoder"))
    config.num_hidden_layers = TEXT_LAYERS
    config.layer_types = config.layer_types[:TEXT_LAYERS]
    return config


def text_encoder_skeleton(source_dir: str):
    from transformers import Qwen3Model
    with init_empty_weights():
        return Qwen3Model(text_encoder_config(source_dir))


def text_encoder_key(source_key: str):
    """Source checkpoint key (Qwen3ForCausalLM) -> key of the kept Qwen3Model, or None to drop it."""
    if not source_key.startswith("model."):
        return None                                  # lm_head (tied to the embeddings anyway)
    key = source_key[len("model."):]
    if key.startswith("layers.") and int(key.split(".")[1]) >= TEXT_LAYERS:
        return None
    return key


def _shards(fp8_dir: str, stem: str) -> list[str]:
    return sorted(glob.glob(os.path.join(fp8_dir, f"{stem}-*.safetensors")))


def _load(model, fp8_dir: str, stem: str, names: list[str], device: str):
    """Fill a meta-device skeleton from the fp8 shards, loaded straight onto `device` (no copy in RAM for cuda)."""
    fp8.swap_linears(model, names)
    state = {}
    for path in _shards(fp8_dir, stem):
        with safe_open(path, "pt", device="cpu") as f:      # one tensor at a time through RAM
            for key in f.keys():
                state[key] = f.get_tensor(key).to(device)
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    if missing or unexpected:
        raise RuntimeError(f"{stem}: missing {missing[:5]}, unexpected {unexpected[:5]}")
    return model.to(device).eval().requires_grad_(False)


def load_transformer(source_dir: str, fp8_dir: str, device: str):
    manifest = json.load(open(os.path.join(fp8_dir, MANIFEST)))
    return _load(transformer_skeleton(source_dir), fp8_dir, TRANSFORMER_STEM, manifest["transformer"], device)


def load_text_encoder(source_dir: str, fp8_dir: str, device: str):
    manifest = json.load(open(os.path.join(fp8_dir, MANIFEST)))
    return _load(text_encoder_skeleton(source_dir), fp8_dir, TEXT_ENCODER_STEM, manifest["text_encoder"], device)


def weights_ready(fp8_dir: str) -> bool:
    return (os.path.exists(os.path.join(fp8_dir, MANIFEST))
            and all(_shards(fp8_dir, stem) for stem in (TRANSFORMER_STEM, TEXT_ENCODER_STEM)))
