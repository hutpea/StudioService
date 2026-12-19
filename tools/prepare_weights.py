"""One-off: write the fp8 copy of FLUX.2 [klein] 4B that the image backend loads (~7.4 GB) from the bf16 download.
Streams one tensor at a time, so it needs little RAM (no GPU). Run it with the image backend's Python:
    <image python> tools/prepare_weights.py            (source_dir and fp8_dir from studio.toml [backends.image])"""
import json
import os
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from engines.flux import fp8, klein                     # noqa: E402
from studio.config import StudioConfig                  # noqa: E402


def shards(folder: str) -> list[str]:
    return sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".safetensors"))


SHARD_BYTES = 1 << 30   # written in ~1 GB shards so the conversion never holds a whole model in RAM


def convert(files: list[str], fp8_names: list[str], rename, out_dir: str, stem: str) -> None:
    targets = {n + ".weight" for n in fp8_names}
    out, done, size, shard = {}, set(), 0, 0

    def flush():
        nonlocal out, size, shard
        if out:
            shard += 1
            path = os.path.join(out_dir, f"{stem}-{shard:05d}.safetensors")
            save_file(out, path)
            print(f"wrote {path}: {os.path.getsize(path) / 2**30:.2f} GB", flush=True)
            done.update(out)
            out, size = {}, 0

    for path in files:
        with safe_open(path, "pt") as f:
            for key in f.keys():
                new = rename(key)
                if new is None:
                    continue
                t = f.get_tensor(key)
                if new in targets:
                    out[new], out[new[:-len(".weight")] + fp8.SCALE_SUFFIX] = fp8.quantize(t)
                else:
                    out[new] = t.to(torch.bfloat16) if t.is_floating_point() else t
                size += t.numel()
                if size >= SHARD_BYTES:
                    flush()
    flush()
    missing = targets - done
    if missing:
        raise RuntimeError(f"weights not found for {sorted(missing)[:5]}")


def main():
    s = StudioConfig.load().backends["image"].options
    s = type("Dirs", (), {"source_dir": s["source_dir"], "fp8_dir": s["fp8_dir"]})
    os.makedirs(s.fp8_dir, exist_ok=True)
    tr_names = fp8.linear_names(klein.transformer_skeleton(s.source_dir), klein.TRANSFORMER_SKIP)
    te_names = fp8.linear_names(klein.text_encoder_skeleton(s.source_dir), klein.TEXT_ENCODER_SKIP)
    print(f"fp8 linears: transformer {len(tr_names)}, text encoder {len(te_names)}", flush=True)
    convert(shards(os.path.join(s.source_dir, "transformer")), tr_names, lambda k: k,
            s.fp8_dir, klein.TRANSFORMER_STEM)
    convert(shards(os.path.join(s.source_dir, "text_encoder")), te_names, klein.text_encoder_key,
            s.fp8_dir, klein.TEXT_ENCODER_STEM)
    json.dump({"transformer": tr_names, "text_encoder": te_names, "text_layers": klein.TEXT_LAYERS},
              open(os.path.join(s.fp8_dir, klein.MANIFEST), "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
