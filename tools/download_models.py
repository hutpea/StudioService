"""Download backend weights into models/.  python tools/download_models.py [image|mesh|mesh21|voice|sfx ...]
(no argument: all but mesh21). After `image`, run tools/prepare_weights.py once to write models/klein-4b-fp8."""
import os
import sys

from huggingface_hub import snapshot_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# group -> [(repo, folder under models/, allow_patterns or None for the whole repo)]
REPOS = {
    "image": [("black-forest-labs/FLUX.2-klein-4B", "FLUX.2-klein-4B",
               ["model_index.json", "LICENSE.md", "scheduler/*", "tokenizer/*", "text_encoder/*", "transformer/*",
                "vae/*"])],
    "mesh": [("tencent/Hunyuan3D-2mini", "tencent/Hunyuan3D-2mini",
              ["hunyuan3d-dit-v2-mini/config.yaml", "hunyuan3d-dit-v2-mini/model.fp16.ckpt",
               "hunyuan3d-vae-v2-mini/config.yaml", "hunyuan3d-vae-v2-mini/model.fp16.ckpt"])],
    "mesh21": [("tencent/Hunyuan3D-2.1", "tencent/Hunyuan3D-2.1", ["hunyuan3d-dit-v2-1/*", "hunyuan3d-vae-v2-1/*"])],
    "voice": [(r, r.split("/")[1], None) for r in (
        "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "Qwen/Qwen3-TTS-12Hz-1.7B-Base", "Qwen/Qwen3-TTS-Tokenizer-12Hz")],
    "sfx": [("OpenMOSS-Team/MOSS-SoundEffect-v2.0", "MOSS-SoundEffect-v2.0", None)],
}
DEFAULT = ("image", "mesh", "voice", "sfx")


def main(groups):
    for group in groups or DEFAULT:
        for repo, folder, patterns in REPOS[group]:
            dest = os.path.join(ROOT, "models", folder)
            print(f"[{group}] {repo} -> {dest}", flush=True)
            snapshot_download(repo, local_dir=dest, allow_patterns=patterns)
    print("done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
