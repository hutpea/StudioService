"""End-to-end smoke test of every task, timed:  python test_client.py [--base URL] [--key K] [--only image,edit,3d,tts,sfx]
Writes its outputs to test_out/. Needs only requests (the gateway's environment has it)."""
import argparse
import os
import time

import requests

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_out")
SESSION = requests.Session()        # carries the X-API-Key header when --key is given (calls from another machine)
ICON = ("dark fantasy game icon, hand-painted, a cursed bone dagger with a glowing green gem, centered, "
        "bold readable silhouette, plain dark background")


def run(base, name, data, files=None, kind="image", ext="png"):
    t0 = time.time()
    r = SESSION.post(f"{base}/api/generate", data=data, files=files, timeout=60)
    if r.status_code >= 400:
        raise RuntimeError(f"{name}: {r.status_code} {r.text}")
    jid = r.json()["id"]
    while (job := SESSION.get(f"{base}/api/jobs/{jid}", timeout=30).json())["status"] not in ("done", "error"):
        time.sleep(1)
    if job["status"] == "error":
        raise RuntimeError(f"{name}: {job['error']}")
    out = os.path.join(OUT, f"{name}.{ext}")
    with open(out, "wb") as f:
        f.write(SESSION.get(f"{base}/api/jobs/{jid}/{kind}", timeout=300).content)
    SESSION.delete(f"{base}/api/jobs/{jid}", timeout=30)
    print(f"{name}: {time.time() - t0:.1f}s wall -> {out}\n    {job['result']}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8810")
    ap.add_argument("--only", default="image,edit,3d,tts,sfx")
    ap.add_argument("--key", default="", help="API key (studio.local.toml, [server] api_key), needed from another machine")
    a = ap.parse_args()
    if a.key:
        SESSION.headers["X-API-Key"] = a.key
    only = set(a.only.split(","))
    os.makedirs(OUT, exist_ok=True)
    print(SESSION.get(f"{a.base}/api/health", timeout=10).json())
    icon = os.path.join(OUT, "image.png")
    if "image" in only:
        icon = run(a.base, "image", {"prompt": ICON, "aspect": "1:1", "megapixels": "1", "seed": "1000"})
    if "edit" in only:
        with open(icon, "rb") as fh:
            run(a.base, "edit", {"task": "edit", "prompt": "make the gem glow red instead of green, keep everything "
                                 "else the same", "aspect": "auto", "megapixels": "1", "seed": "7"},
                files=[("images", ("icon.png", fh, "image/png"))])
    if "3d" in only:
        run(a.base, "mesh", {"task": "3d", "prompt": "a single bone dagger, the whole object in frame, plain light "
                             "grey background, soft even light", "quality": "low", "seed": "1"},
            kind="model", ext="glb")
    if "tts" in only:
        line = "So, another fool seeks the crown. Step closer, little king, and let the bones decide your fate."
        design = run(a.base, "tts_design", {"task": "tts", "text": line, "language": "English", "voice":
                     "an ancient undead lich, deep, slow and raspy male voice, menacing, echoing"},
                     kind="audio", ext="wav")
        run(a.base, "tts_custom", {"task": "tts", "text": "Checkmate. The board is mine.", "language": "English",
                                   "speaker": "Ryan", "instruct": "Triumphant and a little smug."},
            kind="audio", ext="wav")
        with open(design, "rb") as fh:
            run(a.base, "tts_clone", {"task": "tts", "text": "Your pawns are already mine.", "language": "English",
                                      "ref_text": line}, files=[("audio", ("ref.wav", fh, "audio/wav"))],
                kind="audio", ext="wav")
    if "sfx" in only:
        run(a.base, "sfx", {"task": "sfx", "prompt": "a heavy stone chess piece slams down on a wooden board, "
                            "short sharp impact", "seconds": "2", "seed": "3"}, kind="audio", ext="wav")
    print(SESSION.get(f"{a.base}/api/health", timeout=10).json())


if __name__ == "__main__":
    main()
