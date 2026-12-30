"""Downloads part of MLLM-Edit v1 (Yu et al., NeurIPS 2026), everyday photos edited by chat-style AI editors, as original +
edited pairs for EDIT-LOC. Licence: non-commercial research, cite the paper, do NOT re-upload (data/raw is gitignored).

    python tools/get_mllm_edit.py        -> data/raw/mllm_edit/<editor>/{Real,Tamper}/ + prompt.csv   (resumable)

TRAIN editors are fetched in full. From every other editor TEST_N pairs are fetched and never trained on, so the test
answers "does it catch an editor it has never seen?".
"""
import os
import random
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "raw", "mllm_edit")
REPO = "Zegkim/MLLM-Edit"
BASE = "MLLM-Edit-v1/Natural"
TRAIN = ["NanoBananaPro-Gemini3Pro", "GPTImage-2-1.5", "Seedream4.5", "QwenImageEditPlus", "FLUX.2-klein-Base9B"]
TEST = ["GrokImagine", "ReveV1", "HunyuanImage3.0", "Wan2.6Image", "KlingImage3.0", "GLM-Image", "JoyAI-Image-Edit"]
TEST_N = 80
MIN_FREE_GB = 12


def _get(url, stream=False):
    for k in range(6):
        try:
            r = requests.get(url, timeout=60)
            if r.status_code == 200:
                return r
            if r.status_code == 429:
                time.sleep(int(r.headers.get("retry-after") or 60))
                continue
            if r.status_code in (401, 403, 404):
                return None
        except requests.RequestException:
            pass
        time.sleep(3 * (k + 1))
    return None


def listing(editor, folder):
    url = f"https://huggingface.co/api/datasets/{REPO}/tree/main/{quote(f'{BASE}/{editor}/{folder}')}?limit=1000"
    out = []
    while url:
        r = _get(url)
        if r is None:
            break
        out += [x["path"] for x in r.json() if x["type"] == "file"]
        url = r.links.get("next", {}).get("url")
    return out


def fetch(path):
    dst = os.path.join(OUT, os.path.relpath(path, BASE))
    if os.path.isfile(dst):
        return True
    r = _get(f"https://huggingface.co/datasets/{REPO}/resolve/main/{quote(path)}")
    if r is None or not r.content:
        return False
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst + ".tmp", "wb") as f:
        f.write(r.content)
    os.replace(dst + ".tmp", dst)
    return True


def main():
    t0 = time.time()
    for editor in TEST + TRAIN:
        stem = lambda p: os.path.splitext(os.path.basename(p))[0]   # noqa: E731
        real, tam = ({stem(p): p for p in listing(editor, f)} for f in ("Real", "Tamper"))
        both = sorted(set(real) & set(tam))
        if editor in TEST:
            both = random.Random(3).sample(both, min(TEST_N, len(both)))
        fetch(f"{BASE}/{editor}/prompt.csv")
        ok = 0
        for b in range(0, len(both), 100):
            if shutil.disk_usage(ROOT).free / 1e9 < MIN_FREE_GB:
                sys.exit(f"STOPPED: less than {MIN_FREE_GB} GB free")
            files = [p for s in both[b:b + 100] for p in (real[s], tam[s])]
            with ThreadPoolExecutor(6) as ex:
                ok += sum(ex.map(fetch, files))
        print(f"{editor}: listed {len(real)}/{len(tam)}, paired {len(both)}, files ok {ok}  ({time.time() - t0:.0f}s)", flush=True)
    print("MLLM-EDIT DONE", flush=True)


if __name__ == "__main__":
    main()
