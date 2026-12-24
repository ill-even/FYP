"""Makes AI-generated versions of the real Pakistani training photos used by CC-MAD's CLIP probe v2, so a probe v3 can
learn "generated" without also learning "not a Pakistani scene" (probe v2 saw 300 real Pakistani photos and no AI ones).

Method (after B-Free, Guillaro et al. CVPR 2025): Stable Diffusion 2 inpainting run on each real photo
    full     the whole image is masked, so the model draws a new Pakistani scene of the same size and framing
    partial  a random region (15-40% of the image) is masked and redrawn; the rest goes through the VAE,
             so this is the "AI edit of a real photo" case
Only the training photos are used (tools/train_aigen_probe_v2.pakistan_real); none of the test images are touched.

    python tools/train_aigen_probe_v2.py ... (main venv) writes nothing here; run in this order:
    .venv/Scripts/python.exe tools/gen_pk_ai.py sources     -> data/raw/aigen_pk/sources.json   (main venv)
    .venv_gen/Scripts/python.exe tools/gen_pk_ai.py gen [N]  -> data/raw/aigen_pk/{full,partial}_*.png (resumable)

GTX 16xx cards give black images in fp16, so the model runs in fp32 with CPU offload and attention slicing.
"""
import json
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "raw", "aigen_pk")
SOURCES = os.path.join(OUT, "sources.json")
MODEL = os.path.join(ROOT, "data", "models", "sd2_inpainting")
HF_MODEL = "sd2-community/stable-diffusion-2-inpainting"
SEED = 23
STEPS = 25
MAX_LONG = 768

PLACES = ("Karachi", "Lahore", "Islamabad", "Rawalpindi", "Peshawar", "Quetta", "Multan", "Hyderabad, Sindh",
          "Faisalabad", "Gilgit", "Hunza valley", "Swat valley", "Murree", "Skardu", "Gwadar", "Sukkur")
SCENES = ("a busy street", "a market with shops and signboards", "a road with rickshaws and motorbikes",
          "a university campus building", "a mosque", "a residential street with houses", "a highway",
          "a shopping area at night", "a park", "a railway station", "a beach", "mountains and a village",
          "an old city bazaar", "a roundabout with traffic", "a building with an Urdu signboard")
STYLE = ("photo taken on a phone", "realistic photograph", "DSLR photo, daytime", "street photography",
         "travel photo", "photo, overcast day")
NEG = "painting, drawing, illustration, cartoon, text artifacts, blurry, distorted"


def sources():
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import train_aigen_probe_v2 as v2
    os.makedirs(OUT, exist_ok=True)
    paths = [os.path.relpath(p, ROOT) for p in v2.pakistan_real()]
    json.dump(paths, open(SOURCES, "w"), indent=1)
    print(len(paths), "training photos ->", SOURCES)


def _size(w, h):
    s = 512 / min(w, h)
    W, H = w * s, h * s
    if max(W, H) > MAX_LONG:
        k = MAX_LONG / max(W, H)
        W, H = W * k, H * k
    return int(W) // 8 * 8, int(H) // 8 * 8


def _mask(W, H, rng, full):
    from PIL import Image, ImageDraw
    m = Image.new("L", (W, H), 255 if full else 0)
    if full:
        return m, 1.0
    d = ImageDraw.Draw(m)
    target = rng.uniform(0.15, 0.40) * W * H
    area = 0
    while area < target:
        bw, bh = rng.randint(W // 6, W // 2), rng.randint(H // 6, H // 2)
        x, y = rng.randint(0, W - bw), rng.randint(0, H - bh)
        (d.ellipse if rng.random() < 0.5 else d.rectangle)([x, y, x + bw, y + bh], fill=255)
        area = sum(1 for v in m.getdata() if v)
    return m, area / (W * H)


def gen(limit=None):
    import torch
    from diffusers import StableDiffusionInpaintPipeline
    from PIL import Image, ImageOps
    torch.set_num_threads(4)
    srcs = json.load(open(SOURCES))
    if limit:
        srcs = srcs[:int(limit)]
    # GEN_FP16=1 on a card with working fp16 (Colab T4); the GTX 1660 Super needs fp32
    fp16 = os.environ.get("GEN_FP16") == "1"
    model = MODEL if os.path.isdir(MODEL) else HF_MODEL
    pipe = StableDiffusionInpaintPipeline.from_pretrained(model, torch_dtype=torch.float16 if fp16 else torch.float32,
                                                          variant="fp16", safety_checker=None)
    if fp16:
        pipe = pipe.to("cuda")
    else:
        # fp32 weights (about 5 GB) do not fit next to the activations on a 6 GB card; Windows then spills into system
        # memory and one image took over 9 minutes. Offloading keeps only the part in use on the GPU.
        pipe.enable_model_cpu_offload()
        pipe.enable_attention_slicing()
    pipe.set_progress_bar_config(disable=True)
    log = os.path.join(OUT, "generated.jsonl")
    done = {json.loads(l)["out"] for l in open(log, encoding="utf-8")} if os.path.isfile(log) else set()
    t0, n = time.time(), 0
    for i, rel in enumerate(srcs):
        for kind in ("full", "partial"):
            name = f"{kind}_{i:03d}.png"
            if name in done:
                continue
            rng = random.Random(f"{SEED}-{i}-{kind}")
            im = ImageOps.exif_transpose(Image.open(os.path.join(ROOT, *rel.replace("\\", "/").split("/")))).convert("RGB")
            W, H = _size(*im.size)
            im = ImageOps.fit(im, (W, H), Image.BICUBIC)
            mask, frac = _mask(W, H, rng, kind == "full")
            prompt = f"{rng.choice(SCENES)} in {rng.choice(PLACES)}, Pakistan, {rng.choice(STYLE)}"
            g = torch.Generator("cuda").manual_seed(rng.randint(0, 2**31 - 1))
            out = pipe(prompt=prompt, negative_prompt=NEG, image=im, mask_image=mask, width=W, height=H,
                       num_inference_steps=STEPS, guidance_scale=7.5, generator=g).images[0]
            import numpy as np
            if np.asarray(out).max() < 10:
                print("  black image (NaN), skipped", name, flush=True)
                continue
            out.save(os.path.join(OUT, name))
            with open(log, "a", encoding="utf-8") as f:
                f.write(json.dumps({"out": name, "source": rel, "kind": kind, "mask_fraction": round(frac, 3),
                                    "prompt": prompt, "size": [W, H], "steps": STEPS}) + "\n")
            n += 1
            print(f"  {name} {W}x{H} ({(time.time() - t0) / n:.1f}s each)", flush=True)
    print("GEN DONE", n, "new images", flush=True)


if __name__ == "__main__":
    {"sources": sources, "gen": gen}[sys.argv[1]](*sys.argv[2:])
