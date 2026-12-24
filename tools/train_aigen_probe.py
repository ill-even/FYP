"""Trains CC-MAD's CLIP-probe extension: a new branch for CC-MAD that recognises images from modern generators, combined
with CC-MAD's own probability into one verdict. The branch is a logistic-regression probe on CLIP ViT-L/14 image
features (the approach of Ojha et al., CVPR 2023, "Towards Universal Fake Image Detectors that Generalize Across
Generative Models"), trained on modern generators instead of the older GenImage set CC-MAD was trained on. Its
combiner takes CC-MAD's own probability as one of its inputs, so the original model stays part of the verdict.

    python tools/train_aigen_probe.py download     (images into data/raw/aigen/, once)
    python tools/train_aigen_probe.py features     (CLIP features, about 1 s per image on a laptop CPU)
    python tools/train_aigen_probe.py ccmad        (the original CC-MAD's score for the same images)
    python tools/train_aigen_probe.py train        (CC-MAD + probe, evaluation -> forensics_engine/ccmad/aigen_probe.pkl)

Data:
  generated  Rapidata/700k_Human_Preference_Dataset_FLUX_SD3_MJ_DALLE3 (Hugging Face): DALL-E 3, Flux, Midjourney, SD3
  real       nlphuji/flickr30k (Hugging Face) photos, and our Wikimedia Commons photos of places in Pakistan
             (data/raw/landmark_photos, downloaded by tools/build_landmark_index.py)
Every image is resized to a random size and re-saved as JPEG at a random quality before the features are taken, so
the probe cannot learn the image size or compression of one source instead of the look of generated images.
The test sets it never trains on: one generator left out at a time, and the project's own Test Photos
(51 real photos of Pakistan and the AI-generated images in "Test Photos/AI + Compression").
"""
import glob
import io
import json
import os
import random
import sys
import time

import numpy as np
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RAW = os.path.join(ROOT, "data", "raw", "aigen")
FEATS = os.path.join(RAW, "features.npz")
OUT = os.path.join(ROOT, "forensics_engine", "ccmad", "aigen_probe.pkl")
API = "https://datasets-server.huggingface.co/rows"
HEAD = {"User-Agent": "PAKGEO-FYP-aigen-probe/1.0 (final year project, UIT University Karachi)"}
PER_GENERATOR = 400
N_FLICKR = 1200
N_WIKI = 1200
SEED = 0


def rows(dataset, config, split, offset, length=100):
    for attempt in range(5):
        try:
            r = requests.get(API, params={"dataset": dataset, "config": config, "split": split, "offset": offset,
                                          "length": length}, headers=HEAD, timeout=60)
            if r.status_code == 200:
                return r.json()["rows"]
        except Exception:
            pass
        time.sleep(5 * (attempt + 1))
    return []


def save(url, path):
    if os.path.isfile(path):
        return True
    for attempt in range(4):
        try:
            r = requests.get(url, headers=HEAD, timeout=60)
            if r.status_code == 200:
                from PIL import Image
                Image.open(io.BytesIO(r.content)).convert("RGB").save(path, "PNG")
                return True
        except Exception:
            pass
        time.sleep(3 * (attempt + 1))
    return False


def download():
    os.makedirs(os.path.join(RAW, "fake"), exist_ok=True)
    os.makedirs(os.path.join(RAW, "real"), exist_ok=True)
    ds = "Rapidata/700k_Human_Preference_Dataset_FLUX_SD3_MJ_DALLE3"
    # the dataset is split into parts: train_0001 pairs DALL-E 3 with Flux, train_0020 Midjourney with Stable Diffusion
    counts = {g: len(glob.glob(os.path.join(RAW, "fake", f"{g.replace('_', '-')}_*.png")))
              for g in ("dalle-3", "flux", "mj", "stable_diffusion")}
    for split, wanted in (("train_0001", ("dalle-3", "flux")), ("train_0020", ("mj", "stable_diffusion"))):
        offset = 0
        while min(counts[g] for g in wanted) < PER_GENERATOR and offset < 25000:
            got = rows(ds, "default", split, offset)
            if not got:
                break
            for r in got:
                row = r["row"]
                for k in ("1", "2"):
                    g = row[f"model{k}"]
                    if g not in wanted or counts[g] >= PER_GENERATOR:
                        continue
                    name = f"{g.replace('_', '-')}_{split}_{r['row_idx']}_{k}.png"
                    if save(row[f"image{k}"]["src"], os.path.join(RAW, "fake", name)):
                        counts[g] += 1
            offset += 100
            print(f"  generated: {counts} ({split} offset {offset})", flush=True)
    n = 0
    offset = 0
    while n < N_FLICKR:
        for r in rows("nlphuji/flickr30k", "TEST", "test", offset):
            if save(r["row"]["image"]["src"], os.path.join(RAW, "real", f"flickr_{r['row_idx']}.png")):
                n += 1
        offset += 100
        print(f"  flickr: {n}", flush=True)
    print("download done", counts, "flickr", n)


def augment(img, rng):
    """Random resize (short side 224-640) and random JPEG quality (65-95), applied to real and generated alike."""
    from PIL import Image
    s = rng.randint(224, 640) / min(img.size)
    img = img.resize((max(1, int(img.width * s)), max(1, int(img.height * s))), Image.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=rng.randint(65, 95))
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def clip_features(paths, augment_images=True, batch=16):
    import torch
    from forensics_engine.ccmad.ccmad_module import get_branch_c_backbone
    from PIL import Image
    processor, model, _, device = get_branch_c_backbone()
    rng = random.Random(SEED)
    out = []
    t0 = time.time()
    for i in range(0, len(paths), batch):
        ims = []
        for p in paths[i:i + batch]:
            im = Image.open(p).convert("RGB")
            ims.append(augment(im, rng) if augment_images else im)
        with torch.no_grad():
            h = model(pixel_values=processor(images=ims, return_tensors="pt")["pixel_values"].to(device))
            f = torch.nn.functional.normalize(h.pooler_output, dim=-1)
        out.append(f.cpu().numpy().astype(np.float32))
        if (i // batch) % 20 == 0:
            print(f"  features {i + len(ims)}/{len(paths)} ({time.time() - t0:.0f}s)", flush=True)
    return np.concatenate(out)


NEWER = (("bitmind/nano-banana", "default", "train", "image", "nano-banana", 400),    # Gemini 2.5 Flash Image, MIT
         # images generated from the captions of real web photos (CC BY 4.0): everyday content, like real photos, so the
         # probe has to learn how generated pixels look rather than what generated images usually show
         ("elsaEU/ELSA1M_track1", "default", "train", "image", "elsa", 400))


def extend():
    """Adds a newer generator (Google's Gemini image model, "Nano Banana") to the training data: downloads the images,
    then takes the CLIP feature and the original CC-MAD's probability of the same augmented image in one pass and
    appends both to features.npz and ccmad_scores.npz."""
    import cv2
    import torch
    from PIL import Image

    from forensics_engine.ccmad.ccmad_module import get_branch_c_backbone, run_ccmad
    for ds, cfg, split, field, group, n in NEWER:
        have = len(glob.glob(os.path.join(RAW, "fake", f"{group}_*.png")))
        offset = 0
        while have < n and offset < 20000:
            got = rows(ds, cfg, split, offset)
            if not got:
                break
            for r in got:
                if have >= n:
                    break
                if str(r["row"].get("nsfw", "False")).lower() not in ("false", "0", "none"):
                    continue
                if save(r["row"][field]["src"], os.path.join(RAW, "fake", f"{group}_{r['row_idx']}.png")):
                    have += 1
            offset += 100
            print(f"  {group}: {have}", flush=True)
    d = dict(np.load(FEATS))
    cs = dict(np.load(os.path.join(RAW, "ccmad_scores.npz")))
    done = set(map(str, d["path"]))
    new = [p for g in NEWER for p in sorted(glob.glob(os.path.join(RAW, "fake", f"{g[4]}_*.png"))) if p not in done]
    processor, model, _, device = get_branch_c_backbone()
    rng = random.Random(SEED + 7)
    feats, scores = [], []
    t0 = time.time()
    for k, p in enumerate(new):
        im = augment(Image.open(p).convert("RGB"), rng)
        with torch.no_grad():
            h = model(pixel_values=processor(images=[im], return_tensors="pt")["pixel_values"].to(device))
            feats.append(torch.nn.functional.normalize(h.pooler_output, dim=-1).cpu().numpy()[0].astype(np.float32))
        scores.append(run_ccmad(cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR))["aigi_probability"])
        if k % 50 == 0:
            print(f"  new images {k}/{len(new)} ({time.time() - t0:.0f}s)", flush=True)
    if new:
        d["X"] = np.concatenate([d["X"], np.array(feats)])
        d["y"] = np.concatenate([d["y"], np.ones(len(new), dtype=d["y"].dtype)])
        d["group"] = np.concatenate([d["group"], np.array([os.path.basename(p).split("_")[0] for p in new])])
        d["path"] = np.concatenate([d["path"], np.array(new)])
        np.savez(FEATS, **d)
        cs["train"] = np.concatenate([cs["train"], np.array(scores)])
        np.savez(os.path.join(RAW, "ccmad_scores.npz"), **cs)
    print("added", len(new), "images")


def features():
    fake = sorted(glob.glob(os.path.join(RAW, "fake", "*.png")))
    flickr = sorted(glob.glob(os.path.join(RAW, "real", "flickr_*.png")))
    wiki = sorted(glob.glob(os.path.join(ROOT, "data", "raw", "landmark_photos", "*.jpg")))
    random.Random(SEED).shuffle(wiki)
    wiki = wiki[:N_WIKI]
    paths = fake + flickr + wiki
    groups = [os.path.basename(p).split("_")[0] for p in fake] + ["flickr"] * len(flickr) + ["wikimedia"] * len(wiki)
    labels = [1] * len(fake) + [0] * (len(flickr) + len(wiki))
    X = clip_features(paths)
    np.savez(FEATS, X=X, y=np.array(labels), group=np.array(groups), path=np.array(paths))
    print("saved", FEATS, X.shape)


def test_photo_paths():
    """The project's Test Photos (51 real photos of Pakistan + the AI-generated images), re-saved as PNG for PIL."""
    import cv2
    from PIL import Image
    real = [f for root in ("Test Photos", "Test Photos (poor results, not for demo)")
            for d in ("Balochistan", "Islamabad", "Kashmir", "kpk", "Punjab", "Sindh") for f in glob.glob(os.path.join(ROOT, root, d, "*"))]
    ai = glob.glob(os.path.join(ROOT, "Test Photos", "AI + Compression", "*"))
    out = []
    for f in real + ai:
        p = os.path.join(RAW, "testphotos", os.path.basename(f) + ".png")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        if not os.path.isfile(p):
            img = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                Image.open(f).convert("RGB").save(p)
            else:
                cv2.imwrite(p, img)
        out.append(p)
    return out, np.array([0] * len(real) + [1] * len(ai))


def ccmad_scores():
    """The original CC-MAD's probability for every training image, on exactly the same augmented images the CLIP
    features were taken from (same random sequence and order), and for the Test Photos."""
    import cv2
    from PIL import Image

    from forensics_engine.ccmad.ccmad_module import run_ccmad
    d = np.load(FEATS)
    rng = random.Random(SEED)
    t0 = time.time()
    scores = []
    for k, p in enumerate(d["path"]):
        im = augment(Image.open(str(p)).convert("RGB"), rng)
        scores.append(run_ccmad(cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR))["aigi_probability"])
        if k % 200 == 0:
            print(f"  CC-MAD {k}/{len(d['path'])} ({time.time() - t0:.0f}s)", flush=True)
    paths, yt = test_photo_paths()
    test_scores = [run_ccmad(cv2.imread(p))["aigi_probability"] for p in paths]
    Xt = clip_features(paths, augment_images=False)
    np.savez(os.path.join(RAW, "ccmad_scores.npz"), train=np.array(scores), test=np.array(test_scores), Xt=Xt, yt=yt)
    print("saved CC-MAD scores")


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))[:, None]


GENERATED_TEST = {"6556f888-b161-440b-9716-7dc5bce78ae3", "7"}   # the fully AI-generated images among the Test Photos


def train():
    """Compares CC-MAD alone (original), the new CLIP probe alone and CC-MAD + probe (the probe as an extra branch whose
    combiner also takes CC-MAD's own probability), leaving one generator out at a time, then on the Test Photos."""
    import pickle

    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    d = np.load(FEATS)
    X, y, g = d["X"], d["y"], d["group"]
    cs = np.load(os.path.join(RAW, "ccmad_scores.npz"))
    C, Ct, Xt, yt = cs["train"], cs["test"], cs["Xt"], cs["yt"]
    # "Test Photos/AI + Compression" also holds spliced photos, an AI-edited real photo and a screenshot; only the fully
    # generated images count here (the others are for ELA / EDIT-LOC)
    paths, _ = test_photo_paths()
    keep = np.array([y == 0 or os.path.basename(p).split(".")[0] in GENERATED_TEST for p, y in zip(paths, yt)])
    Ct, Xt, yt = Ct[keep], Xt[keep], yt[keep]
    XC, XCt = np.hstack([X, _logit(C)]), np.hstack([Xt, _logit(Ct)])
    rng = np.random.default_rng(SEED)
    real_idx = np.where(y == 0)[0]
    real_test = set(rng.choice(real_idx, len(real_idx) // 5, replace=False).tolist())
    lr = lambda: LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced")
    versions = ("CC-MAD alone (original)", "CLIP probe alone", "CC-MAD + CLIP probe")
    results = {v: {} for v in versions}
    print("leave one generator out (trained on the other generators and 80% of the real photos):")
    for held in sorted(set(g[y == 1])):
        tr = np.array([i for i in range(len(y)) if (y[i] == 0 and i not in real_test) or (y[i] == 1 and g[i] != held)])
        te = np.array(sorted(real_test) + np.where(g == held)[0].tolist())
        scores = {versions[0]: C[te],
                  versions[1]: lr().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1],
                  versions[2]: lr().fit(XC[tr], y[tr]).predict_proba(XC[te])[:, 1]}
        for v, p in scores.items():
            results[v][held] = {"auc": float(roc_auc_score(y[te], p)), "accuracy": float(np.mean((p >= 0.5) == y[te])),
                                "generated_caught": float(np.mean(p[y[te] == 1] >= 0.5)),
                                "real_kept": float(np.mean(p[y[te] == 0] < 0.5))}
        print("  held out " + held + ": " + " | ".join(f"{v} AUC {results[v][held]['auc']:.3f} acc {results[v][held]['accuracy']:.3f}"
                                                         for v in versions), flush=True)
    final = lr().fit(XC, y)
    probe_only = lr().fit(X, y)
    test = {versions[0]: Ct, versions[1]: probe_only.predict_proba(Xt)[:, 1], versions[2]: final.predict_proba(XCt)[:, 1]}
    results["test_photos"] = {}
    for v, p in test.items():
        results["test_photos"][v] = {"real_photos": int((yt == 0).sum()), "real_flagged": int((p[yt == 0] >= 0.5).sum()),
                                     "ai_images": int((yt == 1).sum()), "ai_caught": int((p[yt == 1] >= 0.5).sum()),
                                     "ai_probabilities": [round(float(q), 2) for q in p[yt == 1]]}
        print(f"  Test Photos, {v}: real flagged {results['test_photos'][v]['real_flagged']}/{(yt == 0).sum()}, "
              f"AI caught {results['test_photos'][v]['ai_caught']}/{(yt == 1).sum()}", flush=True)
    with open(OUT, "wb") as f:
        pickle.dump({"clf": final, "inputs": "CLIP ViT-L/14 pooler_output (L2-normalised) + logit of CC-MAD's probability",
                     "results": results}, f)
    with open(OUT.replace(".pkl", "_results.json"), "w") as f:
        json.dump(results, f, indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    {"download": download, "features": features, "ccmad": ccmad_scores, "extend": extend, "train": train}[sys.argv[1]]()
