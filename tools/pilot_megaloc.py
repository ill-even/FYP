"""Pilot: does a visual place recognition model (MegaLoc, Berton & Masone 2025) find the same street better than the
GeoCLIP encoder the street index uses now?

The 13,210 city photos of tools/extend_street_index.py (Karachi, Lahore, Islamabad/Rawalpindi, Faisalabad; one per
~150 m cell, 256x192 Mapillary thumbnails) are both the database and the queries. For each query, every database photo
from the same Mapillary sequence (the same drive) is hidden, so a match has to come from a different drive past the
same place. Small thumbnails handicap MegaLoc (it is evaluated at 322x322 from full photos), so this is conservative.

    python tools/pilot_megaloc.py embed     MegaLoc descriptors on CPU (4 threads, idle priority, resumable)
    python tools/pilot_megaloc.py eval      GeoCLIP vs MegaLoc -> data/eval/pilot_megaloc_results.json
"""
import ctypes
import glob
import json
import os
import sys
import time

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "4")
if os.name == "nt":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)   # idle

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw", "street_city")
LISTING = os.path.join(RAW, "_listing.jsonl")
GEO_DIR = os.path.join(RAW, "_emb")
ML_DIR = os.path.join(RAW, "_megaloc")
OUT = os.path.join(ROOT, "data", "eval", "pilot_megaloc_results.json")
CHUNK = 500
N_QUERIES = 1000
SEED = 0


def _records():
    recs = [json.loads(l) for l in open(LISTING, encoding="utf-8")]
    return [r for r in recs if os.path.isfile(os.path.join(RAW, f"{r['id']}.jpg"))]


def embed():
    import torch
    import torchvision.transforms as tfm
    from PIL import Image
    torch.set_num_threads(4)
    model = torch.hub.load("gmberton/MegaLoc", "get_trained_model", trust_repo=True).eval()
    tf = tfm.Compose([tfm.ToTensor(), tfm.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                      tfm.Resize(size=[322, 322], antialias=True)])       # the authors' evaluation preprocessing
    recs = _records()
    os.makedirs(ML_DIR, exist_ok=True)
    t0, done = time.time(), 0
    for c0 in range(0, len(recs), CHUNK):
        out = os.path.join(ML_DIR, f"ml_{c0 // CHUNK:03d}.npz")
        if os.path.isfile(out):
            continue
        part, feats, ids = recs[c0:c0 + CHUNK], [], []
        for b in range(0, len(part), 16):
            xs = []
            for r in part[b:b + 16]:
                try:
                    with Image.open(os.path.join(RAW, f"{r['id']}.jpg")) as im:
                        xs.append(tf(im.convert("RGB")))
                    ids.append(r["id"])
                except Exception:
                    pass
            if xs:
                with torch.inference_mode():
                    feats.append(model(torch.stack(xs)).numpy().astype(np.float16))
        np.savez(out, emb=np.concatenate(feats), ids=np.array(ids))
        done += len(part)
        print(f"chunk {c0 // CHUNK + 1}/{(len(recs) + CHUNK - 1) // CHUNK}  {done} photos  {time.time() - t0:.0f}s",
              flush=True)


def _load(d, pattern):
    embs, ids = [], []
    for f in sorted(glob.glob(os.path.join(d, pattern))):
        z = np.load(f)
        embs.append(z["emb"].astype(np.float32))
        ids += list(z["ids"])
    return np.concatenate(embs), ids


def _hav(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def evaluate():
    recs = {r["id"]: r for r in _records()}
    geo_e, geo_ids = _load(GEO_DIR, "emb_*.npz")
    ml_e, ml_ids = _load(ML_DIR, "ml_*.npz")
    common = sorted(set(geo_ids) & set(ml_ids))
    gi = {k: i for i, k in enumerate(geo_ids)}
    mi = {k: i for i, k in enumerate(ml_ids)}
    G = geo_e[[gi[k] for k in common]]
    M = ml_e[[mi[k] for k in common]]
    G /= np.linalg.norm(G, axis=1, keepdims=True)
    M /= np.linalg.norm(M, axis=1, keepdims=True)
    lat = np.array([recs[k]["lat"] for k in common])
    lon = np.array([recs[k]["lon"] for k in common])
    seq = np.array([recs[k]["sequence"] for k in common])
    city = np.array([recs[k]["city"] for k in common])
    rng = np.random.default_rng(SEED)
    q = rng.choice(len(common), size=min(N_QUERIES, len(common)), replace=False)
    rows = []
    for i in q:
        hide = seq == seq[i]
        d_all = _hav(lat[i], lon[i], lat, lon)
        answerable = bool(((d_all <= 0.1) & ~hide).any())       # another drive passed within 100 m
        row = {"id": common[i], "city": str(city[i]), "answerable_100m": answerable}
        for name, E in (("geoclip", G), ("megaloc", M)):
            s = E @ E[i]
            s[hide] = -9
            top = np.argsort(-s)[:5]
            j = int(top[0])
            row[name + "_km"] = float(d_all[j])
            row[name + "_sim"] = float(s[j])
            row[name + "_support"] = int(sum(_hav(lat[j], lon[j], lat[k], lon[k]) <= 0.25 for k in top[1:]))
        rows.append(row)

    def summ(rs):
        out = {"n": len(rs)}
        for name in ("geoclip", "megaloc"):
            km = np.array([r[name + "_km"] for r in rs])
            out[name] = {"median_km": round(float(np.median(km)), 2) if len(km) else None,
                         **{f"within_{int(t * 1000)}m": round(100 * float((km <= t).mean()), 1) if len(km) else None
                            for t in (0.1, 0.25, 1.0, 5.0)}}
        return out

    res = {"setup": {"database": len(common), "queries": len(rows), "same_drive_hidden": True,
                     "image_size": "256x192 thumbnails", "seed": SEED},
           "all": summ(rows), "answerable_100m": summ([r for r in rows if r["answerable_100m"]]),
           "by_city": {c: summ([r for r in rows if r["city"] == c]) for c in sorted(set(city[q]))}}
    # calibration: a pin is only worth showing above a similarity where most such matches were right
    calib = {}
    for name in ("geoclip", "megaloc"):
        sims = np.array([r[name + "_sim"] for r in rows])
        km = np.array([r[name + "_km"] for r in rows])
        sup = np.array([r[name + "_support"] for r in rows])
        tab = []
        for t in np.round(np.quantile(sims, [0.0, 0.25, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]), 3):
            for need in (0, 1):
                sel = (sims >= t) & (sup >= need)
                if sel.sum() >= 10:
                    tab.append({"sim_min": float(t), "support_min": need, "share_of_photos": round(100 * float(sel.mean()), 1),
                                "right_250m": round(100 * float((km[sel] <= 0.25).mean()), 1),
                                "right_1km": round(100 * float((km[sel] <= 1.0).mean()), 1)})
        calib[name] = tab
    res["calibration"] = calib
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({**res, "rows": rows}, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"embed": embed, "eval": evaluate}[sys.argv[1]]()
