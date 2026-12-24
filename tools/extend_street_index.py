"""Extension of the street-photo index (notebooks/03_street_retrieval_index.ipynb) with the city centres it missed.

The original index has 155k photos but under 1% of what Mapillary holds in the big city centres (a 2x2 km box in
Karachi Saddar: 1,847 on Mapillary, 9 in the index), because it was sampled across the whole country. Here every city
is split into ~1 km tiles, every Mapillary photo in it is listed, and one photo is kept per ~150 m cell.

    MLY_TOKEN=... python tools/extend_street_index.py list       list photos per tile (resumable)
    MLY_TOKEN=... python tools/extend_street_index.py download   fetch the 256 px thumbnails (resumable)
    python tools/extend_street_index.py embed                    GeoCLIP image encoder, as in the notebook (resumable)
    python tools/extend_street_index.py merge                    original + new -> data/street_v2/street_index/

The token is only read from the MLY_TOKEN environment variable and is never written to disk. Photos of the
geolocation test set are left out of the new index. The original data/street_index/ is not changed.
"""
import glob
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RAW = os.path.join(ROOT, "data", "raw", "street_city")
LISTING = os.path.join(RAW, "_listing.jsonl")
TILES_DONE = os.path.join(RAW, "_tiles_done.txt")
EMB_DIR = os.path.join(RAW, "_emb")
OUT = os.path.join(ROOT, "data", "street_v2", "street_index")
TILE = 0.01           # degrees (~1.1 km)
CELL = 0.0015         # one photo kept per cell (~150 m)
CITIES = {  # name: (lat_min, lat_max, lon_min, lon_max, province)
    "Karachi": (24.78, 25.05, 66.95, 67.25, "Sindh"),
    "Lahore": (31.40, 31.65, 74.20, 74.45, "Punjab"),
    "Islamabad/Rawalpindi": (33.52, 33.76, 72.95, 73.20, None),
    "Faisalabad": (31.36, 31.48, 73.02, 73.16, "Punjab"),
    "Multan": (30.15, 30.25, 71.40, 71.55, "Punjab"),
}


def tiles():
    for city, (a, b, c, d, prov) in CITIES.items():
        for la in np.arange(a, b, TILE):
            for lo in np.arange(c, d, TILE):
                yield city, prov, round(float(la), 4), round(float(lo), 4)


def test_ids():
    import csv
    ids = set()
    for s in ("mapillary",):
        with open(os.path.join(ROOT, "data", "eval", s, "meta.csv"), encoding="utf-8") as f:
            ids |= {r["file"].replace("mly_", "").rsplit(".", 1)[0] for r in csv.DictReader(f)}
    return ids


def list_photos():
    import requests
    token = os.environ["MLY_TOKEN"]
    os.makedirs(RAW, exist_ok=True)
    done = set(open(TILES_DONE).read().split()) if os.path.isfile(TILES_DONE) else set()
    seen_cells = set()
    if os.path.isfile(LISTING):
        for l in open(LISTING, encoding="utf-8"):
            r = json.loads(l)
            seen_cells.add((round(r["lat"] / CELL), round(r["lon"] / CELL)))
    skip = test_ids()
    all_tiles = list(tiles())
    t0 = time.time()
    pending = [t for t in all_tiles if f"{t[2]},{t[3]}" not in done]

    def get_tile(t):
        _, _, la, lo = t
        for attempt in range(5):
            try:
                r = requests.get("https://graph.mapillary.com/images", params={
                    "access_token": token, "bbox": f"{lo},{la},{lo + TILE},{la + TILE}", "limit": 2000,
                    "fields": "id,geometry,thumb_256_url,is_pano,sequence,captured_at"}, timeout=60)
                if r.status_code == 200:
                    return r.json().get("data", [])
            except Exception:
                pass
            time.sleep(5 * (attempt + 1))
        return None

    print(f"{len(pending)} tiles to list", flush=True)
    with open(LISTING, "a", encoding="utf-8") as out, open(TILES_DONE, "a") as td, ThreadPoolExecutor(6) as ex:
        for k, ((city, prov, la, lo), data) in enumerate(zip(pending, ex.map(get_tile, pending))):
            key = f"{la},{lo}"
            if data is None:
                print(f"  tile {key} failed, will retry on the next run", flush=True)
                continue
            for p in data:
                if p.get("is_pano") or p["id"] in skip or "thumb_256_url" not in p:
                    continue
                lon_, lat_ = p["geometry"]["coordinates"]
                cell = (round(lat_ / CELL), round(lon_ / CELL))
                if cell in seen_cells:
                    continue
                seen_cells.add(cell)
                out.write(json.dumps({"id": p["id"], "lat": lat_, "lon": lon_, "city": city, "province": prov,
                                      "sequence": p.get("sequence"), "captured_at": p.get("captured_at"),
                                      "url": p["thumb_256_url"]}) + "\n")
            out.flush()
            td.write(key + "\n")
            td.flush()
            if k % 100 == 0:
                print(f"  tiles {k + 1}/{len(pending)}, photos kept {len(seen_cells)} ({time.time() - t0:.0f}s)", flush=True)
    print(f"LIST DONE: {len(seen_cells)} photos", flush=True)


def _fetch(rec):
    import requests
    p = os.path.join(RAW, f"{rec['id']}.jpg")
    if os.path.isfile(p):
        return True
    for attempt in range(3):
        try:
            r = requests.get(rec["url"], timeout=40)
            if r.status_code == 200 and len(r.content) > 1000:
                open(p + ".tmp", "wb").write(r.content)
                os.replace(p + ".tmp", p)
                return True
        except Exception:
            pass
        time.sleep(2)
    return False


def download():
    recs = [json.loads(l) for l in open(LISTING, encoding="utf-8")]
    t0 = time.time()
    ok = 0
    with ThreadPoolExecutor(6) as ex:
        for k, res in enumerate(ex.map(_fetch, recs)):
            ok += res
            if k % 2000 == 0:
                print(f"  {k + 1}/{len(recs)} ({ok} ok, {time.time() - t0:.0f}s)", flush=True)
    print(f"DOWNLOAD DONE: {ok}/{len(recs)}", flush=True)


def embed():
    import torch
    from PIL import Image
    from torchvision import transforms
    torch.set_num_threads(4)
    from pakgeo.pipeline3.geoclip_locator import _model
    enc = _model().image_encoder.eval()
    tf = transforms.Compose([transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
                             transforms.ToTensor(),
                             transforms.Normalize([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711])])
    recs = [json.loads(l) for l in open(LISTING, encoding="utf-8")]
    recs = [r for r in recs if os.path.isfile(os.path.join(RAW, f"{r['id']}.jpg"))]
    os.makedirs(EMB_DIR, exist_ok=True)
    chunk, t0 = 2000, time.time()
    for c0 in range(0, len(recs), chunk):
        out = os.path.join(EMB_DIR, f"emb_{c0 // chunk:03d}.npz")
        if os.path.isfile(out):
            continue
        part = recs[c0:c0 + chunk]
        feats, ids = [], []
        for b in range(0, len(part), 32):
            xs = []
            for r in part[b:b + 32]:
                try:
                    with Image.open(os.path.join(RAW, f"{r['id']}.jpg")) as im:
                        xs.append(tf(im.convert("RGB")))
                    ids.append(r["id"])
                except Exception:
                    pass
            if xs:
                with torch.no_grad():
                    f = enc(torch.stack(xs))
                feats.append(torch.nn.functional.normalize(f.float(), dim=1).numpy().astype(np.float16))
        np.savez(out + ".tmp.npz", emb=np.concatenate(feats), ids=np.array(ids))
        os.replace(out + ".tmp.npz", out)
        print(f"  embedded {min(c0 + chunk, len(recs))}/{len(recs)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    print("EMBED DONE", flush=True)


def merge():
    import pandas as pd
    recs = {r["id"]: r for r in map(json.loads, open(LISTING, encoding="utf-8"))}
    embs, rows = [], []
    for f in sorted(glob.glob(os.path.join(EMB_DIR, "emb_*.npz"))):
        z = np.load(f)
        embs.append(z["emb"])
        for i in z["ids"]:
            r = recs[str(i)]
            rows.append({"id": str(r["id"]), "lat": r["lat"], "lon": r["lon"], "province": r["province"] or
                         ("Islamabad Capital Territory" if r["lat"] > 33.64 and r["lon"] > 72.98 else "Punjab"),
                         "source": "mapillary_city"})
    src = os.path.join(ROOT, "data", "street_index")
    old_e = np.load(os.path.join(src, "street_embeddings.npy"))
    old_m = pd.read_parquet(os.path.join(src, "street_meta.parquet"))
    new_m = pd.DataFrame(rows)
    new_m = new_m[~new_m["id"].isin(set(old_m["id"]))]
    keep = np.isin([r["id"] for r in rows], new_m["id"].to_numpy())
    new_e = np.concatenate(embs)[keep]
    os.makedirs(OUT, exist_ok=True)
    np.save(os.path.join(OUT, "street_embeddings.npy"), np.concatenate([old_e, new_e]))
    pd.concat([old_m, new_m], ignore_index=True).to_parquet(os.path.join(OUT, "street_meta.parquet"), index=False)
    print(f"MERGE DONE: {len(old_m)} + {len(new_m)} photos -> {OUT}", flush=True)
    print(new_m.groupby(new_m["province"]).size().to_dict())


if __name__ == "__main__":
    {"list": list_photos, "download": download, "embed": embed, "merge": merge}[sys.argv[1]]()
