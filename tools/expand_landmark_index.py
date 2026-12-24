"""Extension of tools/build_landmark_index.py: more reference photos for the landmarks of the big cities.

The original index has one photo for most places (Empress Market, Frere Hall: 1 each), because only the main image
and, for famous places, the photos of the Wikipedia article were fetched, and that step stopped when Wikimedia
rate-limited it. Here each point landmark within reach of Karachi, Islamabad/Rawalpindi, Lahore, Faisalabad and
Multan gets photos from its Wikimedia Commons category.

Every Commons photo is assigned by a hash of its file name: about 1 in 5 (at most 3 per place) is held out as a TEST
photo and never enters the index, the rest (at most 12 per place) are added to the index. The original index is not
changed; the extended one is written to data/landmark_v2/landmark_index/.

    python tools/expand_landmark_index.py fetch    list Commons category photos and download thumbnails (resumable)
    python tools/expand_landmark_index.py embed    CLIP-embed the new index photos and the test photos
"""
import hashlib
import json
import os
import re
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import build_landmark_index as base  # noqa: E402  (same thumbnail URLs, cache folder and file-name filter)
from pakgeo.pipeline3.landmark_recognition import is_point_place, _km  # noqa: E402

base.HEAD = {"User-Agent": "PAKGEO-landmark-index/1.1 (student research project; python-requests)"}
base._session.headers.update(base.HEAD)
COMMONS = "https://commons.wikimedia.org/w/api.php"
SPARQL = "https://query.wikidata.org/sparql"
LISTING = os.path.join(base.CACHE, "_extra_items.json")
OUT_DIR = os.path.join(ROOT, "data", "landmark_v2", "landmark_index")
TEST_DIR = os.path.join(ROOT, "data", "eval", "landmark_test")
CITIES = {"Karachi": (24.86, 67.03, 25), "Islamabad/Rawalpindi": (33.65, 73.05, 25), "Lahore": (31.55, 74.34, 25),
          "Faisalabad": (31.42, 73.08, 15), "Multan": (30.20, 71.47, 15)}
MAX_INDEX, MAX_TEST = 12, 3


def is_test(title):
    return int(hashlib.md5(title.encode("utf-8")).hexdigest(), 16) % 5 == 0


def city_of(it):
    for c, (la, lo, r) in CITIES.items():
        if _km(la, lo, it["lat"], it["lon"]) <= r:
            return c
    return None


def commons_categories(qids):
    """Wikidata P373 (Commons category) for each item."""
    import requests
    out = {}
    for i in range(0, len(qids), 150):
        vals = " ".join(f"wd:{q}" for q in qids[i:i + 150])
        q = f"SELECT ?item ?cat WHERE {{ VALUES ?item {{ {vals} }} ?item wdt:P373 ?cat. }}"
        r = requests.get(SPARQL, params={"query": q, "format": "json"}, headers=base.HEAD, timeout=120)
        r.raise_for_status()
        for b in r.json()["results"]["bindings"]:
            out[b["item"]["value"].rsplit("/", 1)[1]] = b["cat"]["value"]
        time.sleep(2)
    return out


def category_files(cat):
    """JPEG files directly in the Commons category (no subcategories), None when rate-limited."""
    import requests
    for attempt in range(4):
        try:
            time.sleep(base.GAP_S)
            r = requests.get(COMMONS, params={"action": "query", "list": "categorymembers", "cmtitle": f"Category:{cat}",
                                              "cmtype": "file", "cmlimit": 100, "format": "json", "maxlag": 5},
                             headers=base.HEAD, timeout=40)
            if r.status_code == 200:
                return [m["title"].split(":", 1)[1] for m in r.json().get("query", {}).get("categorymembers", [])
                        if m["title"].lower().endswith((".jpg", ".jpeg")) and not base.BAD_TITLE.search(m["title"])]
        except Exception:
            pass
        time.sleep(15 * (attempt + 1))
    return None


def fetch():
    os.makedirs(base.CACHE, exist_ok=True)
    t0 = time.time()
    if os.path.isfile(LISTING):
        extra = json.load(open(LISTING, encoding="utf-8"))
    else:
        items = json.load(open(os.path.join(base.CACHE, "_items.json"), encoding="utf-8"))
        sel = [it for it in items if is_point_place("; ".join(it["types"])) and city_of(it)]
        cats = commons_categories([it["qid"] for it in sel])
        extra = [{"qid": it["qid"], "label": it["label"], "city": city_of(it), "cat": cats.get(it["qid"]),
                  "original": it["images"], "index": None, "test": None} for it in sel]
        json.dump(extra, open(LISTING, "w", encoding="utf-8"))
        print(f"{len(extra)} landmarks, {sum(1 for e in extra if e['cat'])} with a Commons category", flush=True)
    for k, e in enumerate(extra):
        if e["index"] is not None or not e["cat"]:
            continue
        files = category_files(e["cat"])
        if files is None:
            print("  Commons API rate-limiting; stopping the listing here (re-run to resume)", flush=True)
            break
        files = sorted(set(files) - set(e["original"]), key=lambda t: hashlib.md5(t.encode("utf-8")).hexdigest())
        e["test"] = [t for t in files if is_test(t)][:MAX_TEST]
        e["index"] = [t for t in files if not is_test(t)][:MAX_INDEX]
        if k % 20 == 0:
            json.dump(extra, open(LISTING, "w", encoding="utf-8"))
            print(f"  listed {k + 1}/{len(extra)} ({time.time() - t0:.0f}s)", flush=True)
    json.dump(extra, open(LISTING, "w", encoding="utf-8"))
    todo = [t for e in extra for t in (e["index"] or []) + (e["test"] or [])]
    print(f"{len(todo)} photos listed ({sum(len(e['test'] or []) for e in extra)} held out for testing)", flush=True)
    got = base.download_all(todo, t0)
    have = sum(os.path.isfile(base.cache_path(t)) for t in todo)
    print(f"FETCH DONE: {have}/{len(todo)} photos on disk ({time.time() - t0:.0f}s)", flush=True)


def embed_files(paths, model, proc):
    import torch
    from PIL import Image
    feats, ok = [], []
    for i in range(0, len(paths), 16):
        imgs, keep = [], []
        for p in paths[i:i + 16]:
            try:
                imgs.append(Image.open(p).convert("RGB")); keep.append(p)
            except Exception:
                pass
        if not imgs:
            continue
        with torch.no_grad():
            f = model.get_image_features(**proc(images=imgs, return_tensors="pt"))
            f = f if torch.is_tensor(f) else f.pooler_output
            feats.append(torch.nn.functional.normalize(f, dim=-1).numpy().astype(np.float16))
        ok += keep
        if i % 320 == 0:
            print(f"  embedded {i + len(imgs)}/{len(paths)}", flush=True)
    return (np.concatenate(feats) if feats else np.zeros((0, 768), np.float16)), ok


def embed():
    import shutil
    import pandas as pd
    import torch
    from transformers import CLIPModel, CLIPProcessor
    torch.set_num_threads(4)
    extra = json.load(open(LISTING, encoding="utf-8"))
    model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
    src = os.path.join(ROOT, "data", "landmark_index")
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(TEST_DIR, exist_ok=True)

    new_rows = [(e["qid"], t) for e in extra for t in (e["index"] or []) if os.path.isfile(base.cache_path(t))]
    emb, ok = embed_files([base.cache_path(t) for _, t in new_rows], model, proc)
    by_path = {base.cache_path(t): (q, t) for q, t in new_rows}
    rows = [by_path[p] for p in ok]
    old_emb = np.load(os.path.join(src, "landmark_photo_embeddings.npy"))
    old_rows = pd.read_parquet(os.path.join(src, "landmark_photos.parquet"))
    np.save(os.path.join(OUT_DIR, "landmark_photo_embeddings.npy"), np.concatenate([old_emb, emb]))
    pd.concat([old_rows, pd.DataFrame(rows, columns=["qid", "file"])], ignore_index=True).to_parquet(
        os.path.join(OUT_DIR, "landmark_photos.parquet"), index=False)
    for f in ("landmark_items.parquet", "landmark_text_embeddings.npy"):
        shutil.copy(os.path.join(src, f), os.path.join(OUT_DIR, f))
    with open(os.path.join(OUT_DIR, "CREDITS.txt"), "w", encoding="utf-8") as f:
        f.write(open(os.path.join(src, "CREDITS.txt"), encoding="utf-8").read())
        f.write("Extra views (tools/expand_landmark_index.py): photos of each landmark's Wikimedia Commons category.\n")
    print(f"index v2: {old_emb.shape[0]} + {emb.shape[0]} photos -> {OUT_DIR}", flush=True)

    test_rows = [(e["qid"], e["label"], e["city"], t) for e in extra for t in (e["test"] or [])
                 if os.path.isfile(base.cache_path(t))]
    temb, tok = embed_files([base.cache_path(r[3]) for r in test_rows], model, proc)
    by_path = {base.cache_path(r[3]): r for r in test_rows}
    np.save(os.path.join(TEST_DIR, "test_embeddings.npy"), temb)
    pd.DataFrame([by_path[p] for p in tok], columns=["qid", "label", "city", "file"]).to_parquet(
        os.path.join(TEST_DIR, "test_photos.parquet"), index=False)
    print(f"EMBED DONE: {len(tok)} held-out test photos -> {TEST_DIR}", flush=True)


if __name__ == "__main__":
    {"fetch": fetch, "embed": embed}[sys.argv[1]]()
