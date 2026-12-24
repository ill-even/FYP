"""More reference photos for city landmarks from Openverse (Flickr CC + Wikimedia), replacing the Commons listing of
tools/expand_landmark_index.py, which cannot run here (commons.wikimedia.org does not resolve on this network).

Each point landmark near Karachi, Islamabad/Rawalpindi, Lahore, Faisalabad and Multan (data/raw/landmark_photos/
_extra_items.json, 295 places) is searched once on Openverse as "<name> <city>". Openverse's text search is loose (a
search for Empress Market also returns street scenes and food), so a result is kept only when every word of the
landmark's name is in its title or tags, and the city or "pakistan" is in its title, tags or description.

Each kept photo is assigned by a hash of its Openverse id: about 1 in 5 (at most 3 per place) is held out as a TEST
photo and never enters the index, the rest (at most 12 per place) are added to it. The original index is not changed;
the extended one is written to data/landmark_v2/landmark_index/. Creator and licence of every photo are kept for the
credits file.

    python tools/expand_landmark_openverse.py fetch   search + download (resumable; anonymous limit 200 searches/day)
    python tools/expand_landmark_openverse.py embed   CLIP-embed index and test photos, write the extended index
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
CACHE = os.path.join(ROOT, "data", "raw", "landmark_photos")
OV_DIR = os.path.join(CACHE, "openverse")
EXTRA = os.path.join(CACHE, "_extra_items.json")
LISTING = os.path.join(CACHE, "_openverse_items.json")
OUT_DIR = os.path.join(ROOT, "data", "landmark_v2", "landmark_index")
TEST_DIR = os.path.join(ROOT, "data", "eval", "landmark_test")
API = "https://api.openverse.org/v1/images/"
HEAD = {"User-Agent": "student-research-script/1.0"}
CITY_ORDER = ["Karachi", "Islamabad/Rawalpindi", "Lahore", "Faisalabad", "Multan"]
CITY_WORDS = {"Karachi": ["karachi"], "Islamabad/Rawalpindi": ["islamabad", "rawalpindi"], "Lahore": ["lahore"],
              "Faisalabad": ["faisalabad", "lyallpur"], "Multan": ["multan"]}
STOP = {"the", "of", "and", "e", "i", "ul", "al", "de", "in", "at", "a"}
MAX_INDEX, MAX_TEST = 12, 3
GAP_S = 3.5                     # anonymous burst limit is 20 requests/min


def words(s):
    return [w for w in re.split(r"[^a-z0-9]+", s.lower()) if w and w not in STOP]


def is_test(ov_id):
    return int(hashlib.md5(ov_id.encode("utf-8")).hexdigest(), 16) % 5 == 0


def _has_phrase(seq, phrase):
    n = len(phrase)
    return any(seq[i:i + n] == phrase for i in range(len(seq) - n + 1))


def matches(r, label, city):
    """The landmark's whole name, as a phrase, in the title or in one tag; the city or Pakistan anywhere."""
    city_w = set(CITY_WORDS[city])
    phrase = words(label.split(",")[0])
    tags = [t.get("name", "") for t in (r.get("tags") or [])]
    if not phrase or not any(_has_phrase(words(s), phrase) for s in [r.get("title") or ""] + tags):
        return False
    every = set(words(" ".join([r.get("title") or "", r.get("description") or ""] + tags)))
    return bool((city_w | {"pakistan"}) & every)


def search(label, city):
    import requests
    q = f"{label} {CITY_WORDS[city][0]}"
    for attempt in range(3):
        r = requests.get(API, params={"q": q, "page_size": 20}, headers=HEAD, timeout=60)
        if r.status_code == 200:
            return r.json().get("results", [])
        if r.status_code == 429:
            return None
        time.sleep(10 * (attempt + 1))
    return []


def download_url(r):
    url = r["url"]
    m = re.match(r"(https://upload\.wikimedia\.org/wikipedia/commons)/(\w/\w\w)/([^/]+)$", url)
    if m:                       # originals can be 8000 px wide; take the standard 500 px thumbnail
        return f"{m.group(1)}/thumb/{m.group(2)}/{m.group(3)}/500px-{m.group(3)}"
    return url


def local_path(ov_id):
    return os.path.join(OV_DIR, f"{ov_id}.jpg")


def download(rec):
    import requests
    from PIL import Image
    import io
    p = local_path(rec["id"])
    if os.path.isfile(p):
        return True
    for attempt in range(3):
        try:
            r = requests.get(rec["download"], headers=HEAD, timeout=40)
            if r.status_code == 200 and len(r.content) > 5000:
                im = Image.open(io.BytesIO(r.content)).convert("RGB")
                im.thumbnail((640, 640))
                im.save(p + ".tmp.jpg", quality=92)
                os.replace(p + ".tmp.jpg", p)
                return True
        except Exception:
            pass
        time.sleep(3)
    return False


def fetch():
    os.makedirs(OV_DIR, exist_ok=True)
    if os.path.isfile(LISTING):
        items = json.load(open(LISTING, encoding="utf-8"))
    else:
        extra = json.load(open(EXTRA, encoding="utf-8"))
        items = [{"qid": e["qid"], "label": e["label"], "city": e["city"],
                  "original": [os.path.basename(t).replace(" ", "_") for t in e["original"]],
                  "searched": False, "index": [], "test": []} for e in extra]
        items.sort(key=lambda e: CITY_ORDER.index(e["city"]))
    t0, n = time.time(), 0
    for e in items:
        if e["searched"]:
            continue
        res = search(e["label"], e["city"])
        if res is None:
            print("  Openverse daily limit reached; re-run tomorrow to continue", flush=True)
            break
        n += 1
        e["raw"] = [{k: r.get(k) for k in ("id", "title", "description", "tags", "url", "width", "source", "creator",
                                         "license", "license_version", "foreign_landing_url")} for r in res]
        kept = []
        for r in res:
            if not matches(r, e["label"], e["city"]) or (r.get("width") or 999) < 300:
                continue
            if os.path.basename(r["url"]) in e["original"]:
                continue        # already in the original index
            kept.append({"id": r["id"], "title": r.get("title"), "source": r.get("source"), "creator": r.get("creator"),
                         "license": f"{r.get('license')} {r.get('license_version') or ''}".strip(),
                         "landing": r.get("foreign_landing_url"), "download": download_url(r)})
        e["test"] = [k for k in kept if is_test(k["id"])][:MAX_TEST]
        e["index"] = [k for k in kept if not is_test(k["id"])][:MAX_INDEX]
        e["searched"] = True
        for rec in e["index"] + e["test"]:
            rec["ok"] = download(rec)
        json.dump(items, open(LISTING, "w", encoding="utf-8"), indent=0)
        if n % 10 == 0:
            done = [x for x in items if x["searched"]]
            print(f"  searched {len(done)}/{len(items)}: {sum(len(x['index']) for x in done)} index + "
                  f"{sum(len(x['test']) for x in done)} test photos ({time.time() - t0:.0f}s)", flush=True)
        time.sleep(GAP_S)
    done = [x for x in items if x["searched"]]
    print(f"FETCH: {len(done)}/{len(items)} landmarks searched, "
          f"{sum(1 for x in done if x['index'])} got at least one new index photo, "
          f"{sum(len(x['index']) for x in done)} index + {sum(len(x['test']) for x in done)} test photos", flush=True)


def retry():
    """Downloads that failed in fetch (upload.wikimedia.org answers bursts with HTTP 429): one at a time, 330 px
    thumbnails (the step the original index used), the original index tool's User-Agent, a pause after every file and a
    long wait on 429. Resumable."""
    import requests
    from PIL import Image
    import io
    head = {"User-Agent": "PAKGEO-FYP-landmark-index/1.0 (final year project, UIT University Karachi)"}
    items = json.load(open(LISTING, encoding="utf-8"))
    todo = [r for e in items for r in e["index"] + e["test"] if not os.path.isfile(local_path(r["id"]))]
    print(f"{len(todo)} photos to retry", flush=True)
    t0, ok, waits = time.time(), 0, 0
    for k, r in enumerate(todo):
        url = r["download"].replace("/500px-", "/330px-")
        for attempt in range(5):
            try:
                x = requests.get(url, headers=head, timeout=40)
            except Exception:
                time.sleep(10)
                continue
            if x.status_code == 429:
                waits += 1
                time.sleep(60 * (attempt + 1))
                continue
            if x.status_code == 200 and len(x.content) > 5000:
                im = Image.open(io.BytesIO(x.content)).convert("RGB")
                im.save(local_path(r["id"]) + ".tmp.jpg", quality=92)
                os.replace(local_path(r["id"]) + ".tmp.jpg", local_path(r["id"]))
                r["ok"] = True
                ok += 1
            break
        time.sleep(2)
        if k % 25 == 0:
            json.dump(items, open(LISTING, "w", encoding="utf-8"), indent=0)
            print(f"  {k + 1}/{len(todo)} ({ok} ok, {waits} rate-limit waits, {time.time() - t0:.0f}s)", flush=True)
    json.dump(items, open(LISTING, "w", encoding="utf-8"), indent=0)
    print(f"RETRY DONE: {ok}/{len(todo)}", flush=True)


def embed():
    import shutil
    import pandas as pd
    import torch
    from transformers import CLIPModel, CLIPProcessor
    from expand_landmark_index import embed_files
    torch.set_num_threads(4)
    items = json.load(open(LISTING, encoding="utf-8"))
    model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
    src = os.path.join(ROOT, "data", "landmark_index")
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(TEST_DIR, exist_ok=True)

    new = [(e["qid"], r) for e in items for r in e["index"] if os.path.isfile(local_path(r["id"]))]
    emb, ok = embed_files([local_path(r["id"]) for _, r in new], model, proc)
    by_path = {local_path(r["id"]): (q, f"openverse:{r['id']} {r['title']}") for q, r in new}
    old_emb = np.load(os.path.join(src, "landmark_photo_embeddings.npy"))
    old_rows = pd.read_parquet(os.path.join(src, "landmark_photos.parquet"))
    np.save(os.path.join(OUT_DIR, "landmark_photo_embeddings.npy"), np.concatenate([old_emb, emb.astype(old_emb.dtype)]))
    pd.concat([old_rows, pd.DataFrame([by_path[p] for p in ok], columns=["qid", "file"])], ignore_index=True).to_parquet(
        os.path.join(OUT_DIR, "landmark_photos.parquet"), index=False)
    for f in ("landmark_items.parquet", "landmark_text_embeddings.npy"):
        shutil.copy(os.path.join(src, f), os.path.join(OUT_DIR, f))
    with open(os.path.join(OUT_DIR, "CREDITS.txt"), "w", encoding="utf-8") as f:
        f.write(open(os.path.join(src, "CREDITS.txt"), encoding="utf-8").read())
        f.write("\nExtra views (tools/expand_landmark_openverse.py), found through Openverse:\n")
        for q, r in new:
            f.write(f"{r['title']} by {r['creator']} ({r['license']}, {r['source']}) {r['landing']}\n")
    print(f"index v2: {old_emb.shape[0]} + {emb.shape[0]} photos -> {OUT_DIR}", flush=True)
    print(f"EMBED DONE", flush=True)


if __name__ == "__main__":
    {"fetch": fetch, "retry": retry, "embed": embed}[sys.argv[1]]()
