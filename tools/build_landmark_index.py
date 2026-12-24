"""Builds data/landmark_index/ -- reference photos of every notable place in Pakistan, embedded with CLIP ViT-L/14,
so Pipeline 3 can recognise a landmark in a photo and pin its exact coordinates.

    python tools/build_landmark_index.py                (downloads the thumbnails once into data/raw/landmark_photos/)
    python tools/build_landmark_index.py --no-download  (only re-embeds the photos already downloaded)

Sources (all open):
  * Wikidata: every item located in Pakistan (P17 = Q843) with coordinates (P625) and an image (P18),
    plus its Commons category (P373) and sitelink count (how famous it is)
  * Wikimedia Commons photos: the item's main image plus the photos its English Wikipedia article uses (more views
    for famous places), fetched as 330 px thumbnails straight from upload.wikimedia.org
Only the embeddings, coordinates and the file names (for attribution) are kept in the index, not the photos.
"""
import json
import os
import re
import sys
import time
from io import BytesIO

import numpy as np
import pandas as pd
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
CACHE = os.path.join(ROOT, "data", "raw", "landmark_photos")
OUT = os.path.join(ROOT, "data", "landmark_index")
HEAD = {"User-Agent": "PAKGEO-FYP-landmark-index/1.0 (final year project, UIT University Karachi)"}
SPARQL = "https://query.wikidata.org/sparql"
WIKI = "https://en.wikipedia.org/w/api.php"
THUMB_W = 330                 # a standard Wikimedia thumbnail step (non-standard widths are refused)
BAD_TITLE = re.compile(r"\b(map|logo|flag|emblem|coat of arms|seal|diagram|chart|graph|poster|document|scan|stamp|banknote|"
                       r"coin|portrait|selfie|headshot|interior|inside|painting|drawing|screenshot|book|page|certificate|"
                       r"newspaper|signature|locator|location|svg)\b", re.I)

QUERY = """
SELECT ?item ?itemLabel ?coord ?image ?article ?sl ?typeLabel WHERE {
  ?item wdt:P17 wd:Q843; wdt:P625 ?coord; wdt:P18 ?image; wikibase:sitelinks ?sl.
  OPTIONAL { ?article schema:about ?item; schema:isPartOf <https://en.wikipedia.org/> }
  OPTIONAL { ?item wdt:P31 ?type }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
}"""


GAP_S = 1.0                   # pause between requests: Wikimedia rate-limits bursts (HTTP 429) per IP


def extra_views(sitelinks, types=()):
    """Extra photos from the place's English Wikipedia article: more for famous places, and 4 for every landmark-type
    place (a building, mosque, market...), because one reference photo cannot tell look-alike landmarks apart
    (Empress Market and Lahore Junction station tied with one photo each)."""
    from pakgeo.pipeline3.landmark_recognition import is_point_place
    if sitelinks >= 25:
        return 10
    return 4 if sitelinks >= 12 or is_point_place("; ".join(types)) else 0


def fetch_items():
    r = requests.get(SPARQL, params={"query": QUERY, "format": "json"}, headers=HEAD, timeout=300)
    r.raise_for_status()
    items = {}
    for b in r.json()["results"]["bindings"]:
        qid = b["item"]["value"].rsplit("/", 1)[1]
        m = re.match(r"Point\(([-\d.]+) ([-\d.]+)\)", b["coord"]["value"])
        if not m:
            continue
        it = items.setdefault(qid, {"qid": qid, "label": b.get("itemLabel", {}).get("value", qid), "lon": float(m.group(1)),
                                    "lat": float(m.group(2)), "images": set(), "cat": None, "sitelinks": int(b["sl"]["value"]),
                                    "types": set()})
        it["images"].add(requests.utils.unquote(b["image"]["value"].rsplit("/", 1)[1]).replace("_", " "))
        if "article" in b:
            it["cat"] = requests.utils.unquote(b["article"]["value"].rsplit("/wiki/", 1)[1]).replace("_", " ")
        if "typeLabel" in b:
            it["types"].add(b["typeLabel"]["value"])
    return [it for it in items.values() if not re.match(r"^Q\d+$", it["label"])]


def api(params):
    """None when the API keeps answering 429 (rate limited)."""
    for attempt in range(3):
        try:
            time.sleep(GAP_S)
            r = requests.get(WIKI, params={**params, "format": "json", "maxlag": 5}, headers=HEAD, timeout=40)
            if r.status_code == 200 and "error" not in r.json():
                return r.json()
            if r.status_code != 429:
                return {}
        except Exception:
            pass
        time.sleep(20 * (attempt + 1))
    return None


def article_files(title, limit):
    """Photos used in the place's English Wikipedia article (these are Commons files)."""
    res = api({"action": "query", "titles": title, "prop": "images", "imlimit": 50})
    if res is None:
        return None
    out = []
    for page in res.get("query", {}).get("pages", {}).values():
        for im in page.get("images", []):
            t = im["title"].split(":", 1)[1]
            if t.lower().endswith((".jpg", ".jpeg")) and not BAD_TITLE.search(t):
                out.append(t)
    return out[:limit]


def save_listing(path, items):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(items, f)


def download_all(titles, t0):
    titles = [t for t in dict.fromkeys(titles) if not os.path.isfile(cache_path(t))]
    print(f"{len(titles)} photos to download", flush=True)
    got = 0
    for k, t in enumerate(titles):
        got += bool(download(t))
        if k % 100 == 0:
            print(f"  downloaded {got}/{k + 1} ({time.time() - t0:.0f}s)", flush=True)
    return got


def thumb_url(title):
    import hashlib
    from urllib.parse import quote
    name = title.replace(" ", "_")
    h = hashlib.md5(name.encode("utf-8")).hexdigest()
    return f"https://upload.wikimedia.org/wikipedia/commons/thumb/{h[0]}/{h[:2]}/{quote(name)}/{THUMB_W}px-{quote(name)}"


def cache_path(title):
    safe = re.sub(r"[^\w.-]+", "_", title)[:150]
    return os.path.join(CACHE, safe + ("" if safe.lower().endswith((".jpg", ".jpeg")) else ".jpg"))


_session = requests.Session()
_session.headers.update(HEAD)


def download(title):
    p = cache_path(title)
    if os.path.isfile(p):
        return title
    try:
        for attempt in range(8):
            time.sleep(GAP_S)
            r = _session.get(thumb_url(title), timeout=40)
            if r.status_code != 429:
                break
            time.sleep(max(2.0, float(r.headers.get("retry-after") or 5)))   # the image servers rate-limit bursts
        r.raise_for_status()
        from PIL import Image
        Image.open(BytesIO(r.content)).convert("RGB").save(p, "JPEG", quality=90)
        return title
    except Exception:
        return None


def main():
    os.makedirs(CACHE, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    listing = os.path.join(CACHE, "_items.json")      # the item list is cached so a re-run resumes straight away
    if os.path.isfile(listing):
        with open(listing, encoding="utf-8") as f:
            items = json.load(f)
    else:
        items = fetch_items()
        print(f"{len(items)} Wikidata items in Pakistan with coordinates + image ({time.time() - t0:.0f}s)", flush=True)
        for it in items:
            it["images"], it["types"], it["more"] = sorted(it["images"]), sorted(it["types"]), False
        save_listing(listing, items)
    got = 0
    if "--no-download" not in sys.argv:
        # 1) the main image of every place, so each place has a reference photo even if the run is stopped early
        items_by_fame = sorted(items, key=lambda it: -it["sitelinks"])     # famous places first
        got += download_all([it["images"][0] for it in items_by_fame], t0)
        # 2) extra views from the English Wikipedia article, only for famous places, one request at a time
        famous = [it for it in items if it["cat"] and extra_views(it["sitelinks"], it["types"]) and not it["more"]]
        for k, it in enumerate(famous):
            res = article_files(it["cat"], extra_views(it["sitelinks"], it["types"]))
            if res is None:
                print("  Wikipedia API is rate-limiting; skipping the remaining extra views (re-run later)", flush=True)
                break
            it["images"], it["more"] = sorted(set(it["images"]) | set(res)), True
            if k % 25 == 0:
                print(f"  article photos {k}/{len(famous)}", flush=True)
                save_listing(listing, items)
        save_listing(listing, items)
        got += download_all([t for it in items_by_fame for t in it["images"]], t0)
    print(f"downloaded {got} ({time.time() - t0:.0f}s)", flush=True)

    # embed with CLIP ViT-L/14 (the same CLIP that GeoCLIP and CC-MAD load)
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
    rows, feats = [], []
    batch_imgs, batch_rows = [], []

    def flush():
        if not batch_imgs:
            return
        with torch.no_grad():
            f = model.get_image_features(**proc(images=batch_imgs, return_tensors="pt"))
            f = f if torch.is_tensor(f) else f.pooler_output
            feats.append(torch.nn.functional.normalize(f, dim=-1).numpy().astype(np.float16))
        rows.extend(batch_rows)
        batch_imgs.clear()
        batch_rows.clear()

    for k, it in enumerate(items):
        for t in it["images"]:
            p = cache_path(t)
            if not os.path.isfile(p):
                continue
            try:
                batch_imgs.append(Image.open(p).convert("RGB"))
            except Exception:
                continue
            batch_rows.append({"qid": it["qid"], "file": t})
            if len(batch_imgs) >= 32:
                flush()
        if k % 200 == 0:
            print(f"  embedded items {k}/{len(items)} ({len(rows)} photos, {time.time() - t0:.0f}s)", flush=True)
    flush()
    emb = np.concatenate(feats)

    # text embeddings of the names, for CLIP zero-shot support
    names = [f"a photo of {it['label']}, Pakistan" for it in items]
    tfe = []
    with torch.no_grad():
        for i in range(0, len(names), 64):
            t = proc(text=names[i:i + 64], return_tensors="pt", padding=True, truncation=True)
            hidden = model.text_model(input_ids=t["input_ids"], attention_mask=t["attention_mask"]).last_hidden_state
            eos = t["attention_mask"].sum(1) - 1
            f = model.text_projection(hidden[torch.arange(hidden.shape[0]), eos])
            tfe.append(torch.nn.functional.normalize(f, dim=-1).numpy().astype(np.float16))
    items_df = pd.DataFrame([{"qid": it["qid"], "label": it["label"], "lat": it["lat"], "lon": it["lon"],
                              "sitelinks": it["sitelinks"], "types": "; ".join(sorted(it["types"]))[:200]} for it in items])
    np.save(os.path.join(OUT, "landmark_photo_embeddings.npy"), emb)
    pd.DataFrame(rows).to_parquet(os.path.join(OUT, "landmark_photos.parquet"), index=False)
    np.save(os.path.join(OUT, "landmark_text_embeddings.npy"), np.concatenate(tfe))
    items_df.to_parquet(os.path.join(OUT, "landmark_items.parquet"), index=False)
    with open(os.path.join(OUT, "CREDITS.txt"), "w", encoding="utf-8") as f:
        f.write("Reference photos: Wikimedia Commons (https://commons.wikimedia.org/wiki/File:<file>), individual licences\n"
                "apply; only CLIP embeddings are stored here. Place data: Wikidata (CC0).\n")
    print(f"index: {len(items_df)} places, {emb.shape[0]} photos -> {OUT} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
