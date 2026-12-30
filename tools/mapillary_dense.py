"""Dense street-photo set for exact-spot matching (MegaLoc, pakgeo/pipeline3/place_recognition.py).

The MegaLoc pilot (tools/pilot_megaloc.py) found the method about 3x better than GeoCLIP but the data too thin: 256 px
thumbnails, one photo per ~150 m, so the only other photo of a spot often faced the other way. Here, for each city:
  * every Mapillary photo is listed (a 1 km tile holding 2,000 photos, the API's page limit, is split in four until
    it holds fewer, so busy areas are not cut off as they were in tools/extend_street_index.py);
  * one photo is kept per ~30 m cell per heading (N/E/S/W), the most recent one;
  * photos are fetched at 1024 px and stored at 480 px on the long side (MegaLoc reads 322x322), ~40 KB each.
Photos of the geolocation test set are left out. Downloading stops when the disk has less than MIN_FREE_GB free.

    python tools/mapillary_dense.py list        list photos per tile (resumable)
    python tools/mapillary_dense.py select      choose the photos to keep -> _selected.jsonl, prints counts and size
    python tools/mapillary_dense.py download    fetch the selected photos (resumable)

Second region (the panel's "show it works in another country"): set PAKGEO_REGION=san_francisco. It has its own folder,
so nothing mixes with Pakistan. San Francisco holds millions of photos, so every 0.002 degree box (~200 m) is listed once
(at most 2,000 photos) instead of being split until complete, and a random MAX_PHOTOS of the selected photos are kept, the
same number as Karachi's 25,916, so the comparison is about coverage and not about a bigger database.

Token: MLY_TOKEN environment variable, or .secrets/mapillary_token (gitignored). It is never printed or logged.
"""
import csv
import ctypes
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor

if os.name == "nt":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)   # idle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "raw", "street_dense")
TILE = 0.01            # degrees (~1.1 km)
CELL = 0.0003          # ~30 m
HEADINGS = 4
STORE_SIDE = 480
MIN_FREE_GB = 8
API = "https://graph.mapillary.com/images"
FIELDS = "id,geometry,compass_angle,is_pano,sequence,captured_at"
CITIES = {  # name: (lat_min, lat_max, lon_min, lon_max, province)
    "Karachi": (24.78, 25.08, 66.93, 67.30, "Sindh"),
    "Lahore": (31.38, 31.65, 74.18, 74.48, "Punjab"),
    "Islamabad/Rawalpindi": (33.52, 33.76, 72.95, 73.20, None),
    "Faisalabad": (31.36, 31.48, 73.02, 73.16, "Punjab"),
    "Multan": (30.14, 30.26, 71.40, 71.56, "Punjab"),
    "Peshawar": (33.95, 34.06, 71.45, 71.62, "Khyber Pakhtunkhwa"),
    "Quetta": (30.13, 30.27, 66.93, 67.07, "Balochistan"),
    "Hyderabad": (25.33, 25.44, 68.30, 68.42, "Sindh"),
    "Gujranwala": (32.10, 32.22, 74.12, 74.25, "Punjab"),
    "Sialkot": (32.46, 32.54, 74.48, 74.57, "Punjab"),
}
MAX_PHOTOS, SPLIT = None, True
REGION = os.environ.get("PAKGEO_REGION", "pakistan")
if REGION == "san_francisco":
    OUT = os.path.join(ROOT, "data", "raw", "street_dense_sf")
    CITIES = {"San Francisco": (37.705, 37.813, -122.517, -122.355, "California")}
    TILE, MAX_PHOTOS, SPLIT = 0.002, 25916, False
elif REGION != "pakistan":
    raise SystemExit(f"unknown PAKGEO_REGION {REGION!r}")
LISTING = os.path.join(OUT, "_listing.jsonl")
TILES_DONE = os.path.join(OUT, "_tiles_done.txt")
SELECTED = os.path.join(OUT, "_selected.jsonl")
IMG_DIR = os.path.join(OUT, "img")
PRIORITY = ["Karachi", "Lahore", "Faisalabad", "Gujranwala", "Sialkot", "Islamabad/Rawalpindi", "Multan",
            "Peshawar", "Hyderabad", "Quetta"]   # download order


def _token():
    t = os.environ.get("MLY_TOKEN")
    if not t:
        with open(os.path.join(ROOT, ".secrets", "mapillary_token"), encoding="utf-8") as f:
            t = f.read().strip()
    return t


def _tiles():
    for city, (a, b, c, d, prov) in CITIES.items():
        la = a
        while la < b - 1e-9:
            lo = c
            while lo < d - 1e-9:
                yield city, prov, round(la, 4), round(lo, 4)
                lo += TILE
            la += TILE


def _test_ids():
    ids = set()
    with open(os.path.join(ROOT, "data", "eval", "mapillary", "meta.csv"), encoding="utf-8") as f:
        ids |= {r["file"].replace("mly_", "").rsplit(".", 1)[0] for r in csv.DictReader(f)}
    return ids


def _get(params, tries=5):
    import requests
    for attempt in range(tries):
        try:
            r = requests.get(API, params=params, timeout=60)
            if r.status_code == 200:
                return r.json().get("data", [])
            if r.status_code in (400, 401, 403):
                raise SystemExit(f"Mapillary refused the request (HTTP {r.status_code}); check the token")
        except SystemExit:
            raise
        except Exception:
            pass
        time.sleep(5 * (attempt + 1))
    return None


def _list_box(token, la, lo, size, depth=0):
    """All photos in a box; a full page (2,000) means the box was cut off, so it is split in four."""
    data = _get({"access_token": token, "bbox": f"{lo},{la},{lo + size},{la + size}", "limit": 2000, "fields": FIELDS})
    if data is None:
        return None
    if len(data) >= 2000 and depth < 4 and SPLIT:
        out, h = [], size / 2
        for dla in (0, h):
            for dlo in (0, h):
                part = _list_box(token, la + dla, lo + dlo, h, depth + 1)
                if part is None:
                    return None
                out += part
        return out
    return data


def list_photos():
    token = _token()
    os.makedirs(OUT, exist_ok=True)
    done = set(open(TILES_DONE).read().split()) if os.path.isfile(TILES_DONE) else set()
    pending = [t for t in _tiles() if f"{t[2]},{t[3]}" not in done]
    skip = _test_ids()
    print(f"{len(pending)} tiles to list", flush=True)
    t0, n = time.time(), 0
    with open(LISTING, "a", encoding="utf-8") as out, open(TILES_DONE, "a") as td, ThreadPoolExecutor(4 if SPLIT else 12) as ex:
        futs = ex.map(lambda t: _list_box(token, t[2], t[3], TILE), pending)
        for k, ((city, prov, la, lo), data) in enumerate(zip(pending, futs)):
            if data is None:
                print(f"  tile {la},{lo} failed, will retry on the next run", flush=True)
                continue
            for p in data:
                if p.get("is_pano") or p["id"] in skip or "geometry" not in p:
                    continue
                lon_, lat_ = p["geometry"]["coordinates"]
                out.write(json.dumps({"id": p["id"], "lat": lat_, "lon": lon_, "heading": p.get("compass_angle"),
                                      "city": city, "province": prov, "sequence": p.get("sequence"),
                                      "captured_at": p.get("captured_at")}) + "\n")
                n += 1
            out.flush()
            td.write(f"{la},{lo}\n")
            td.flush()
            if k % 50 == 0:
                print(f"  tiles {k + 1}/{len(pending)}  photos listed {n}  ({time.time() - t0:.0f}s)", flush=True)
    print(f"LIST DONE: {n} photos listed this run", flush=True)


def select():
    best = {}
    for l in open(LISTING, encoding="utf-8"):
        r = json.loads(l)
        h = r.get("heading")
        hb = int(((h if h is not None else 0) % 360 + 45) // 90) % HEADINGS if h is not None else -1
        key = (round(r["lat"] / CELL), round(r["lon"] / CELL), hb)
        cur = best.get(key)
        if cur is None or (r.get("captured_at") or 0) > (cur.get("captured_at") or 0):
            best[key] = r
    rows = list({r["id"]: r for r in best.values()}.values())
    if MAX_PHOTOS and len(rows) > MAX_PHOTOS:
        import random
        print(f"{len(rows)} photos after the one-per-cell rule, keeping a random {MAX_PHOTOS}")
        rows = random.Random(20261230).sample(rows, MAX_PHOTOS)
    with open(SELECTED, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    by = {}
    for r in rows:
        by[r["city"]] = by.get(r["city"], 0) + 1
    print(json.dumps(by, indent=1))
    print(f"SELECTED {len(rows)} photos, about {len(rows) * 40 / 1e6:.1f} GB at {STORE_SIDE} px", flush=True)


def _fetch(rec, token):
    import cv2
    import numpy as np
    import requests
    p = os.path.join(IMG_DIR, f"{rec['id']}.jpg")
    if os.path.isfile(p):
        return True
    for attempt in range(3):
        try:
            meta = requests.get(f"https://graph.mapillary.com/{rec['id']}",
                                params={"access_token": token, "fields": "thumb_1024_url"}, timeout=40)
            url = meta.json().get("thumb_1024_url") if meta.status_code == 200 else None
            if not url:
                return False
            r = requests.get(url, timeout=60)
            if r.status_code == 200 and len(r.content) > 1000:
                img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    return False
                s = STORE_SIDE / max(img.shape[:2])
                if s < 1:
                    img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
                ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
                if ok:
                    enc.tofile(p + ".tmp")
                    os.replace(p + ".tmp", p)
                    return True
        except Exception:
            pass
        time.sleep(3 * (attempt + 1))
    return False


def download():
    token = _token()
    os.makedirs(IMG_DIR, exist_ok=True)
    recs = [json.loads(l) for l in open(SELECTED, encoding="utf-8")]
    have = set(os.listdir(IMG_DIR))
    recs = [r for r in recs if f"{r['id']}.jpg" not in have]
    order = {c: k for k, c in enumerate(PRIORITY)}
    recs.sort(key=lambda r: order.get(r["city"], len(PRIORITY)))     # stable: cities in PRIORITY order
    print(f"{len(recs)} photos to fetch ({len(have)} already here)", flush=True)
    t0, ok, fail = time.time(), 0, 0
    batch = 2000
    for b in range(0, len(recs), batch):
        free = shutil.disk_usage(OUT).free / 1e9
        if free < MIN_FREE_GB:
            print(f"STOPPED: only {free:.1f} GB free on the disk (limit {MIN_FREE_GB} GB)", flush=True)
            return
        with ThreadPoolExecutor(16) as ex:
            for res in ex.map(lambda r: _fetch(r, token), recs[b:b + batch]):
                ok += res
                fail += not res
        last = recs[min(b + batch, len(recs)) - 1]["city"]
        print(f"  {b + batch if b + batch < len(recs) else len(recs)}/{len(recs)}  ok {ok}  failed {fail}  "
              f"free {free:.1f} GB  now at {last}  ({time.time() - t0:.0f}s)", flush=True)
    print(f"DOWNLOAD DONE: {ok} ok, {fail} failed", flush=True)


if __name__ == "__main__":
    {"list": list_photos, "select": select, "download": download}[sys.argv[1]]()
