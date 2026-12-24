"""Builds the independent geolocation test sets (never used for building or tuning anything).

    set MAPILLARY_TOKEN=...   (never written into a file)
    python tools/build_eval_sets.py mapillary        street-level photos, about 50 per province
    python tools/build_eval_sets.py commons <zip>    imports the web-style set made by notebooks/05_commons_eval_set.ipynb

Mapillary photos are taken at random points within 10 km of the towns of each province. Our street index was built
from Mapillary too, so the evaluation (tools/eval_geolocation.py) hides every index photo within 300 m of each test
photo, and street retrieval cannot simply find the same road again. At most two
photos are kept per 5 km cell so that one road does not dominate a province.
Output: data/eval/<set>/images/*.jpg and data/eval/<set>/meta.csv (file, lat, lon, province, source, credit).
"""
import csv
import io
import math
import os
import sys
import time
import zipfile

import numpy as np
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
EVAL = os.path.join(ROOT, "data", "eval")
PER_PROVINCE = 50
MIN_KM_FROM_INDEX = 0.0          # our street index IS Mapillary, so nearly every photo is close to it;
                                 # the evaluation hides index photos within 300 m of each test photo instead
CELL_DEG = 0.05
PER_CELL = 2
SEED = 1
HEAD = {"User-Agent": "PAKGEO-FYP-eval/1.0 (final year project, UIT University Karachi)"}


def province_polygons():
    """{province: shapely polygon} from data/pak_adm1.geojson (geoBoundaries ADM1)."""
    import json

    from shapely.geometry import shape

    from pakgeo.common.regions import canonical_province
    with open(os.path.join(ROOT, "data", "pak_adm1.geojson"), encoding="utf-8") as f:
        gj = json.load(f)
    return {canonical_province(ft["properties"]["shapeName"]): shape(ft["geometry"]) for ft in gj["features"]}


def town_points():
    """{province: [(lat, lon)]} of the towns in our gazetteer: test photos are taken near where people live."""
    from pakgeo.common.pk_gazetteer_data import get_gazetteer
    from pakgeo.common.regions import province_of
    out = {}
    for e in get_gazetteer().entries:
        if e.entity_type == "CITY":
            pv = province_of(e.lat, e.lon)
            if pv:
                out.setdefault(pv, []).append((e.lat, e.lon))
    return out


def random_point_near_town(towns, rng, max_km=10.0):
    lat, lon = towns[rng.integers(len(towns))]
    r, a = max_km * np.sqrt(rng.random()), rng.uniform(0, 2 * np.pi)
    return lat + r * np.cos(a) / 111.0, lon + r * np.sin(a) / (111.0 * np.cos(np.radians(lat)))


def index_tree():
    import pandas as pd
    from scipy.spatial import cKDTree
    m = pd.read_parquet(os.path.join(ROOT, "data", "street_index", "street_meta.parquet"))
    xyz = _xyz(m["lat"].to_numpy(), m["lon"].to_numpy())
    return cKDTree(xyz)


def _xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)] * 6371.0


def mapillary():
    from shapely.geometry import Point
    token = os.environ.get("MAPILLARY_TOKEN")
    if not token:
        raise SystemExit("set MAPILLARY_TOKEN first")
    rng = np.random.default_rng(SEED)
    out = os.path.join(EVAL, "mapillary")
    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    tree = index_tree()
    polys = province_polygons()
    towns = town_points()
    rows, cells = [], {}
    for prov, poly in polys.items():
        got, tries = 0, 0
        while got < PER_PROVINCE and tries < 400:
            tries += 1
            if not towns.get(prov):
                break
            lat, lon = random_point_near_town(towns[prov], rng)
            d = 0.02
            try:
                r = requests.get("https://graph.mapillary.com/images", timeout=60, params={
                    "access_token": token, "fields": "id,computed_geometry,thumb_1024_url,captured_at,creator",
                    "bbox": f"{lon - d},{lat - d},{lon + d},{lat + d}", "limit": 50})
                data = r.json().get("data", []) if r.status_code == 200 else []
            except Exception:
                data = []
            rng.shuffle(data)
            for im in data:
                g = im.get("computed_geometry") or {}
                if not g or not im.get("thumb_1024_url"):
                    continue
                ilon, ilat = g["coordinates"]
                if not poly.contains(Point(ilon, ilat)):
                    continue
                if MIN_KM_FROM_INDEX > 0:
                    dist, _ = tree.query(_xyz(np.array([ilat]), np.array([ilon]))[0])
                    if dist < MIN_KM_FROM_INDEX:
                        continue
                cell = (prov, math.floor(ilat / CELL_DEG), math.floor(ilon / CELL_DEG))
                if cells.get(cell, 0) >= PER_CELL:
                    continue
                try:
                    img = requests.get(im["thumb_1024_url"], timeout=60).content
                except Exception:
                    continue
                name = f"mly_{im['id']}.jpg"
                with open(os.path.join(out, "images", name), "wb") as f:
                    f.write(img)
                cells[cell] = cells.get(cell, 0) + 1
                rows.append({"file": name, "lat": ilat, "lon": ilon, "province": prov, "source": "mapillary",
                             "credit": f"Mapillary, {(im.get('creator') or {}).get('username', 'contributor')}, CC BY-SA 4.0"})
                got += 1
                break                              # one photo per random point keeps the set spread out
            time.sleep(0.2)
        print(f"  {prov}: {got} photos ({tries} points tried)", flush=True)
    _write(out, rows)


def commons(zip_path):
    """Unpacks the zip made by notebooks/05_commons_eval_set.ipynb into data/eval/commons/."""
    out = os.path.join(EVAL, "commons")
    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        for n in z.namelist():
            base = os.path.basename(n)
            if not base or ".." in n:
                continue
            target = os.path.join(out, "images" if base.lower().endswith((".jpg", ".jpeg", ".png")) else "", base)
            with z.open(n) as src, open(target, "wb") as dst:
                dst.write(src.read())
    print("imported", len(os.listdir(os.path.join(out, "images"))), "photos into", out)


def _write(out, rows):
    with open(os.path.join(out, "meta.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "lat", "lon", "province", "source", "credit"])
        w.writeheader()
        w.writerows(rows)
    print(f"saved {len(rows)} photos to {out}")


if __name__ == "__main__":
    if sys.argv[1] == "mapillary":
        mapillary()
    else:
        commons(sys.argv[2])
