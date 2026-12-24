"""Builds data/pk_osm_pois.parquet -- every named place in the OpenStreetMap Pakistan extract
(venues, mosques, schools, hospitals, plazas, shops, neighbourhoods, named roads) as one point each.
Pipeline 2 uses it to resolve OCR'd sign text ("KARACHI EXPO CENTER") to a location offline.

    python tools/build_osm_poi_index.py                      # uses data/raw/pakistan-latest.osm.pbf
    (download: https://download.geofabrik.de/asia/pakistan-latest.osm.pbf, ~160 MB)

Data (c) OpenStreetMap contributors, ODbL.
"""
import os
import sys
import time

import osmium
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PBF = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "raw", "pakistan-latest.osm.pbf")
OUT = os.path.join(ROOT, "data", "pk_osm_pois.parquet")

ANY_VALUE = {"amenity", "tourism", "historic", "leisure", "shop", "office", "healthcare", "craft", "man_made", "sport"}
SOME_VALUES = {
    "railway": {"station", "halt"},
    "aeroway": {"aerodrome", "terminal"},
    "public_transport": {"station"},
    "place": {"city", "town", "village", "hamlet", "suburb", "neighbourhood", "quarter", "locality", "island"},
    "landuse": {"commercial", "retail", "industrial", "military", "religious", "cemetery"},
    "natural": {"peak", "beach", "bay", "lake", "glacier", "valley", "water"},
    "waterway": {"river", "canal", "dam"},
}
ROADS = {"motorway", "trunk", "primary", "secondary", "tertiary", "residential", "unclassified", "living_street"}


def classify(tags):
    for k in ANY_VALUE:
        if k in tags:
            return k, tags[k]
    for k, vals in SOME_VALUES.items():
        if tags.get(k) in vals:
            return k, tags[k]
    if tags.get("highway") in ROADS:
        return "highway", tags["highway"]
    if "building" in tags:
        return "building", tags["building"]
    return None


class Handler(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.rows = []

    def _add(self, tags, lat, lon):
        name = tags.get("name:en") or tags.get("name")
        if not name:
            return
        kv = classify(tags)
        if kv is None:
            return
        self.rows.append((name, tags.get("name"), tags.get("name:ur"), kv[0], kv[1], round(lat, 6), round(lon, 6)))

    def node(self, n):
        if n.tags and n.location.valid():
            self._add(n.tags, n.location.lat, n.location.lon)

    def way(self, w):
        if not w.tags or not (w.tags.get("name") or w.tags.get("name:en")):
            return
        pts = [(nd.lat, nd.lon) for nd in w.nodes if nd.location.valid()]
        if pts:
            self._add(w.tags, sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))


t0 = time.time()
h = Handler()
h.apply_file(PBF, locations=True, idx="flex_mem")
df = pd.DataFrame(h.rows, columns=["name", "name_local", "name_ur", "key", "value", "lat", "lon"])
n_raw = len(df)
# one row per (name, ~1 km cell): a road is split into many ways, a campus into many buildings
df["_k"] = df["name"].str.lower().str.strip() + "|" + (df["lat"] / 0.01).round().astype(int).astype(str) + "|" + \
           (df["lon"] / 0.01).round().astype(int).astype(str)
df = df.drop_duplicates("_k").drop(columns="_k").reset_index(drop=True)
df.to_parquet(OUT, compression="zstd", index=False)
print(f"{n_raw:,} named features -> {len(df):,} after de-duplication in {time.time() - t0:.0f}s -> {OUT} "
      f"({os.path.getsize(OUT) / 1e6:.1f} MB)")
print(df["key"].value_counts().head(12).to_string())
