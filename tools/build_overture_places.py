"""Builds an offline table of named places in Pakistan from Overture Maps Places (data from Meta, Microsoft and others,
CDLA Permissive 2.0 licence), in the same columns as data/pk_osm_pois.parquet, so the sign lookup
(pakgeo/pipeline2/landmark_search.py) can find places OpenStreetMap does not have.

    python tools/build_overture_places.py            -> data/pk_overture_places.parquet

Reads only the Pakistan bounding box from Overture's public bucket with DuckDB (no account needed), then keeps points
inside Pakistan's province polygons and places with Overture confidence >= MIN_CONFIDENCE.
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RELEASE = "2026-12-16.0"
SRC = f"s3://overturemaps-us-west-2/release/{RELEASE}/theme=places/type=place/*"
OUT = os.path.join(ROOT, "data", "pk_overture_places.parquet")
BBOX = (60.5, 23.5, 77.5, 37.2)
MIN_CONFIDENCE = 0.5

# Overture category (taxonomy.primary since the 2026 schema) -> an OSM-style (key, value) so the lookup's place-type rules (weights, radii, minor shops) apply
_RULES = [
    (("university", "college"), ("amenity", "university")),
    (("school", "education", "academy", "institute"), ("amenity", "school")),
    (("hospital", "medical_center", "clinic", "doctor", "dentist", "health"), ("amenity", "hospital")),
    (("mosque", "church", "temple", "shrine", "religious", "place_of_worship"), ("amenity", "place_of_worship")),
    (("museum", "monument", "landmark", "historical", "tourist", "attraction", "fort"), ("tourism", "attraction")),
    (("park", "garden", "stadium", "sports", "beach", "zoo"), ("leisure", "park")),
    (("airport", "train_station", "bus_station", "transport"), ("public_transport", "station")),
    (("hotel", "resort", "guest_house", "lodging", "motel"), ("tourism", "hotel")),
    (("government", "embassy", "police", "court", "post_office", "public_service", "library", "town_hall"),
     ("amenity", "public_building")),
    (("shopping_mall", "shopping_center", "market"), ("shop", "mall")),
    (("restaurant", "cafe", "coffee", "fast_food", "food", "bakery", "dessert", "tea"), ("amenity", "restaurant")),
    (("bank", "atm", "financial"), ("amenity", "bank")),
    (("gas_station", "fuel"), ("amenity", "fuel")),
    (("pharmacy", "drugstore"), ("amenity", "pharmacy")),
    (("store", "shop", "retail", "boutique", "clothing", "electronics", "supermarket", "grocery"), ("shop", "yes")),
]


def kind(cat):
    c = cat.lower() if isinstance(cat, str) else ""
    for words, kv in _RULES:
        if any(w in c for w in words):
            return kv
    return ("office", c or "yes")          # a business of another kind: treated like a minor place


def main():
    import duckdb
    import pandas as pd
    from pakgeo.common.regions import province_of
    t0 = time.time()
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs; SET s3_region='us-west-2';")
    q = f"""
        SELECT id, names.primary AS name, COALESCE(taxonomy.primary, basic_category) AS cat, confidence,
               (bbox.xmin + bbox.xmax) / 2 AS lon, (bbox.ymin + bbox.ymax) / 2 AS lat
        FROM read_parquet('{SRC}', hive_partitioning=1)
        WHERE bbox.xmin BETWEEN {BBOX[0]} AND {BBOX[2]} AND bbox.ymin BETWEEN {BBOX[1]} AND {BBOX[3]}
          AND names.primary IS NOT NULL AND confidence >= {MIN_CONFIDENCE}
          AND COALESCE(operating_status, 'open') <> 'permanently_closed'
    """
    raw = os.path.join(ROOT, "data", "raw", f"overture_places_bbox_{RELEASE}.parquet")
    if os.path.isfile(raw):                 # the bucket query takes a few minutes; keep its result
        df = pd.read_parquet(raw)
    else:
        df = con.execute(q).df()
        os.makedirs(os.path.dirname(raw), exist_ok=True)
        df.to_parquet(raw, index=False)
    print(f"{len(df)} places in the bounding box ({time.time() - t0:.0f}s)", flush=True)
    df["province"] = [province_of(a, b) for a, b in zip(df["lat"], df["lon"])]
    df = df[df["province"].notna()].copy()
    kv = [kind(c) for c in df["cat"]]
    out = pd.DataFrame({"name": df["name"].values, "name_local": None, "name_ur": None,
                        "key": [k for k, _ in kv], "value": [v for _, v in kv],
                        "lat": df["lat"].values, "lon": df["lon"].values,
                        "category": df["cat"].values, "confidence": df["confidence"].values,
                        "overture_id": df["id"].values})
    out.to_parquet(OUT, index=False)
    print(f"{len(out)} places inside Pakistan -> {OUT} ({time.time() - t0:.0f}s)")
    print(out["key"].value_counts().to_string())


if __name__ == "__main__":
    main()
