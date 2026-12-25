"""Replays the sign lookup (pakgeo/pipeline2/landmark_search.search) on the saved OCR text of the 417 evaluation photos
(data/eval/cache/ocr_detections.jsonl, true locations in data/eval/cache/outputs.jsonl) with OpenStreetMap only and with
OpenStreetMap + Overture Maps Places, and counts, for the best sign match of each photo, how far it is from the truth.

    python tools/eval_place_tables.py      -> data/eval/place_tables_results.json

A match within 5 km of the true spot counts as right, one more than 25 km away as wrong.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("PAKGEO_DATA_DIR", os.path.join(ROOT, "data"))


def run(tables):
    from pakgeo.common.geo import haversine_km
    from pakgeo.pipeline2 import landmark_search as ls
    ls.PLACE_TABLES = tables
    ls._index = None
    truth = {(r["set"], r["file"]): r for r in map(json.loads, open(os.path.join(ROOT, "data/eval/cache/outputs.jsonl"), encoding="utf-8"))}
    rows = []
    for d in map(json.loads, open(os.path.join(ROOT, "data/eval/cache/ocr_detections.jsonl"), encoding="utf-8")):
        t = truth.get((d["set"], d["file"]))
        if not t or not d["detections"]:
            continue
        ms = ls.search(d["detections"])
        if ms:
            m = ms[0]
            rows.append({"photo": d["file"], "match": m["name"], "source": m["source"], "phrase": m["phrase"],
                         "confidence": round(m["confidence"], 3),
                         "error_km": round(float(haversine_km(t["lat"], t["lon"], m["lat"], m["lon"])), 1)})
    return rows


def summary(rows):
    return {"photos_with_a_match": len(rows), "right_within_5km": sum(r["error_km"] <= 5 for r in rows),
            "wrong_over_25km": sum(r["error_km"] > 25 for r in rows)}


if __name__ == "__main__":
    from pakgeo.pipeline2 import landmark_search as ls
    osm = ls.PLACE_TABLES[:1]
    both = ls.PLACE_TABLES
    a, b = run(osm), run(both)
    res = {"osm_only": summary(a), "osm_plus_overture": summary(b),
           "changed": [r for r in b if r not in a], "osm_only_rows": a}
    json.dump(res, open(os.path.join(ROOT, "data/eval/place_tables_results.json"), "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("osm_only", "osm_plus_overture")}, indent=1))
    for r in res["changed"]:
        print("  new/changed:", r)
