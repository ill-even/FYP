"""Tests the extended street index (data/street_v2/street_index, tools/extend_street_index.py) against the original.

    MLY_TOKEN=... python tools/eval_street_v2.py sequences   which Mapillary drives the test photos come from
    python tools/eval_street_v2.py run                       Pipeline 3 with the extended index, per photo (resumable)
    python tools/eval_street_v2.py report

For each of the 417 saved evaluation photos (data/eval/cache/outputs.jsonl), Pipeline 3 is re-run with the extended
index and fused with the photo's saved OCR output through the real run_fusion. The original answer is the saved
visual output replayed the same way (identical to the full evaluation on 417/417, see cache_pipeline_outputs --check).
Fairness: as before, index photos within 300 m of the test photo are hidden, and new index photos from the same
Mapillary sequence (drive) as any Mapillary test photo are hidden too (the original index has no sequence ids, so
this only makes the extended index's job harder).
Writes data/eval/street_v2/results.jsonl and data/eval/street_v2_results.json.
"""
import ctypes
import dataclasses
import json
import os
import sys
import time

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "4")
if os.name == "nt":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
os.environ.setdefault("PAKGEO_DATA_DIR", os.path.join(ROOT, "data"))
CACHE = os.path.join(ROOT, "data", "eval", "cache", "outputs.jsonl")
OUTD = os.path.join(ROOT, "data", "eval", "street_v2")
RES = os.path.join(OUTD, "results.jsonl")
SEQ = os.path.join(OUTD, "test_sequences.json")
V2 = os.path.join(ROOT, "data", "street_v2", "street_index")
LISTING = os.path.join(ROOT, "data", "raw", "street_city", "_listing.jsonl")
CITIES = {"Karachi": (24.78, 25.05, 66.95, 67.25), "Lahore": (31.40, 31.65, 74.20, 74.45),
          "Islamabad/Rawalpindi": (33.52, 33.76, 72.95, 73.20), "Faisalabad": (31.36, 31.48, 73.02, 73.16),
          "Multan": (30.15, 30.25, 71.40, 71.55)}


def city_of(lat, lon):
    for c, (a, b, x, y) in CITIES.items():
        if a <= lat <= b and x <= lon <= y:
            return c
    return None


def sequences():
    import requests
    token = os.environ["MLY_TOKEN"]
    os.makedirs(OUTD, exist_ok=True)
    rows = [json.loads(l) for l in open(CACHE, encoding="utf-8")]
    seqs = {}
    for r in rows:
        if r["set"] != "mapillary":
            continue
        pid = r["file"].replace("mly_", "").rsplit(".", 1)[0]
        try:
            j = requests.get(f"https://graph.mapillary.com/{pid}", params={"access_token": token, "fields": "sequence"},
                             timeout=30).json()
            seqs[r["file"]] = j.get("sequence")
        except Exception:
            seqs[r["file"]] = None
    json.dump(seqs, open(SEQ, "w"))
    print(f"SEQUENCES DONE: {sum(v is not None for v in seqs.values())}/{len(seqs)}", flush=True)


def excluded_ids():
    test_seqs = {s for s in json.load(open(SEQ)).values() if s}
    return {str(r["id"]) for r in map(json.loads, open(LISTING, encoding="utf-8")) if r.get("sequence") in test_seqs}


def run():
    import cv2
    import pandas as pd
    import torch
    torch.set_num_threads(4)
    import backend
    from pakgeo.pipeline3 import street_retrieval
    emb = np.load(os.path.join(V2, "street_embeddings.npy")).astype(np.float32)
    meta = pd.read_parquet(os.path.join(V2, "street_meta.parquet"))
    street_retrieval.set_index("v2", emb, meta)
    os.environ["PAKGEO_STREET_INDEX_KEY"] = "v2"
    skip = excluded_ids()
    print(f"{len(skip)} new index photos share a drive with a test photo and are hidden", flush=True)
    orig_search = street_retrieval.search
    street_retrieval.search = lambda q, area=None, data_dir=None, exclude_ids=(): orig_search(q, area, data_dir, skip)
    done = {json.loads(l)["key"] for l in open(RES, encoding="utf-8")} if os.path.isfile(RES) else set()
    rows = [json.loads(l) for l in open(CACHE, encoding="utf-8")]
    t0 = time.time()
    with open(RES, "a", encoding="utf-8") as f:
        for k, r in enumerate(rows):
            key = f"{r['set']}/{r['file']}"
            if key in done or "visual" not in r:
                continue
            path = os.path.join(ROOT, "data", "eval", r["set"], "images", r["file"])
            img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            street_retrieval.EXCLUDE_NEAR = (r["lat"], r["lon"], 0.3)
            p3, loc = backend.run_pipeline3(img, os.path.join(ROOT, "data", "pakistan_sentinel2.faiss"),
                                            os.path.join(ROOT, "data", "pakistan_sentinel2_meta.parquet"),
                                            regional_style_model_dir=os.path.join(ROOT, "data", "regional_style"))
            f.write(json.dumps({"key": key, "visual": dataclasses.asdict(p3), "locatability": float(loc)}, default=float) + "\n")
            f.flush()
            if k % 10 == 0:
                print(f"  {k + 1}/{len(rows)} ({time.time() - t0:.0f}s)", flush=True)
    print("RUN DONE", flush=True)


def report():
    from cache_pipeline_outputs import to_output
    from pakgeo.common import haversine_km
    from pakgeo.common.regions import canonical_province, province_of
    from pakgeo.fusion.fusion_engine import run_fusion
    rows = {f"{r['set']}/{r['file']}": r for r in map(json.loads, open(CACHE, encoding="utf-8")) if "visual" in r}
    new = {r["key"]: r for r in map(json.loads, open(RES, encoding="utf-8"))}
    per = []
    for key, n in new.items():
        r = rows[key]
        out = {"key": key, "set": r["set"], "city": city_of(r["lat"], r["lon"]), "province": canonical_province(r["province"])}
        for name, vis, loc in (("orig", r["visual"], r["locatability"]), ("v2", n["visual"], n["locatability"])):
            geo = run_fusion([to_output(r["ocr"]), to_output(vis)], locatability_score=loc)
            top = geo.ranked_candidates[0].coords if geo.ranked_candidates else None
            out[f"{name}_km"] = None if top is None else float(haversine_km(top[0], top[1], r["lat"], r["lon"]))
            out[f"{name}_prov"] = None if top is None else canonical_province(province_of(top[0], top[1]))
        per.append(out)

    def summ(rs, name):
        km = np.array([x[f"{name}_km"] if x[f"{name}_km"] is not None else 1e4 for x in rs])
        prov = np.mean([x[f"{name}_prov"] == x["province"] for x in rs]) if rs else 0
        return {"n": len(rs), "median_km": round(float(np.median(km)), 1) if rs else None,
                "within_1km": round(100 * float(np.mean(km <= 1)), 1) if rs else None,
                "within_5km": round(100 * float(np.mean(km <= 5)), 1) if rs else None,
                "within_25km": round(100 * float(np.mean(km <= 25)), 1) if rs else None,
                "province": round(100 * float(prov), 1)}

    groups = {"mapillary_all": [x for x in per if x["set"] == "mapillary"],
              "commons_all": [x for x in per if x["set"] == "commons"]}
    for c in CITIES:
        for s in ("mapillary", "commons"):
            g = [x for x in per if x["set"] == s and x["city"] == c]
            if g:
                groups[f"{s}_{c}"] = g
    summary = {g: {"original": summ(rs, "orig"), "extended": summ(rs, "v2")} for g, rs in groups.items()}
    summary["province_fixed_broken"] = {
        s: [sum((x["v2_prov"] == x["province"]) and (x["orig_prov"] != x["province"]) for x in groups[f"{s}_all"]),
            sum((x["v2_prov"] != x["province"]) and (x["orig_prov"] == x["province"]) for x in groups[f"{s}_all"])]
        for s in ("mapillary", "commons")}
    json.dump({"summary": summary, "rows": per}, open(os.path.join(ROOT, "data", "eval", "street_v2_results.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    {"sequences": sequences, "run": run, "report": report}[sys.argv[1]]()
