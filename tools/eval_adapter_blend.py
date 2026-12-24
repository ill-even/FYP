"""Tests the Pakistan GeoCLIP adapter (data/geoclip_pk_adapter, tools/train_geoclip_pk_adapter.py) at several blends with
the original GeoCLIP score, on the evaluation photos, with the real Pipeline 3 and the real fusion.

    python tools/eval_adapter_blend.py        resumable; data/eval/cache/adapter_blend.jsonl, then a summary

The adapter was switched off (ADAPTER_BLEND = 0) after 51 Test Photos. Only Pipeline 3 is re-run; the OCR output is
taken from data/eval/cache/outputs.jsonl (OCR does not depend on GeoCLIP), and blend 0 is that saved run itself.
Commons is the fair test: the adapter was trained on the street-index photos, which are mostly Mapillary, so Mapillary
test photos may come from the same roads it was trained on (the 300 m exclusion only applies to street retrieval).
Runs at idle priority on 4 threads (set the priority from outside on Windows, see tools/cache_pipeline_outputs.py).
"""
import dataclasses
import json
import os
import sys
import time

THREADS = "4"
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, THREADS)

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
os.environ.setdefault("PAKGEO_DATA_DIR", os.path.join(ROOT, "data"))
CACHE = os.path.join(ROOT, "data", "eval", "cache", "outputs.jsonl")
OUT = os.path.join(ROOT, "data", "eval", "cache", "adapter_blend.jsonl")
BLENDS = (0.5, 1.0)
EXCLUDE_KM = 0.3


def run():
    import torch
    torch.set_num_threads(int(THREADS))
    import backend
    from pakgeo.pipeline3 import geoclip_locator, street_retrieval
    with open(CACHE, encoding="utf-8") as f:
        rows = [r for r in map(json.loads, filter(str.strip, f)) if "ocr" in r]
    rows.sort(key=lambda r: r["set"] != "commons")                 # Commons first: it is the fair test
    done = set()
    if os.path.isfile(OUT):
        with open(OUT, encoding="utf-8") as f:
            done = {(r["set"], r["file"], r["blend"]) for r in map(json.loads, filter(str.strip, f))}
    todo = [(r, b) for r in rows for b in BLENDS if (r["set"], r["file"], b) not in done]
    print(f"{len(done)} saved, {len(todo)} to go", flush=True)
    t0 = time.time()
    for k, (r, b) in enumerate(todo):
        img = cv2.imdecode(np.fromfile(os.path.join(ROOT, "data", "eval", r["set"], "images", r["file"]), np.uint8), cv2.IMREAD_COLOR)
        geoclip_locator.ADAPTER_BLEND = b
        street_retrieval.EXCLUDE_NEAR = (r["lat"], r["lon"], EXCLUDE_KM)
        p3, loc = backend.run_pipeline3(img, os.path.join(ROOT, "data", "pakistan_sentinel2.faiss"),
                                        os.path.join(ROOT, "data", "pakistan_sentinel2_meta.parquet"),
                                        regional_style_model_dir=os.path.join(ROOT, "data", "regional_style"))
        with open(OUT, "a", encoding="utf-8") as f:
            f.write(json.dumps({"set": r["set"], "file": r["file"], "blend": b, "visual": dataclasses.asdict(p3),
                                "locatability": float(loc)}, default=float) + "\n")
        if k % 10 == 0:
            print(f"  {k + 1}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


def report():
    from cache_pipeline_outputs import to_output
    from pakgeo.common import haversine_km
    from pakgeo.common.regions import province_of
    from pakgeo.fusion.fusion_engine import run_fusion
    with open(CACHE, encoding="utf-8") as f:
        base = {(r["set"], r["file"]): r for r in map(json.loads, filter(str.strip, f)) if "ocr" in r}
    runs = {0.0: {k: (r["visual"], r["locatability"]) for k, r in base.items()}}
    with open(OUT, encoding="utf-8") as f:
        for r in map(json.loads, filter(str.strip, f)):
            runs.setdefault(r["blend"], {})[(r["set"], r["file"])] = (r["visual"], r["locatability"])
    out = {}
    for s in ("commons", "mapillary"):
        keys = [k for k in base if k[0] == s and all(k in runs[b] for b in runs)]
        if not keys:
            continue
        per = {}
        for b in sorted(runs):
            res = []
            for k in keys:
                vis, loc = runs[b][k]
                geo = run_fusion([to_output(base[k]["ocr"]), to_output(vis)], locatability_score=loc)
                c = geo.ranked_candidates[:3]
                r = base[k]
                if not c:
                    res.append((np.inf, False, False, r["province"]))
                    continue
                res.append((float(haversine_km(r["lat"], r["lon"], *c[0].coords)), province_of(*c[0].coords) == r["province"],
                            any(province_of(*x.coords) == r["province"] for x in c), r["province"]))
            e = np.array([x[0] for x in res])
            per[str(b)] = {"n": len(res), "median_km": round(float(np.median(e)), 1), "within_25km": round(100 * float(np.mean(e < 25)), 1),
                           "within_100km": round(100 * float(np.mean(e < 100)), 1),
                           "province": round(100 * float(np.mean([x[1] for x in res])), 1),
                           "province_top3": round(100 * float(np.mean([x[2] for x in res])), 1),
                           "by_province": {pv: round(100 * float(np.mean([x[1] for x in res if x[3] == pv])), 1)
                                           for pv in sorted({x[3] for x in res})}}
            if b != 0.0:
                ref = per_res0
                per[str(b)]["province_fixed"] = sum(x[1] and not y[1] for x, y in zip(res, ref))
                per[str(b)]["province_broken"] = sum(y[1] and not x[1] for x, y in zip(res, ref))
            else:
                per_res0 = res
            print(s, "blend", b, {k: v for k, v in per[str(b)].items() if k != "by_province"})
            print("    by province:", per[str(b)]["by_province"])
        out[s] = per
    with open(os.path.join(ROOT, "data", "eval", "adapter_blend_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    report() if "--report" in sys.argv else run()
