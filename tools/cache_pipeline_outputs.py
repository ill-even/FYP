"""Runs Pipelines 2 and 3 once per evaluation photo and saves their full outputs (every candidate point with coordinates,
region priors, locatability), so fusion changes can be replayed with the real run_fusion in seconds instead of
re-running every model.

    python tools/cache_pipeline_outputs.py              resumable; data/eval/cache/outputs.jsonl, one line per photo
    python tools/cache_pipeline_outputs.py --check      replays the saved outputs through run_fusion and confirms the
                                                         top answer matches the one the full evaluation recorded

Runs at the lowest Windows priority on 4 threads, so the PC stays usable (games and other programs come first).
Photos: Mapillary (220) and the Commons ground photos (orbit shots left out), alternating so a partial run covers both.
Street-index photos within 300 m of each test photo are hidden, as in tools/eval_geolocation.py.
"""
import csv
import ctypes
import dataclasses
import json
import os
import sys
import time

THREADS = "4"
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, THREADS)
if os.name == "nt":                                    # IDLE_PRIORITY_CLASS: only uses CPU time nothing else wants
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("PAKGEO_DATA_DIR", os.path.join(ROOT, "data"))
OUT = os.path.join(ROOT, "data", "eval", "cache", "outputs.jsonl")
EXCLUDE_KM = 0.3


def photo_list():
    lists = []
    for s in ("mapillary", "commons"):
        with open(os.path.join(ROOT, "data", "eval", s, "meta.csv"), encoding="utf-8") as f:
            seen, items = set(), []
            for m in csv.DictReader(f):
                if m["file"] in seen or "File:ISS" in (m.get("credit") or ""):
                    continue
                seen.add(m["file"])
                items.append({"set": s, "file": m["file"], "province": m["province"], "lat": float(m["lat"]), "lon": float(m["lon"])})
        lists.append(items)
    out = []
    for i in range(max(map(len, lists))):              # alternate the two sets
        out += [l[i] for l in lists if i < len(l)]
    return out


def to_output(d):
    from pakgeo.common.types import LocationCandidate, PipelineOutput, RegionPrior
    return PipelineOutput(pipeline=d["pipeline"], ran=d["ran"], regions_excluded=d["regions_excluded"], notes=d["notes"],
                          candidates=[LocationCandidate(**c) for c in d["candidates"]],
                          region_priors=[RegionPrior(**p) for p in d["region_priors"]])


def run():
    import torch
    torch.set_num_threads(int(THREADS))
    import backend
    from pakgeo.pipeline3 import street_retrieval
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    done = set()
    if os.path.isfile(OUT):
        with open(OUT, encoding="utf-8") as f:
            done = {(r["set"], r["file"]) for r in map(json.loads, filter(str.strip, f))}
    items = photo_list()
    print(f"{len(done)} already saved, {len(items) - len(done)} to go", flush=True)
    t0, n = time.time(), 0
    for it in items:
        if (it["set"], it["file"]) in done:
            continue
        path = os.path.join(ROOT, "data", "eval", it["set"], "images", it["file"])
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR) if os.path.isfile(path) else None
        row = dict(it)
        if img is None:
            row["error"] = "unreadable"
        else:
            street_retrieval.EXCLUDE_NEAR = (it["lat"], it["lon"], EXCLUDE_KM)
            t = time.time()
            gated, ungated, _ = backend.run_pipeline2_dual(img, None)
            p3, loc = backend.run_pipeline3(img, os.path.join(ROOT, "data", "pakistan_sentinel2.faiss"),
                                            os.path.join(ROOT, "data", "pakistan_sentinel2_meta.parquet"),
                                            regional_style_model_dir=os.path.join(ROOT, "data", "regional_style"))
            row.update(ocr=dataclasses.asdict(gated), visual=dataclasses.asdict(p3), locatability=float(loc),
                       seconds=round(time.time() - t, 1))
        with open(OUT, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=float) + "\n")
        n += 1
        if n % 5 == 1:
            print(f"  {len(done) + n}/{len(items)} saved ({time.time() - t0:.0f}s this session)", flush=True)
    print("cache complete", flush=True)


def check():
    from pakgeo.common import haversine_km
    from pakgeo.fusion.fusion_engine import run_fusion
    with open(OUT, encoding="utf-8") as f:
        rows = [r for r in map(json.loads, filter(str.strip, f)) if "ocr" in r]
    ref = {}
    for s in ("mapillary", "commons"):
        with open(os.path.join(ROOT, "data", "eval", s, "results_ocrfix.json"), encoding="utf-8") as f:
            ref.update({(s, r["file"]): r for r in json.load(f)["rows"]})
    same = close = 0
    for r in rows:
        geo = run_fusion([to_output(r["ocr"]), to_output(r["visual"])], locatability_score=r["locatability"])
        top = geo.ranked_candidates[0].coords if geo.ranked_candidates else None
        e = ref.get((r["set"], r["file"]))
        if top and e and e["pred_lat"] is not None:
            d = haversine_km(top[0], top[1], e["pred_lat"], e["pred_lon"])
            same += d < 0.01
            close += d < 25
    print(f"replayed {len(rows)} photos: top answer identical to the full evaluation on {same}, within 25 km on {close}")


if __name__ == "__main__":
    check() if "--check" in sys.argv else run()
