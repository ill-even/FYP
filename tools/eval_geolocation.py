"""Evaluates the geolocation engine (Pipelines 2 and 3 + fusion, no forensic modules) on an independent test set.

    python tools/eval_geolocation.py mapillary [--limit N]     data/eval/mapillary (tools/build_eval_sets.py)
    python tools/eval_geolocation.py commons   [--limit N]     data/eval/commons   (notebooks/05_commons_eval_set.ipynb)

Street-index photos within 300 m of each test photo are hidden while it is evaluated, so street retrieval has to
recognise the area, not find the same road. Reports, overall and per province: median error, share within 1, 25 and 100 km and province accuracy of the top
candidate, plus the province accuracy of the best of the top 3 candidates (what the analyst sees in the list).
Output: data/eval/<set>/results.json (one row per photo + the summary).
"""
import csv
import json
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("PAKGEO_DATA_DIR", os.path.join(ROOT, "data"))
EXCLUDE_KM = 0.3          # street-index photos this close to the test photo are hidden during the evaluation


def summary(rows):
    # a photo with no answer counts as a miss in every rate and as an infinite error in the median
    err = np.array([np.inf if r["err_km"] is None else r["err_km"] for r in rows])
    return {"photos": len(rows), "no_answer": int(np.isinf(err).sum()), "median_km": round(float(np.median(err)), 1),
            "within_1km": round(float(np.mean(err < 1)), 3), "within_25km": round(float(np.mean(err < 25)), 3),
            "within_100km": round(float(np.mean(err < 100)), 3),
            "province_top1": round(float(np.mean([r["province_ok"] for r in rows])), 3),
            "province_top3": round(float(np.mean([r["province_ok_top3"] for r in rows])), 3)}


def per_component(rows):
    """For each evidence source: on how many photos it produced a point, and how good its best-confidence point was."""
    out = {}
    for src in sorted({s for r in rows for s in r["components"]}):
        hits = [r["components"][src] for r in rows if src in r["components"]]
        err = np.array([h["err_km"] for h in hits])
        out[src] = {"answered": len(hits), "answered_share": round(len(hits) / len(rows), 3),
                    "median_km_when_answered": round(float(np.median(err)), 1),
                    "within_1km": round(float(np.mean(err < 1)), 3), "within_25km": round(float(np.mean(err < 25)), 3),
                    "province_ok": round(float(np.mean([h["province_ok"] for h in hits])), 3)}
    return out


def main():
    import backend
    from pakgeo.common import haversine_km
    from pakgeo.common.regions import province_of
    from pakgeo.fusion.fusion_engine import run_fusion
    from pakgeo.pipeline3 import street_retrieval
    name = sys.argv[1]
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    base = os.path.join(ROOT, "data", "eval", name)
    with open(os.path.join(base, "meta.csv"), encoding="utf-8") as f:
        items = list(csv.DictReader(f))[:limit]
    # --rerun-ocr: re-evaluates only the photos where the OCR landmark lookup produced a point, then merges them into the
    # earlier results (written to results_ocrfix.json), so a change to that lookup does not need a full run
    rerun = "--rerun-ocr" in sys.argv
    base_rows, tag = [], ""
    if rerun:
        with open(os.path.join(base, "results.json"), encoding="utf-8") as f:
            base_rows = json.load(f)["rows"]
        hit = {r["file"] for r in base_rows if "ocr/OCR_OSM_LANDMARK" in r["components"]}
        items = list({it["file"]: it for it in items if it["file"] in hit}.values())
        tag = "_ocrfix"
    partial = os.path.join(base, f"results{tag}_partial.jsonl")      # one line per photo, so a stopped run resumes
    rows = []
    if os.path.isfile(partial):
        with open(partial, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        print(f"resuming: {len(rows)} photos already evaluated", flush=True)
    done, t0 = {r["file"] for r in rows}, time.time()
    for k, it in enumerate(items):
        path = os.path.join(base, "images", it["file"])
        if it["file"] in done or not os.path.isfile(path):
            continue
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        street_retrieval.EXCLUDE_NEAR = (float(it["lat"]), float(it["lon"]), EXCLUDE_KM)
        gated, _, _ = backend.run_pipeline2_dual(img, None)
        p3, loc = backend.run_pipeline3(img, os.path.join(ROOT, "data", "pakistan_sentinel2.faiss"),
                                        os.path.join(ROOT, "data", "pakistan_sentinel2_meta.parquet"),
                                        regional_style_model_dir=os.path.join(ROOT, "data", "regional_style"))
        geo = run_fusion([gated, p3], locatability_score=loc)
        lat, lon = float(it["lat"]), float(it["lon"])
        cands = geo.ranked_candidates[:3]
        components = {}
        for pipe in (gated, p3):
            for c in sorted(pipe.candidates, key=lambda c: c.confidence):      # the most confident point of a source wins
                components[f"{pipe.pipeline}/{c.source}"] = {
                    "err_km": float(haversine_km(lat, lon, c.lat, c.lon)), "confidence": float(c.confidence),
                    "province_ok": province_of(c.lat, c.lon) == it["province"]}
        row = {"file": it["file"], "province": it["province"], "lat": lat, "lon": lon, "pred_lat": None, "pred_lon": None,
               "err_km": None, "province_ok": False, "province_ok_top3": False, "source": None, "locatability": loc,
               "pipelines_ran": {"ocr": bool(gated.ran), "visual": bool(p3.ran)}, "components": components}
        if cands:
            top = cands[0]
            row.update(pred_lat=top.coords[0], pred_lon=top.coords[1], err_km=float(haversine_km(lat, lon, *top.coords)),
                       province_ok=province_of(*top.coords) == it["province"],
                       province_ok_top3=any(province_of(*c.coords) == it["province"] for c in cands),
                       source=top.evidence_chain[0][:120])
        rows.append(row)
        with open(partial, "a", encoding="utf-8") as f:
            f.write(json.dumps(rows[-1]) + "\n")
        if k % 10 == 0:
            print(f"  {k}/{len(items)} ({time.time() - t0:.0f}s) running {summary(rows)}", flush=True)
    if rerun:
        merged = {r["file"]: r for r in base_rows}
        merged.update({r["file"]: r for r in rows})
        rows = list(merged.values())
    out = {"set": name, "overall": summary(rows), "per_component": per_component(rows),
           "per_province": {pv: summary([r for r in rows if r["province"] == pv]) for pv in sorted({r["province"] for r in rows})},
           "rows": rows}
    with open(os.path.join(base, f"results{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out["overall"]))
    for src, s in out["per_component"].items():
        print(f"  {src:40s} {s}")
    for pv, s in out["per_province"].items():
        print(f"  {pv:28s} {s}")


if __name__ == "__main__":
    main()
