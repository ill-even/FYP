"""Agreement and coverage corrections for street matching, tested with the real run_fusion on saved model outputs.

    python tools/fusion_agreement_experiments.py

Uses data/eval/cache/outputs.jsonl (tools/cache_pipeline_outputs.py): every candidate point of every model for 220
Mapillary and 197 Commons ground photos. Each correction only changes the confidence of street-match candidates before
the unchanged fusion runs, so it is an extension of the original fusion, not a replacement:

  agree     x(1 + a) when the street match lies in the province GeoCLIP gives at least p of its probability to
  disagree  x(1 - b) when GeoCLIP gives that much to a different province
  coverage  x(share of the street index in that province / average share) ^ -g, because 72% of the index is in Sindh,
            so a Sindh match is weaker evidence than a Balochistan one

Parameters are chosen on one half of the photos (split by a hash of the file name) and reported on the other half.
Commons is the fairer test: the street index is built from Mapillary, so it flatters street matching on Mapillary.
A correction is only worth adopting if the unseen Commons half does not get worse.
"""
import dataclasses
import hashlib
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
CACHE = os.path.join(ROOT, "data", "eval", "cache", "outputs.jsonl")


def main():
    from pakgeo.common import haversine_km
    from pakgeo.common.regions import province_of
    from pakgeo.fusion.fusion_engine import run_fusion
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    from cache_pipeline_outputs import to_output

    with open(CACHE, encoding="utf-8") as f:
        rows = [r for r in map(json.loads, filter(str.strip, f)) if "ocr" in r]
    for r in rows:
        r["tune"] = int(hashlib.md5(r["file"].encode()).hexdigest(), 16) % 2 == 0
        for c in r["visual"]["candidates"] + r["ocr"]["candidates"]:
            c["_prov"] = province_of(c["lat"], c["lon"])
    share = pd.read_parquet(os.path.join(ROOT, "data", "street_index", "street_meta.parquet")).province.value_counts(normalize=True)
    mean_share = 1.0 / len(share)

    def fuse(r, a, b, g, p):
        vis = json.loads(json.dumps(r["visual"]))
        priors = {q["region_name"]: q["confidence"] for q in vis["region_priors"] if q["source"] == "VISUAL_GEOCLIP_PROVINCE"}
        top_prov, top_conf = max(priors.items(), key=lambda kv: kv[1]) if priors else (None, 0.0)
        for c in vis["candidates"]:
            prov = c.pop("_prov")
            if c["source"] != "VISUAL_STREET_MATCH":
                continue
            m = 1.0
            if top_conf >= p and top_prov:
                m *= (1 + a) if prov == top_prov else (1 - b)
            if g and prov in share:
                m *= (share[prov] / mean_share) ** -g
            c["confidence"] = float(min(1.0, c["confidence"] * m))
        ocr = json.loads(json.dumps(r["ocr"]))
        for c in ocr["candidates"]:
            c.pop("_prov", None)
        return run_fusion([to_output(ocr), to_output(vis)], locatability_score=r["locatability"])

    def evaluate(sub, params):
        out = []
        for r in sub:
            geo = fuse(r, *params)
            cands = geo.ranked_candidates[:3]
            if not cands:
                out.append((np.inf, False, False))
                continue
            top = cands[0].coords
            out.append((float(haversine_km(r["lat"], r["lon"], *top)), province_of(*top) == r["province"],
                        any(province_of(*c.coords) == r["province"] for c in cands)))
        return out

    def summary(res):
        e = np.array([x[0] for x in res])
        return {"n": len(res), "median_km": round(float(np.median(e)), 1), "within_25km": round(100 * float(np.mean(e < 25)), 1),
                "within_100km": round(100 * float(np.mean(e < 100)), 1), "province": round(100 * float(np.mean([x[1] for x in res])), 1),
                "province_top3": round(100 * float(np.mean([x[2] for x in res])), 1)}

    base = (0.0, 0.0, 0.0, 1.1)
    tune = [r for r in rows if r["tune"]]
    grid = list(itertools.product([0.0, 0.5, 1.0, 2.0], [0.0, 0.3, 0.6], [0.0, 0.25, 0.5], [0.3, 0.5]))
    scored = []
    for params in grid:
        s = summary(evaluate(tune, params))
        scored.append(((s["province"], s["province_top3"], s["within_100km"]), params, s))
    scored.sort(key=lambda x: x[0], reverse=True)
    best = scored[0][1]
    print("baseline on the tuning half:", summary(evaluate(tune, base)))
    print("best 5 on the tuning half:")
    for _, params, s in scored[:5]:
        print("  a=%.1f b=%.1f g=%.2f p=%.1f" % params, s)
    out = {"chosen": dict(zip("abgp", best)), "unseen": {}, "unseen_by_province": {}, "photo_changes": {}}
    for s in ("mapillary", "commons"):
        sub = [r for r in rows if not r["tune"] and r["set"] == s]
        r0, r1 = evaluate(sub, base), evaluate(sub, best)
        out["unseen"][s] = {"current": summary(r0), "chosen": summary(r1)}
        fixed, broken = sum(b[1] and not a[1] for a, b in zip(r0, r1)), sum(a[1] and not b[1] for a, b in zip(r0, r1))
        out["photo_changes"][s] = {"province_fixed": fixed, "province_broken": broken}
        print(f"unseen {s:10s} current {summary(r0)}")
        print(f"unseen {s:10s} chosen  {summary(r1)}   province fixed {fixed}, broken {broken}")
        for pv in sorted({r['province'] for r in sub}):
            idx = [i for i, r in enumerate(sub) if r["province"] == pv]
            a, b = summary([r0[i] for i in idx]), summary([r1[i] for i in idx])
            out["unseen_by_province"][f"{s}/{pv}"] = {"current": a, "chosen": b}
            print(f"    {pv:28s} n={a['n']:3d} province {a['province']:5.1f} -> {b['province']:5.1f}  median {a['median_km']:7.1f} -> {b['median_km']:7.1f}")
    with open(os.path.join(ROOT, "data", "eval", "fusion_agreement_experiments.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
