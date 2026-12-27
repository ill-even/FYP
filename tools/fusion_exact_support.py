"""Design note 7 of pakgeo/fusion/fusion_engine.py (a GeoCLIP region supports the exact sign/GPS place inside it),
measured with the real run_fusion on the saved pipeline outputs of the 417 evaluation photos
(data/eval/cache/outputs.jsonl, tools/cache_pipeline_outputs.py), switched off and on.

    python tools/fusion_exact_support.py      -> data/eval/fusion_exact_support.json
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _po(d):
    from pakgeo.common import LocationCandidate, PipelineOutput, RegionPrior
    cands = [LocationCandidate(c["lat"], c["lon"], c["confidence"], c["source"], c.get("evidence", ""),
                               radius_km=c.get("radius_km", 1.0)) for c in d.get("candidates", [])]
    pri = [RegionPrior(p["region_name"], p["confidence"], p["source"], p.get("evidence", "")) for p in d.get("region_priors", [])]
    return PipelineOutput(d["pipeline"], ran=d.get("ran", True), candidates=cands, region_priors=pri)


def main():
    from pakgeo.common.geo import haversine_km
    from pakgeo.fusion import fusion_engine as fe
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "data", "eval", "cache", "outputs.jsonl"), encoding="utf-8")]
    res = {}
    changed = []
    for flag in (False, True):
        fe.SUPPORT_EXACT = flag
        errs, top5 = [], []
        for r in rows:
            outs = [_po(r[k]) for k in ("metadata", "ocr", "visual") if isinstance(r.get(k), dict)]
            g = fe.run_fusion(outs, locatability_score=r.get("locatability", 1.0) or 1.0)
            cs = g.ranked_candidates
            e = [haversine_km(c.coords[0], c.coords[1], r["lat"], r["lon"]) for c in cs] or [np.inf]
            errs.append(e[0])
            top5.append(min(e))
            if flag:
                r["_on"] = e[0]
            else:
                r["_off"] = e[0]
        errs = np.array(errs)
        top5 = np.array(top5)
        res["on" if flag else "off"] = {"n": len(rows), "median_km": round(float(np.median(errs)), 1),
                                         "top1_within_1km": round(100 * float(np.mean(errs <= 1)), 1),
                                         "top1_within_5km": round(100 * float(np.mean(errs <= 5)), 1),
                                         "top1_within_25km": round(100 * float(np.mean(errs <= 25)), 1),
                                         "top5_within_5km": round(100 * float(np.mean(top5 <= 5)), 1)}
    for r in rows:
        if abs(r["_on"] - r["_off"]) > 0.5:
            changed.append({"set": r["set"], "file": r["file"], "top1_err_off_km": round(r["_off"], 1),
                            "top1_err_on_km": round(r["_on"], 1)})
    res["changed_photos"] = changed
    fe.SUPPORT_EXACT = True
    json.dump(res, open(os.path.join(ROOT, "data", "eval", "fusion_exact_support.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
