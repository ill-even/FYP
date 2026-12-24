"""Fast fusion experiments on saved evaluation results: no model is run again.

    python tools/fusion_experiments.py

Every row of data/eval/<set>/results_ocrfix.json stores, for each evidence source, its most confident point (error and
whether it is in the right province). A rule here picks one of those points as the answer, so a rule can be scored on
hundreds of photos in a second. The photos are split in half by a hash of the file name: thresholds are chosen on the
tuning half only and the result is reported on the other half, which the choice never saw.
Limits: only the best point of each source is stored (not its coordinates), so rules that need two sources to agree on a
place cannot be tested here; the top-3 list cannot be simulated either. A rule that wins here must be confirmed with the
real fusion on the real pipeline before it goes into the app.
Commons orbit photos (credit contains "File:ISS") are left out. The street index is also built from Mapillary, so the
Mapillary rows flatter street matching; results are reported per set.
"""
import csv
import hashlib
import itertools
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LANDMARK, STREET, GEOCLIP, SAT = "visual/VISUAL_LANDMARK", "visual/VISUAL_STREET_MATCH", "visual/VISUAL_GEOCLIP", "visual/VISUAL_SATELLITE_MATCH"
OCR = ("ocr/OCR_OSM_LANDMARK", "ocr/OCR_LANDMARK", "ocr/OCR_CITY")


def load():
    rows = []
    for s in ("mapillary", "commons"):
        base = os.path.join(ROOT, "data", "eval", s)
        with open(os.path.join(base, "meta.csv"), encoding="utf-8") as f:
            orbit = {m["file"] for m in csv.DictReader(f) if "File:ISS" in (m.get("credit") or "")}
        with open(os.path.join(base, "results_ocrfix.json"), encoding="utf-8") as f:
            for r in json.load(f)["rows"]:
                if r["file"] not in orbit:
                    r["set"] = s
                    r["tune"] = int(hashlib.md5(r["file"].encode()).hexdigest(), 16) % 2 == 0
                    rows.append(r)
    return rows


def actual(r):
    return {"err_km": np.inf if r["err_km"] is None else r["err_km"], "province_ok": r["province_ok"]}


def priority_rule(street_min, sat_min, ocr_first=True):
    """Landmark, then text (if ocr_first), then street match above street_min, satellite above sat_min, else GeoCLIP."""
    def pick(r):
        c = r["components"]
        if LANDMARK in c:
            return c[LANDMARK]
        for k in OCR:
            if ocr_first and k in c:
                return c[k]
        if STREET in c and c[STREET]["confidence"] >= street_min:
            return c[STREET]
        if SAT in c and c[SAT]["confidence"] >= sat_min:
            return c[SAT]
        if GEOCLIP in c:
            return c[GEOCLIP]
        return actual(r)
    return pick


def score(rows, pick):
    p = [pick(r) for r in rows]
    e = np.array([x["err_km"] for x in p])
    return {"n": len(rows), "median_km": round(float(np.median(e)), 1), "within_25km": round(100 * float(np.mean(e < 25)), 1),
            "within_100km": round(100 * float(np.mean(e < 100)), 1), "province": round(100 * float(np.mean([x["province_ok"] for x in p])), 1)}


def main():
    rows = load()
    tune, test = [r for r in rows if r["tune"]], [r for r in rows if not r["tune"]]
    grid_street = [0.0, 0.05, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3, 1.1]
    grid_sat = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.1]
    # objective: province accuracy, then share within 100 km (both on the tuning half, both sets together)
    best = max(itertools.product(grid_street, grid_sat),
               key=lambda g: (score(tune, priority_rule(*g))["province"], score(tune, priority_rule(*g))["within_100km"]))
    print("chosen on the tuning half: street match if confidence >=", best[0], "| satellite if confidence >=", best[1])
    rules = {"current fusion (app)": actual,
             "chosen rule": priority_rule(*best),
             "street match always beats GeoCLIP": priority_rule(0.0, 1.1),
             "GeoCLIP unless landmark/text": priority_rule(1.1, 1.1)}
    out = {"chosen": {"street_min": best[0], "sat_min": best[1]}, "results": {}}
    for half_name, half in (("tuning half", tune), ("unseen half", test)):
        for s in ("mapillary", "commons"):
            sub = [r for r in half if r["set"] == s]
            for name, rule in rules.items():
                res = score(sub, rule)
                out["results"].setdefault(half_name, {}).setdefault(s, {})[name] = res
                print(f"{half_name:12s} {s:10s} {name:36s} {res}")
    # per province on the unseen half, current vs chosen
    out["unseen_by_province"] = {}
    for s in ("mapillary", "commons"):
        for pv in sorted({r["province"] for r in test if r["set"] == s}):
            sub = [r for r in test if r["set"] == s and r["province"] == pv]
            a, b = score(sub, actual), score(sub, priority_rule(*best))
            out["unseen_by_province"][f"{s}/{pv}"] = {"current": a, "chosen": b}
            print(f"  unseen {s:10s} {pv:28s} n={a['n']:3d} province {a['province']:5.1f} -> {b['province']:5.1f} | median {a['median_km']:7.1f} -> {b['median_km']:7.1f}")
    with open(os.path.join(ROOT, "data", "eval", "fusion_experiments.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
