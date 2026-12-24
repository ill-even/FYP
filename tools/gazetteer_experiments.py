"""Tests bigger gazetteers (the GeoNames Pakistan dump, data/raw/geonames/PK.txt) on the real sign text of the
evaluation photos, with the real Pipeline 2 code and the real fusion. No model is run again.

    python tools/gazetteer_experiments.py

Inputs: data/eval/cache/ocr_detections.jsonl (tools/cache_ocr_detections.py) and data/eval/cache/outputs.jsonl (saved
visual output, locatability and ground truth). For each gazetteer variant, run_ocr_gazetteer_pipeline is replayed on the
saved OCR detections, wrapped exactly as backend.run_pipeline2_dual does, and fused with the saved visual output.
The variant "current" must reproduce the saved app results; that is checked first.

The built-in gazetteer stays: GeoNames entries are only ADDED (an extension, not a replacement). Variants are compared on
the half of the photos not used to look at failures (md5 split, same as the fusion experiments) and on both halves.
"""
import hashlib
import json
import math
import os
import re
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
os.environ.setdefault("PAKGEO_DATA_DIR", os.path.join(ROOT, "data"))
GEONAMES = os.path.join(ROOT, "data", "raw", "geonames", "PK.txt")
_SCRIPT_OK = re.compile(r"^[A-Za-z0-9\s\-'.()؀-ۿݐ-ݿ]+$")   # Latin or Urdu/Arabic script names only


def geonames_entries(kind):
    """kind: 'seats' = admin seats and places with a population figure, 'all_p' = every populated place,
    'all_p_s' = every populated place plus spots/buildings (shrines, forts, stations, mosques ...), 'adm2' = districts."""
    from pakgeo.common.gazetteer import GazetteerEntry
    out = []
    with open(GEONAMES, encoding="utf-8") as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) < 15 or c[8] != "PK":
                continue
            name, alt, lat, lon, fclass, fcode = c[1], c[3], float(c[4]), float(c[5]), c[6], c[7]
            pop = int(c[14]) if c[14].isdigit() else 0
            alts = tuple(a for a in (alt.split(",") if alt else ()) if a and _SCRIPT_OK.match(a))
            if fclass == "A" and fcode == "ADM2" and kind in ("adm2",):
                out.append(GazetteerEntry(name, "DISTRICT", lat, lon, 40.0, 0.6, alts))
                continue
            if fclass == "P":
                seat = fcode in ("PPLC", "PPLA", "PPLA2", "PPLA3") or pop > 0
                if kind == "seats" and not seat:
                    continue
                if kind in ("seats", "all_p", "all_p_s"):
                    imp = min(0.85, 0.35 + 0.08 * math.log10(pop + 1)) if seat else 0.35
                    out.append(GazetteerEntry(name, "CITY", lat, lon, 15.0 if pop > 1_000_000 else 6.0 if seat else 3.0, imp, alts))
            elif fclass == "S" and kind == "all_p_s":
                out.append(GazetteerEntry(name, "LANDMARK", lat, lon, 1.0, 0.5, alts))
    return out


def build(variants):
    from pakgeo.common.gazetteer import Gazetteer
    from pakgeo.common.pk_gazetteer_data import get_gazetteer
    base = get_gazetteer()
    known = {(e.canonical_name.lower(), round(e.lat, 1), round(e.lon, 1)) for e in base.entries}
    extra = []
    for v in variants:
        extra += [e for e in geonames_entries(v) if (e.canonical_name.lower(), round(e.lat, 1), round(e.lon, 1)) not in known]
    return Gazetteer(list(base.entries) + extra), len(extra)


def main():
    from cache_pipeline_outputs import to_output
    from pakgeo.common import PipelineOutput, haversine_km
    from pakgeo.common.regions import province_of
    from pakgeo.fusion.fusion_engine import run_fusion
    from pakgeo.pipeline2.ocr_gazetteer_pipeline import run_ocr_gazetteer_pipeline

    with open(os.path.join(ROOT, "data", "eval", "cache", "outputs.jsonl"), encoding="utf-8") as f:
        base = {(r["set"], r["file"]): r for r in map(json.loads, filter(str.strip, f)) if "ocr" in r}
    with open(os.path.join(ROOT, "data", "eval", "cache", "ocr_detections.jsonl"), encoding="utf-8") as f:
        dets = {(r["set"], r["file"]): r["detections"] for r in map(json.loads, filter(str.strip, f)) if "detections" in r}
    keys = [k for k in base if k in dets]
    print(f"{len(keys)} photos with saved OCR detections")

    def ocr_output(d, gaz):
        if not d:
            return None
        r = run_ocr_gazetteer_pipeline(None, None, gazetteer=gaz, detections=d)
        return PipelineOutput(pipeline="ocr", ran=r["ran"], candidates=r["point_candidates"],
                              region_priors=r["region_priors"], regions_excluded=False,
                              notes="; ".join(r["notes"]) if r["notes"] else None)

    def evaluate(gaz):
        res = {}
        for k in keys:
            r = base[k]
            ocr = ocr_output(dets[k], gaz) or to_output(r["ocr"])
            geo = run_fusion([ocr, to_output(r["visual"])], locatability_score=r["locatability"])
            c = geo.ranked_candidates[:3]
            top = c[0].coords if c else None
            pts = [(x, province_of(x.lat, x.lon) == r["province"], float(haversine_km(r["lat"], r["lon"], x.lat, x.lon)))
                   for x in ocr.candidates]
            res[k] = {"err": float(haversine_km(r["lat"], r["lon"], *top)) if top else np.inf,
                      "prov": bool(top) and province_of(*top) == r["province"],
                      "top3": any(province_of(*x.coords) == r["province"] for x in c),
                      "ocr_points": len(pts), "ocr_best_right": any(p[1] for p in pts),
                      "ocr_evidence": [f"{p[0].source}: {p[0].evidence} ({p[2]:.0f} km)" for p in pts][:4]}
        return res

    def summ(res, ks):
        e = np.array([res[k]["err"] for k in ks])
        return {"n": len(ks), "median_km": round(float(np.median(e)), 1), "within_25km": round(100 * float(np.mean(e < 25)), 1),
                "within_100km": round(100 * float(np.mean(e < 100)), 1),
                "province": round(100 * float(np.mean([res[k]["prov"] for k in ks])), 1),
                "province_top3": round(100 * float(np.mean([res[k]["top3"] for k in ks])), 1),
                "photos_with_ocr_point": sum(res[k]["ocr_points"] > 0 for k in ks),
                "photos_with_a_right_province_ocr_point": sum(res[k]["ocr_best_right"] for k in ks)}

    from pakgeo.common.pk_gazetteer_data import get_gazetteer
    variants = {"current": (get_gazetteer(), 0)}
    for name, parts in (("geonames_seats", ["seats"]), ("geonames_seats_districts", ["seats", "adm2"]),
                        ("geonames_all_places", ["all_p"]), ("geonames_all_places_spots", ["all_p_s"])):
        t = time.time()
        variants[name] = build(parts)
        print(f"built {name}: +{variants[name][1]} entries ({time.time() - t:.0f}s)", flush=True)

    unseen = {k for k in keys if int(hashlib.md5(k[1].encode()).hexdigest(), 16) % 2 == 1}
    out, all_res = {}, {}
    for name, (gaz, n_extra) in variants.items():
        t = time.time()
        res = evaluate(gaz)
        all_res[name] = res
        out[name] = {"extra_entries": n_extra}
        for s in ("mapillary", "commons"):
            for half, ks in (("all", [k for k in keys if k[0] == s]), ("unseen_half", [k for k in keys if k[0] == s and k in unseen])):
                out[name][f"{s}/{half}"] = summ(res, ks)
        print(f"\n{name} (+{n_extra}, {time.time() - t:.0f}s)")
        for k, v in out[name].items():
            if k != "extra_entries":
                print(f"   {k:24s} {v}")

    # sanity: the current gazetteer replayed on saved detections must reproduce the saved app answers
    ref = {}
    for s in ("mapillary", "commons"):
        with open(os.path.join(ROOT, "data", "eval", s, "results_ocrfix.json"), encoding="utf-8") as f:
            ref.update({(s, r["file"]): r for r in json.load(f)["rows"]})
    same = sum(abs(all_res["current"][k]["err"] - (ref[k]["err_km"] if ref[k]["err_km"] is not None else np.inf)) < 0.05
               for k in keys if k in ref)
    print(f"\nreplay check: current gazetteer reproduces the saved error on {same} of {sum(k in ref for k in keys)} photos")
    out["replay_check"] = {"same": same, "of": sum(k in ref for k in keys)}

    changes = {}
    for name in variants:
        if name == "current":
            continue
        ch = []
        for k in keys:
            a, b = all_res["current"][k], all_res[name][k]
            if a["prov"] != b["prov"] or abs(a["err"] - b["err"]) > 1:
                ch.append({"photo": f"{k[0]}/{k[1]}", "province": f"{a['prov']} -> {b['prov']}",
                           "km": f"{a['err']:.0f} -> {b['err']:.0f}", "new_ocr_evidence": b["ocr_evidence"]})
        changes[name] = ch
        print(f"\n{name}: {len(ch)} photos changed, province fixed {sum(c['province'] == 'False -> True' for c in ch)}, "
              f"broken {sum(c['province'] == 'True -> False' for c in ch)}")
        for c in ch[:40]:
            print("   ", c["photo"][:60], c["province"], c["km"], "|", "; ".join(c["new_ocr_evidence"])[:220])
    out["changed_photos"] = changes
    with open(os.path.join(ROOT, "data", "eval", "gazetteer_experiments.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False, default=float)


if __name__ == "__main__":
    main()
