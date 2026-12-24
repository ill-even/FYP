"""How often does the ELA tamper mask hide useful text from OCR on GENUINE photos, in the app's real path?

    python tools/eval_ela_ocr_mask.py            resumable; data/eval/cache/ela_mask.jsonl
    python tools/eval_ela_ocr_mask.py --report   data/eval/ela_ocr_mask_results.json

In the app (desktop/engine.py) the ELA mask from run_forensics goes to backend.run_pipeline2_dual: text boxes at least
30% inside the mask are dropped from the main answer (the blue circle keeps them). The geolocation evaluations passed no
mask, so their numbers may be better than what the app shows. Every evaluation photo is unedited, so any text the mask
removes here is lost evidence, not planted evidence.

Per photo: ELA only (run_forensics with modules=("ela",)); if the mask is empty, nothing changes and the saved OCR output
is reused. Otherwise OCR is re-run with the mask and the gated and ungated outputs are fused with the saved visual output.
Runs on 4 threads; set Idle priority from PowerShell after starting (see tools/cache_pipeline_outputs.py).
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
OUT = os.path.join(ROOT, "data", "eval", "cache", "ela_mask.jsonl")


def load_cache():
    with open(CACHE, encoding="utf-8") as f:
        return [r for r in map(json.loads, filter(str.strip, f)) if "ocr" in r]


def run():
    import torch
    torch.set_num_threads(int(THREADS))
    import backend
    from forensics_engine.pipeline import run_forensics
    rows = load_cache()
    done = set()
    if os.path.isfile(OUT):
        with open(OUT, encoding="utf-8") as f:
            done = {(r["set"], r["file"]) for r in map(json.loads, filter(str.strip, f))}
    todo = [r for r in rows if (r["set"], r["file"]) not in done]
    print(f"{len(done)} saved, {len(todo)} to go", flush=True)
    t0 = time.time()
    for k, r in enumerate(todo):
        path = os.path.join(ROOT, "data", "eval", r["set"], "images", r["file"])
        row = {"set": r["set"], "file": r["file"]}
        try:
            fr = run_forensics(path, modules=("ela",))
            mask = fr["handoff"]["tamper_mask"]
            row["mask_coverage"] = float(np.mean(mask > 0)) if mask is not None else 0.0
            if mask is not None and np.any(mask):
                img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
                gated, ungated, excluded = backend.run_pipeline2_dual(img, mask)
                row.update(excluded=int(excluded), gated=dataclasses.asdict(gated), ungated=dataclasses.asdict(ungated))
            else:
                row["excluded"] = 0
        except Exception as exc:                       # record and move on; one bad file must not stop the run
            row["error"] = f"{type(exc).__name__}: {exc}"
        with open(OUT, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=float) + "\n")
        if k % 10 == 0:
            print(f"  {k + 1}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
    print("done", flush=True)


def report():
    from cache_pipeline_outputs import to_output
    from pakgeo.common import haversine_km
    from pakgeo.common.regions import province_of
    from pakgeo.fusion.fusion_engine import run_fusion
    base = {(r["set"], r["file"]): r for r in load_cache()}
    with open(OUT, encoding="utf-8") as f:
        ela = {(r["set"], r["file"]): r for r in map(json.loads, filter(str.strip, f))}

    def score(r, ocr):
        geo = run_fusion([to_output(ocr), to_output(r["visual"])], locatability_score=r["locatability"])
        if not geo.ranked_candidates:
            return np.inf, False
        top = geo.ranked_candidates[0].coords
        return float(haversine_km(r["lat"], r["lon"], *top)), province_of(*top) == r["province"]

    out = {}
    for s in ("mapillary", "commons"):
        keys = [k for k in base if k[0] == s and k in ela and "error" not in ela[k]]
        if not keys:
            continue
        masked = [k for k in keys if ela[k]["mask_coverage"] > 0]
        hit = [k for k in masked if ela[k]["excluded"] > 0]
        app, nomask, changed = [], [], []
        for k in keys:
            r, e = base[k], ela[k]
            a = score(r, e["gated"]) if e["excluded"] else score(r, r["ocr"])   # what the app answers
            b = score(r, e["ungated"]) if e["excluded"] else a                   # same photo, no mask
            app.append(a)
            nomask.append(b)
            if e["excluded"] and (abs(a[0] - b[0]) > 0.01 or a[1] != b[1]):
                changed.append({"file": k[1], "excluded_boxes": e["excluded"], "app_km": round(a[0], 1),
                                "no_mask_km": round(b[0], 1), "app_province_ok": a[1], "no_mask_province_ok": b[1]})

        def summ(res):
            e = np.array([x[0] for x in res])
            return {"median_km": round(float(np.median(e)), 1), "within_25km": round(100 * float(np.mean(e < 25)), 1),
                    "province": round(100 * float(np.mean([x[1] for x in res])), 1)}
        out[s] = {"photos": len(keys), "mask_not_empty": len(masked), "text_boxes_dropped_on": len(hit),
                  "answer_changed_on": len(changed), "app_path_with_mask": summ(app), "without_mask": summ(nomask),
                  "changed_photos": changed}
        print(s, {k: v for k, v in out[s].items() if k != "changed_photos"})
        for c in changed:
            print("   ", c)
    with open(os.path.join(ROOT, "data", "eval", "ela_ocr_mask_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    report() if "--report" in sys.argv else run()
