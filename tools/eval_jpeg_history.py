"""Tests forensics_engine/ela/jpeg_history.py (compression history shown on the report card) against ELA's old estimate.

Ground truth is made, not guessed: each of the 120 genuine Mapillary/Commons photos of the forensic set is halved in size
(INTER_AREA), which wipes out its old 8x8 JPEG grid, then cropped to at most 1024 px and saved as
  never      PNG, never JPEG-compressed                     expected: 0 saves
  single     one JPEG save at Q1                             expected: 1 save, no earlier quality
  double     JPEG at Q1, then JPEG at Q2 > Q1                expected: 2 saves, earlier quality Q1 (+-2)
  double_hi  JPEG at Q1, then JPEG at Q2 < Q1                ghost theory says the earlier save is NOT visible; reported only
  png_of_jpeg JPEG at Q1, then saved as PNG                  expected: earlier quality Q1 (+-2)
Q1 and Q2 are picked per photo from a hash of its name. EMPTY_RATIO is tuned on photos with an even index and the
numbers below are reported on the odd ones.

  python tools/eval_jpeg_history.py      -> data/eval/jpeg_history_results.json
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
WORK = os.path.join(ROOT, "data", "eval", "jpeg_history")
OUT = os.path.join(ROOT, "data", "eval", "jpeg_history_results.json")
DEPTHS = [0.10, 0.20, 0.30, 0.35, 0.40, 0.50, 0.60]     # empty-bin ratio thresholds tried on the tuning half


def h(name, k):
    return int(hashlib.md5(f"{name}:{k}".encode()).hexdigest(), 16)


def build():
    with open(os.path.join(ROOT, "data", "eval", "forensics", "manifest.json")) as f:
        srcs = [os.path.join(ROOT, x["path"]) for x in json.load(f) if x["case"] == "genuine" and x["group"] in ("mapillary", "commons")]
    cases = []
    for i, p in enumerate(srcs):
        name = os.path.splitext(os.path.basename(p))[0]
        img = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
        img = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA)
        img = img[: min(1024, img.shape[0]), : min(1024, img.shape[1])]
        q1 = [55, 62, 70, 78][h(name, 1) % 4]
        q2 = min(97, q1 + [10, 15, 20][h(name, 2) % 3])
        q2lo = max(50, q1 - 12)
        d = os.path.join(WORK, name)
        os.makedirs(d, exist_ok=True)

        def jpg(im, q):
            return cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)

        def save(fn, im, q=None):
            path = os.path.join(d, fn)
            if not os.path.isfile(path):
                ext = ".jpg" if q else ".png"
                buf = cv2.imencode(ext, im, [cv2.IMWRITE_JPEG_QUALITY, q] if q else [])[1]
                buf.tofile(path)
            return path

        split = "tune" if i % 2 == 0 else "test"
        cases += [
            {"split": split, "kind": "never", "path": save("never.png", img), "q1": None},
            {"split": split, "kind": "single", "path": save(f"single_q{q1}.jpg", img, q1), "q1": q1},
            {"split": split, "kind": "double", "path": save(f"double_q{q1}_q{q2}.jpg", jpg(img, q1), q2), "q1": q1, "q2": q2},
            {"split": split, "kind": "double_hi", "path": save(f"doublehi_q{q1}_q{q2lo}.jpg", jpg(img, q1), q2lo), "q1": q1, "q2": q2lo},
            {"split": split, "kind": "png_of_jpeg", "path": save(f"png_of_q{q1}.png", jpg(img, q1)), "q1": q1},
        ]
    return cases


def correct(c, r):
    near = lambda qs: any(abs(q - c["q1"]) <= 2 for q in qs)
    if c["kind"] == "never":
        return r["saves"] == 0 and not r["earlier_qualities"]
    if c["kind"] == "single":
        return r["saves"] == 1 and not r["earlier_qualities"] and abs((r["file_quality"] or -99) - c["q1"]) <= 1
    if c["kind"] == "double":
        return r["saves"] >= 2 and near(r["earlier_qualities"])
    if c["kind"] == "png_of_jpeg":
        return near(r["earlier_qualities"])
    return None


def main():
    from forensics_engine.ela import jpeg_history as jh
    from forensics_engine.ela.ela_module import run_aech_ela_core
    cases = build()
    old_cache = os.path.join(WORK, "_old_ela_hops.json")
    old_hops_by = json.load(open(old_cache)) if os.path.isfile(old_cache) else {}
    prepared = []
    for n, c in enumerate(cases, 1):
        img = cv2.imdecode(np.fromfile(c["path"], dtype=np.uint8), cv2.IMREAD_COLOR)
        table = jh._read_table(c["path"])
        own = None if table is None else jh.table_quality(table)
        if table is not None:
            coefs = jh._dct_coefs(jh._aligned_gray(img))
        else:          # lossless: pick the grid offset once (threshold-free: best ratio), then judge it at every threshold
            _, _, g = jh.earlier_quality_any_grid(jh._crop_gray(img))
            coefs = jh._dct_coefs(g)
        if c["path"] not in old_hops_by:
            old_hops_by[c["path"]] = run_aech_ela_core(img)[1]["estimated_hop_count"]
        prepared.append((c, own, table, coefs, old_hops_by[c["path"]]))
        if n % 100 == 0:
            print(f"{n}/{len(cases)}", flush=True)
    json.dump(old_hops_by, open(old_cache, "w"))

    def evaluate(depth, split):
        res = {}
        for c, own, table, coefs, old_hops in prepared:
            if c["split"] != split:
                continue
            q1, _ = jh.earlier_quality(coefs, table, depth)
            earlier = [q1] if q1 is not None and (own is None or abs(q1 - own) > jh.NEAR_OWN_QF) else []
            saves = (1 if own is not None else 0) + len(earlier)
            r = {"saves": saves, "earlier_qualities": earlier, "file_quality": own}
            k = res.setdefault(c["kind"], {"n": 0, "correct": 0, "old_ela_hops_ge_1": 0, "earlier_found": 0})
            k["n"] += 1
            ok = correct(c, r)
            k["correct"] += bool(ok)
            k["earlier_found"] += bool(earlier)
            k["old_ela_hops_ge_1"] += old_hops >= 1
        for k in res.values():
            k["rate"] = round(k["correct"] / k["n"], 3)
        return res

    tune = {d: evaluate(d, "tune") for d in DEPTHS}
    # pick the depth with the best balanced accuracy over the four kinds that have a right answer
    score = lambda r: np.mean([r[k]["rate"] for k in ("never", "single", "double", "png_of_jpeg")])
    best = max(DEPTHS, key=lambda d: score(tune[d]))
    test = evaluate(best, "test")
    out = {"chosen_depth": best, "tuning": {str(d): tune[d] for d in DEPTHS}, "test": test,
           "note": "rate = share with the right answer; old_ela_hops_ge_1 = ELA's old estimator reporting any history"}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print("chosen empty-bin ratio threshold", best)
    for k, v in test.items():
        print(f"  {k:12s} n={v['n']:3d} correct {100 * v['rate']:.1f}%  earlier save found {v['earlier_found']}  "
              f"old ELA any history {v['old_ela_hops_ge_1']}")


if __name__ == "__main__":
    main()
