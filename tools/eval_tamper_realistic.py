"""Tamper localisation on everyday edits (tools/eval_forensics.py only has the hardest splice: both copies re-saved at
the same quality, so nothing but the pasted content differs).

Per genuine photo (Wikimedia Commons test photos, resized to <= 2048 px), three files, all saved as JPEG quality 92
(a typical phone / Photoshop "high" export):
  control      the photo, unedited
  paste_web    a patch (5-15% of the area) of another photo that had been saved at quality 60-75 first, like a picture
               taken from the web, pasted at a random spot
  remove       a rectangle (4-10%) erased with OpenCV inpainting, like an object-removal tool
Every file goes through forensics_engine.pipeline.run_forensics (the call the app makes). Scored: was an edit flagged
(ELA mask, EDIT-LOC, Gap X3 HIGH), and does the flagged area sit on the edit (share of the ELA mask inside the edited
box; EDIT-LOC region overlapping the box).

    python tools/eval_tamper_realistic.py run [N]     resumable -> data/eval/tamper_realistic/results.jsonl
    python tools/eval_tamper_realistic.py report      -> data/eval/tamper_realistic_results.json
"""
import glob
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "data", "eval", "tamper_realistic")
RESULTS = os.path.join(OUT, "results.jsonl")
SEED = 20261227


def _read(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)


def _jpeg(img, q):
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(q)])[1], cv2.IMREAD_COLOR)


def _box(h, w, rng, lo, hi):
    area = rng.uniform(lo, hi) * h * w
    ar = rng.uniform(0.6, 1.6)
    bh, bw = int(min(h * 0.8, np.sqrt(area / ar))), int(min(w * 0.8, np.sqrt(area * ar)))
    y, x = int(rng.integers(0, h - bh)), int(rng.integers(0, w - bw))
    return x, y, x + bw, y + bh


def prepare(n):
    rng = np.random.default_rng(SEED)
    srcs = sorted(glob.glob(os.path.join(ROOT, "data", "eval", "commons", "images", "*")))
    rng.shuffle(srcs)
    os.makedirs(OUT, exist_ok=True)
    items, k = [], 0
    for p in srcs:
        if k >= n:
            break
        img = _read(p)
        if img is None or min(img.shape[:2]) < 400:
            continue
        s = 2048 / max(img.shape[:2])
        if s < 1:
            img = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
        donor = _read(srcs[-1 - k])
        if donor is None:
            continue
        h, w = img.shape[:2]
        cases = {"control": (img, None)}
        x0, y0, x1, y1 = _box(h, w, rng, 0.05, 0.15)
        patch = _jpeg(cv2.resize(donor, (x1 - x0, y1 - y0)), rng.integers(60, 76))
        pasted = img.copy()
        pasted[y0:y1, x0:x1] = patch
        cases["paste_web"] = (pasted, (x0, y0, x1, y1))
        x0, y0, x1, y1 = _box(h, w, rng, 0.04, 0.10)
        m = np.zeros((h, w), np.uint8)
        m[y0:y1, x0:x1] = 255
        cases["remove"] = (cv2.inpaint(img, m, 7, cv2.INPAINT_TELEA), (x0, y0, x1, y1))
        for name, (im, box) in cases.items():
            f = os.path.join(OUT, f"{k:03d}_{name}.jpg")
            cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(f)
            items.append({"file": os.path.relpath(f, ROOT), "case": name, "box": box, "src": os.path.basename(p)})
        k += 1
    json.dump(items, open(os.path.join(OUT, "manifest.json"), "w"), indent=1)
    return items


def run(n=30):
    import torch
    torch.set_num_threads(4)
    from forensics_engine.pipeline import run_forensics
    man = os.path.join(OUT, "manifest.json")
    items = json.load(open(man)) if os.path.isfile(man) else prepare(n)
    done = {json.loads(l)["file"] for l in open(RESULTS, encoding="utf-8")} if os.path.isfile(RESULTS) else set()
    for k, it in enumerate(items):
        if it["file"] in done:
            continue
        r = run_forensics(os.path.join(ROOT, it["file"]))
        rep, mo = r["forensic_report"], r["module_outputs"]
        ela = mo.get("ela") or {}
        mask = (ela.get("tamper_mask") > 0) if ela.get("tamper_mask") is not None else None
        loc = rep.get("localisation_verdict") or {}
        row = dict(it, ela_flag=bool(ela.get("localization_reliable") and mask is not None and mask.mean() >= 0.005),
                   ela_cov=None if mask is None else float(mask.mean()), editloc_found=bool(loc.get("edit_found")),
                   editloc_regions=loc.get("regions") or [],
                   gap_top=max([f["priority"] for f in rep["analyst_priority_flags"]],
                               key=["INFO", "LOW", "MEDIUM", "HIGH"].index, default=None),
                   ai=rep["aigi_verdict"]["verdict"] if rep.get("aigi_verdict") else None)
        if it["box"] and mask is not None:
            x0, y0, x1, y1 = it["box"]
            inside = mask[y0:y1, x0:x1].sum()
            row["ela_mask_in_box"] = float(inside / max(1, mask.sum()))
            row["ela_box_covered"] = float(mask[y0:y1, x0:x1].mean())
        if it["box"]:
            x0, y0, x1, y1 = it["box"]
            hit = False
            for a0, b0, a1, b1 in row["editloc_regions"]:
                ix = max(0, min(x1, a1) - max(x0, a0)) * max(0, min(y1, b1) - max(y0, b0))
                hit |= ix > 0.25 * min((x1 - x0) * (y1 - y0), (a1 - a0) * (b1 - b0))
            row["editloc_on_box"] = hit
        with open(RESULTS, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=float) + "\n")
        print(f"  {k + 1}/{len(items)} {it['case']}", flush=True)
    print("RUN DONE", flush=True)


def report():
    rows = [json.loads(l) for l in open(RESULTS, encoding="utf-8")]
    out = {}
    for c in ("control", "paste_web", "remove"):
        rs = [r for r in rows if r["case"] == c]
        if not rs:
            continue
        pct = lambda f: round(100 * float(np.mean([bool(f(r)) for r in rs])), 1)
        d = {"n": len(rs), "ela_flag_pct": pct(lambda r: r["ela_flag"]), "editloc_flag_pct": pct(lambda r: r["editloc_found"]),
             "either_flag_pct": pct(lambda r: r["ela_flag"] or r["editloc_found"]),
             "gap_high_pct": pct(lambda r: r["gap_top"] == "HIGH"), "ai_flag_pct": pct(lambda r: r["ai"] == "AI_GENERATED")}
        if c != "control":
            fl = [r for r in rs if r["ela_flag"]]
            d["ela_flagged_mask_in_box_median"] = round(float(np.median([r["ela_mask_in_box"] for r in fl])), 3) if fl else None
            d["ela_on_edit_pct"] = pct(lambda r: r["ela_flag"] and r.get("ela_mask_in_box", 0) >= 0.5)
            d["editloc_on_edit_pct"] = pct(lambda r: r.get("editloc_on_box"))
            d["either_on_edit_pct"] = pct(lambda r: (r["ela_flag"] and r.get("ela_mask_in_box", 0) >= 0.5) or r.get("editloc_on_box"))
        out[c] = d
    json.dump(out, open(os.path.join(ROOT, "data", "eval", "tamper_realistic_results.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 30)
    else:
        report()
