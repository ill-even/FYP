"""Measures AECH-ELA and EDIT-LOC on real photos and on spliced copies of the same photos, to recalibrate their decision
thresholds for real-world photos without changing the models.

    python tools/calibrate_localisers.py        (about 30-40 minutes on a laptop CPU)

Genuine photos: Flickr30k photos (data/raw/aigen/real) and the project's Test Photos. Edited photos: each genuine photo
with a rectangle (8-25% of its area) cut from another photo pasted in at a random position. Both versions are re-saved
as JPEG with the same random quality (80-95), so the only difference between them is the splice, not the compression.
Output: forensics_engine/localiser_calibration.json, with the score distributions and, for each model, the threshold
that flags at most 5% of the genuine photos.
"""
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "forensics_engine", "localiser_calibration.json")
N_FLICKR = 150
SEED = 0


def read(p):
    img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        from PIL import Image
        img = cv2.cvtColor(np.array(Image.open(p).convert("RGB")), cv2.COLOR_RGB2BGR)
    return img


def jpeg(img, q):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def splice(img, donor, rng):
    h, w = img.shape[:2]
    frac = rng.uniform(0.08, 0.25)
    rh, rw = int(h * np.sqrt(frac)), int(w * np.sqrt(frac))
    d = cv2.resize(donor, (max(w, rw + 1), max(h, rh + 1)))
    dy, dx = rng.integers(0, d.shape[0] - rh), rng.integers(0, d.shape[1] - rw)
    y, x = rng.integers(0, h - rh), rng.integers(0, w - rw)
    out = img.copy()
    out[y:y + rh, x:x + rw] = d[dy:dy + rh, dx:dx + rw]
    return out


def main():
    from forensics_engine.edit_loc import run_edit_loc
    from forensics_engine.ela import run_ela
    rng = np.random.default_rng(SEED)
    flickr = sorted(glob.glob(os.path.join(ROOT, "data", "raw", "aigen", "real", "flickr_*.png")))[-N_FLICKR:]
    tests = [f for root in ("Test Photos", "Test Photos (poor results, not for demo)")
             for d in ("Balochistan", "Islamabad", "Kashmir", "kpk", "Punjab", "Sindh") for f in glob.glob(os.path.join(ROOT, root, d, "*"))]
    paths = flickr + tests
    rows = []
    t0 = time.time()
    for k, p in enumerate(paths):
        img = read(p)
        if img is None or min(img.shape[:2]) < 128:
            continue
        donor = read(paths[(k + 7) % len(paths)])
        q = rng.integers(80, 96)
        for label, im in ((0, jpeg(img, q)), (1, jpeg(splice(img, donor, rng), q))):
            e = run_ela(im)
            l = run_edit_loc(im)
            rows.append({"path": os.path.basename(p), "label": label, "test_photo": p in tests,
                         "ela_max_window": e["cnn"]["max_window_probability"], "ela_coverage": e["mask_coverage"],
                         "ela_reliable": e["localization_reliable"], "editloc_score": l["integrity_score"]})
        if k % 20 == 0:
            print(f"  {k}/{len(paths)} photos ({time.time() - t0:.0f}s)", flush=True)
    lab = np.array([r["label"] for r in rows])
    res = {"genuine": int((lab == 0).sum()), "spliced": int((lab == 1).sum()), "rows": rows}
    from sklearn.metrics import roc_auc_score
    for key, current in (("ela_max_window", None), ("editloc_score", 0.88)):
        v = np.array([r[key] if r[key] is not None else 0.0 for r in rows])
        thr = float(np.percentile(v[lab == 0], 95))
        res[key] = {"auc": float(roc_auc_score(lab, v)), "threshold_5pct": thr,
                    "spliced_caught_at_5pct": float(np.mean(v[lab == 1] >= thr))}
        if current is not None:
            res[key].update(current_threshold=current, genuine_flagged_now=float(np.mean(v[lab == 0] >= current)),
                            spliced_caught_now=float(np.mean(v[lab == 1] >= current)))
        print(key, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in res[key].items()}, flush=True)
    cov = np.array([r["ela_coverage"] for r in rows])
    res["ela_card_flagged_now"] = {"genuine": float(np.mean(cov[lab == 0] >= 0.005)), "spliced": float(np.mean(cov[lab == 1] >= 0.005))}
    print("ELA card flagged now (coverage >= 0.5%):", res["ela_card_flagged_now"])
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
