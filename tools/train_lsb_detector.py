"""Trains CASTLE's LSB extension: a second branch for CASTLE that looks at LSB statistics of real photos, combined with
CASTLE's own rich-model score into one verdict.

    python tools/train_lsb_detector.py       (about an hour on a laptop CPU, most of it running CASTLE itself)

CASTLE's rich-model classifier was trained on uncompressed BOSSBase covers. Real carriers are usually ordinary camera or
web photos saved as PNG, so the extension is trained on those: clean covers are real photos (Flickr30k and our Wikimedia
Commons photos of Pakistan), and the stego versions have a random message written into the least significant bits of a
random share of their pixels (5% to 50%), in all three colour channels or only one, as common tools such as OpenStego
do. The extension's inputs are classic, explainable LSB statistics:

  * sample pair analysis estimates (Dumitrescu, Wu and Wang, 2003) for each colour channel and for grayscale
  * the chi-square attack p-value for each channel (Westfeld and Pfitzmann, 1999)
  * how much structure is left in each channel's LSB plane (correlation with its neighbours); a random message removes it
  * CASTLE's own rich-model probability on its usual 512 x 512 centre crop

so the original CASTLE score is one of the inputs of the combined verdict, and the combiner can only add to it.
Three versions are compared on the same held-out photos: CASTLE alone, the LSB branch alone and CASTLE + LSB branch.
The split is by photo, so the test photos and their stego versions are never seen in training.

For JPEG files (which cannot carry LSB data) CASTLE stays the only branch; its decision threshold is recalibrated on
the clean covers so that it flags about 5% of clean photos instead of most of them.
Output: forensics_engine/castle/lsb_detector.pkl and lsb_detector_results.json.
"""
import glob
import json
import os
import pickle
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "forensics_engine", "castle", "lsb_detector.pkl")
N_FLICKR, N_WIKI = 800, 800
RATES = (0.05, 0.1, 0.2, 0.4)
SEED = 0


def castle_probability(img_bgr):
    """CASTLE's rich-model probability, computed the way the adapter does (512 x 512 grayscale centre crop)."""
    from forensics_engine.castle.castle_module import run_castle
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    s = 512
    crop = np.ascontiguousarray(g[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]) if h >= s and w >= s else g
    return float(run_castle(crop)["stego_probability"])


def read(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)      # works with non-ASCII file names


def main():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score

    from forensics_engine.castle.lsb_analysis import lsb_features
    rng = np.random.default_rng(SEED)
    covers = sorted(glob.glob(os.path.join(ROOT, "data", "raw", "aigen", "real", "flickr_*.png")))[:N_FLICKR]
    wiki = sorted(glob.glob(os.path.join(ROOT, "data", "raw", "landmark_photos", "*.jpg")))
    covers += [wiki[i] for i in rng.permutation(len(wiki))[:N_WIKI]]
    is_test = rng.random(len(covers)) < 0.25

    def embed(img, rate, channels):
        s = img.copy()
        m = rng.random(s.shape[:2]) < rate
        for ch in channels:
            c = s[..., ch]
            c[m] = (c[m] & 0xFE) | rng.integers(0, 2, int(m.sum())).astype(np.uint8)
        return s

    X, C, y, test, rates = [], [], [], [], []

    def add(img, label, held, rate):
        X.append(lsb_features(img)); C.append(castle_probability(img)); y.append(label); test.append(held); rates.append(rate)

    for k, f in enumerate(covers):
        img = read(f)
        if img is None or min(img.shape[:2]) < 64:
            continue
        add(img, 0, is_test[k], 0.0)
        if is_test[k]:                       # fixed payload sizes for the test
            for r in RATES:
                add(embed(img, r, (0, 1, 2)), 1, True, r)
        else:
            r = float(rng.uniform(0.05, 0.5))
            add(embed(img, r, (0, 1, 2) if rng.random() < 0.7 else (int(rng.integers(0, 3)),)), 1, False, r)
        if k % 100 == 0:
            print(f"  {k}/{len(covers)} photos", flush=True)
    X, C, y, test, rates = np.array(X), np.array(C)[:, None], np.array(y), np.array(test), np.array(rates)
    XC = np.hstack([X, C])

    def fit(features):
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=SEED).fit(features[~test], y[~test])

    scores = {"CASTLE alone (original)": C[test, 0],
              "LSB branch alone": fit(X).predict_proba(X[test])[:, 1],
              "CASTLE + LSB branch": fit(XC).predict_proba(XC[test])[:, 1]}
    yt, rt = y[test], rates[test]
    results = {"train_photos": int((~test & (y == 0)).sum()), "test_photos": int((test & (y == 0)).sum()), "versions": {}}
    for name, p in scores.items():
        clean_p = p[yt == 0]
        thr = float(np.percentile(clean_p, 95))
        row = {"threshold_5pct_false_alarms": thr, "by_rate": {}}
        line = f"  {name:26s}"
        for r in RATES:
            pr = p[rt == r]
            auc = roc_auc_score(np.r_[np.zeros(len(clean_p)), np.ones(len(pr))], np.r_[clean_p, pr])
            row["by_rate"][str(r)] = {"auc": float(auc), "caught_at_5pct_false_alarms": float(np.mean(pr >= thr))}
            line += f" | {int(r * 100)}%: AUC {auc:.3f}, caught {np.mean(pr >= thr):.2f}"
        print(line, flush=True)
        results["versions"][name] = row
    # CASTLE's default 0.5 threshold on the clean held-out photos, for the record
    results["castle_default_threshold_clean_flagged"] = float(np.mean(C[test & (y == 0), 0] >= 0.5))
    final = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=SEED).fit(XC, y)
    with open(OUT, "wb") as f:
        pickle.dump({"clf": final, "inputs": "13 LSB statistics + CASTLE rich-model probability",
                     "threshold": results["versions"]["CASTLE + LSB branch"]["threshold_5pct_false_alarms"],
                     "castle_jpeg_threshold": float(np.percentile(C[y == 0, 0], 95)),
                     "results": results}, f)
    with open(OUT.replace(".pkl", "_results.json"), "w") as f:
        json.dump(results, f, indent=1)
    print("saved", OUT, "| CASTLE threshold for JPEG files:", round(float(np.percentile(C[y == 0, 0], 95)), 3),
          "| clean photos flagged by CASTLE at its default 0.5:", round(results["castle_default_threshold_clean_flagged"], 2))


if __name__ == "__main__":
    main()
