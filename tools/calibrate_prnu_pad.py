"""Measures PRNU-PAD's real-vs-AI-processed classifier on genuine photos and AI-generated images, to recalibrate its
decision threshold for real-world photos without changing the model.

    python tools/calibrate_prnu_pad.py        (about 15-20 minutes on a laptop CPU)

Genuine: Flickr30k photos, the project's Test Photos and Wikimedia Commons photos of Pakistan. AI: images from the five
generators used for the CC-MAD extension (data/raw/aigen/fake). Output: forensics_engine/prnu/pad_calibration.json with
the score distributions and the threshold that flags at most 5% of the genuine photos.
"""
import glob
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "forensics_engine", "prnu", "pad_calibration.json")
SEED = 0


def read(p):
    img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        from PIL import Image
        img = cv2.cvtColor(np.array(Image.open(p).convert("RGB")), cv2.COLOR_RGB2BGR)
    return img


def main():
    from sklearn.metrics import roc_auc_score

    from forensics_engine.prnu import prnu_module as p
    rng = np.random.default_rng(SEED)
    real = sorted(glob.glob(os.path.join(ROOT, "data", "raw", "aigen", "real", "flickr_*.png")))[-100:]
    real += [f for root in ("Test Photos", "Test Photos (poor results, not for demo)")
             for d in ("Balochistan", "Islamabad", "Kashmir", "kpk", "Punjab", "Sindh") for f in glob.glob(os.path.join(ROOT, root, d, "*"))]
    wiki = sorted(glob.glob(os.path.join(ROOT, "data", "raw", "landmark_photos", "*.jpg")))
    real += [wiki[i] for i in rng.permutation(len(wiki))[:50]]
    fake = []
    for g in ("dalle-3", "flux", "mj", "stable-diffusion", "nano-banana"):
        fs = sorted(glob.glob(os.path.join(ROOT, "data", "raw", "aigen", "fake", f"{g}_*.png")))
        fake += [fs[i] for i in rng.permutation(len(fs))[:40]]
    ai_index = list(p.MODEL.classes_).index("AI_PROCESSED")
    scores, labels = [], []
    for k, f in enumerate(real + fake):
        img = read(f)
        if img is None:
            continue
        r = p.analyze_image(img)
        prob_ai = r["PAD_confidence"] if r["PAD_verdict"] == "AI_PROCESSED" else 1 - r["PAD_confidence"]
        scores.append(float(prob_ai))
        labels.append(int(k >= len(real)))
        if k % 50 == 0:
            print(f"  {k}/{len(real) + len(fake)}", flush=True)
    s, y = np.array(scores), np.array(labels)
    thr = float(np.percentile(s[y == 0], 95))
    res = {"genuine": int((y == 0).sum()), "ai": int((y == 1).sum()), "auc": float(roc_auc_score(y, s)),
           "genuine_flagged_at_0.5": float(np.mean(s[y == 0] >= 0.5)), "ai_caught_at_0.5": float(np.mean(s[y == 1] >= 0.5)),
           "threshold_5pct": thr, "genuine_flagged_at_threshold": float(np.mean(s[y == 0] >= thr)),
           "ai_caught_at_threshold": float(np.mean(s[y == 1] >= thr)), "scores": scores, "labels": labels}
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items() if k not in ("scores", "labels")})
    with open(OUT, "w") as f:
        json.dump(res, f)
    print("saved", OUT)


if __name__ == "__main__":
    main()
