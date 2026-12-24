"""Matching variants for the phone fingerprints of tools/enrol_phone_prnu.py, compared fairly.

    python tools/phone_prnu_variants.py run      score every test photo with every variant (resumable)
    python tools/phone_prnu_variants.py report

Variants (the fingerprints themselves are unchanged):
  peak_any     PCE at the highest correlation peak anywhere (what enrol_phone_prnu.py test measured)
  peak_zero    PCE at zero shift only: an uncropped photo from the phone lines up with its fingerprint exactly, so a
               peak elsewhere is chance or a pattern shared by many phones
  zero_white   peak_zero with spectrally whitened fingerprints (each frequency scaled to equal energy), which removes
               the periodic JPEG / colour-filter patterns phones of one brand share
Resized copies (Facebook): a photo smaller than a phone's native size but with the same shape is compared with the
fingerprint shrunk by the same factor, over the centre the two share.

Settings are chosen on the first 10 natural photos of each phone (tune split) and reported on the other 15 (test split)
and on the Facebook copies. Writes data/eval/phone_prnu/variants.jsonl and data/eval/phone_prnu_variants.json.
"""
import ctypes
import glob
import json
import os
import pickle
import sys
import time

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "4")
if os.name == "nt":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import enrol_phone_prnu as ep  # noqa: E402

OUT = os.path.join(ROOT, "data", "eval", "phone_prnu", "variants.jsonl")
TUNE_N = 10


def whiten(k):
    f = np.fft.fft2(k)
    mag = np.abs(f)
    local = cv2.blur(mag.astype(np.float32), (9, 9)).astype(np.float64) + 1e-9
    return np.real(np.fft.ifft2(f / local))


def pce_at(corr, py, px, excl=5):
    peak = corr[py, px]
    mask = np.ones_like(corr, dtype=bool)
    ys = np.arange(py - excl, py + excl + 1) % corr.shape[0]
    xs = np.arange(px - excl, px + excl + 1) % corr.shape[1]
    mask[np.ix_(ys, xs)] = False
    return float(np.sign(peak) * peak ** 2 / (np.mean(corr[mask] ** 2) + 1e-9))


def native_sizes():
    from PIL import Image
    out = {}
    for d in os.listdir(ep.RAW):
        f = sorted(glob.glob(os.path.join(ep.RAW, d, "flat", "*.jpg")))
        if f:
            w, h = Image.open(f[0]).size
            out[d] = (max(w, h), min(w, h))
    return out


def run():
    db = pickle.load(open(ep.DB_OUT, "rb"))
    names = sorted(db)
    nat = native_sizes()
    K = {n: db[n]["fingerprint"].astype(np.float64) for n in names}
    KW = {n: whiten(K[n]) for n in names}
    F = {n: np.conj(np.fft.fft2(K[n])) for n in names}
    FW = {n: np.conj(np.fft.fft2(KW[n])) for n in names}
    done = {json.loads(l)["file"] for l in open(OUT, encoding="utf-8")} if os.path.isfile(OUT) else set()
    t0 = time.time()
    with open(OUT, "a", encoding="utf-8") as out:
        for d in names:
            for kind in ("nat", "natFBH"):
                for i, p in enumerate(sorted(glob.glob(os.path.join(ep.RAW, d, kind, "*.jpg")))):
                    rel = os.path.relpath(p, ROOT)
                    if rel in done:
                        continue
                    bgr = ep.load(p)
                    h, w = bgr.shape[:2]
                    row = {"file": rel, "device": d, "kind": kind, "split": "tune" if i < TUNE_N else "test",
                           "size": [w, h], "scores": {"peak_any": {}, "peak_zero": {}, "zero_white": {}}}
                    long_, short = max(w, h), min(w, h)
                    same = [n for n in names if nat[n] == (long_, short)]
                    if same and h >= ep.CROP and w >= ep.CROP:
                        # phones whose native size is exactly this photo's: full-resolution comparison
                        for crop in ep.landscape_crops(bgr):
                            wres, lum = ep.residual_and_lum(crop)
                            wf = np.fft.fft2((wres - wres.mean()) * lum)
                            for n in same:
                                c = np.fft.ifft2(wf * F[n]).real
                                cw = np.fft.ifft2(wf * FW[n]).real
                                py, px = np.unravel_index(np.argmax(c), c.shape)
                                for v, s in (("peak_any", pce_at(c, py, px)), ("peak_zero", pce_at(c, 0, 0)),
                                             ("zero_white", pce_at(cw, 0, 0))):
                                    row["scores"][v][n] = max(row["scores"][v].get(n, -1e9), round(s, 1))
                    if True:
                        # phones with a larger native size of the same shape: the photo may be a resized copy, so
                        # each such fingerprint is shrunk to this photo's scale
                        cache = {}
                        for n in names:
                            nl, ns = nat[n]
                            if abs(long_ / short - nl / ns) > 0.01 or long_ >= nl:
                                continue
                            s = long_ / nl
                            side = int(ep.CROP * s) // 2 * 2
                            if side < 256:
                                continue
                            if side not in cache:
                                cache[side] = []
                                for crop in _crops(bgr, side):
                                    wres, lum = ep.residual_and_lum(crop)
                                    cache[side].append(np.fft.fft2((wres - wres.mean()) * lum))
                            kk = cv2.resize(K[n].astype(np.float32), (side, side), interpolation=cv2.INTER_AREA)
                            for v, kv in (("peak_zero", kk), ("zero_white", whiten(kk.astype(np.float64)))):
                                fk = np.conj(np.fft.fft2(kv))
                                for wf in cache[side]:
                                    sc = pce_at(np.fft.ifft2(wf * fk).real, 0, 0)
                                    row["scores"][v][n] = max(row["scores"][v].get(n, -1e9), round(sc, 1))
                    out.write(json.dumps(row) + "\n")
                    out.flush()
            print(f"  {d} ({time.time() - t0:.0f}s)", flush=True)
    print("RUN DONE", flush=True)


def _crops(bgr, side):
    h, w = bgr.shape[:2]
    cands = [cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE), cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)] if h > w else [bgr]
    out = []
    for c in cands:
        h, w = c.shape[:2]
        y0, x0 = (h - side) // 2, (w - side) // 2
        out.append(c[y0:y0 + side, x0:x0 + side])
    return out


def evaluate(rows, v, thr):
    att = [r for r in rows if r["scores"][v]]
    right = wrong = wrong_brand = 0
    for r in att:
        sc = r["scores"][v]
        best = max(sc, key=sc.get)
        if sc[best] > thr:
            if best == r["device"]:
                right += 1
            else:
                wrong += 1
                wrong_brand += ep.brand(best) != ep.brand(r["device"])
    n = max(len(rows), 1)
    return {"photos": len(rows), "compared": len(att), "right_phone_%": round(100 * right / n, 1),
            "wrong_phone_%": round(100 * wrong / n, 1), "wrong_brand_%": round(100 * wrong_brand / n, 1),
            "no_match_%": round(100 * (len(rows) - right - wrong) / n, 1)}


def report():
    rows = [json.loads(l) for l in open(OUT, encoding="utf-8")]
    tune = [r for r in rows if r["kind"] == "nat" and r["split"] == "tune"]
    test = [r for r in rows if r["kind"] == "nat" and r["split"] == "test"]
    fb = [r for r in rows if r["kind"] == "natFBH"]
    res = {}
    for v in ("peak_any", "peak_zero", "zero_white"):
        # threshold: the lowest at which the tune split has no more than 1% wrong-phone answers
        thr = next(t for t in (20, 25, 30, 35, 40, 50, 60, 80, 100, 150, 200, 300)
                   if evaluate(tune, v, t)["wrong_phone_%"] <= 1.0)
        res[v] = {"threshold_from_tune": thr, "tune": evaluate(tune, v, thr), "test": evaluate(test, v, thr),
                  "facebook": evaluate(fb, v, thr) if v != "peak_any" else None,
                  "test_at_60": evaluate(test, v, 60)}
        per = {}
        for r in test:
            sc = r["scores"][v]
            best = max(sc, key=sc.get) if sc else None
            per.setdefault(r["device"], []).append(best == r["device"] and sc[best] > thr)
        res[v]["test_right_%_per_phone"] = {d: round(100 * float(np.mean(x))) for d, x in sorted(per.items())}
    json.dump(res, open(os.path.join(ROOT, "data", "eval", "phone_prnu_variants.json"), "w"), indent=1)
    print(json.dumps({v: {k: x for k, x in r.items() if k != "test_right_%_per_phone"} for v, r in res.items()}, indent=1))
    for v in res:
        print(v, res[v]["test_right_%_per_phone"])


def install():
    """Adds each phone's native size to phone_fingerprint_db.pkl and writes forensics_engine/prnu/phone_calibration.json
    with the zero_white threshold chosen on the tune split (used by forensics_engine/prnu/phone_match.py)."""
    res = json.load(open(os.path.join(ROOT, "data", "eval", "phone_prnu_variants.json")))
    db = pickle.load(open(ep.DB_OUT, "rb"))
    nat = native_sizes()
    for n in db:
        db[n]["native"] = nat[n]
    pickle.dump(db, open(ep.DB_OUT + ".tmp", "wb"), protocol=4)
    os.replace(ep.DB_OUT + ".tmp", ep.DB_OUT)
    cal = {"variant": "zero_white", "threshold": res["zero_white"]["threshold_from_tune"],
           "test_split": res["zero_white"]["test"], "facebook": res["zero_white"]["facebook"],
           "source": "tools/phone_prnu_variants.py, data/eval/phone_prnu_variants.json"}
    json.dump(cal, open(os.path.join(ROOT, "forensics_engine", "prnu", "phone_calibration.json"), "w"), indent=1)
    print("INSTALLED", cal, flush=True)


if __name__ == "__main__":
    {"run": run, "report": report, "install": install}[sys.argv[1]]()
