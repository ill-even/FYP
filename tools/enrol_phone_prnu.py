"""Extension of PRNU-PAD camera attribution with smartphone fingerprints (VISION dataset, 35 phones, 11 brands).

The original fingerprint_db.pkl holds 20 digital cameras from the Dresden set and no phones. This tool builds a second
database, forensics_engine/prnu/phone_fingerprint_db.pkl, and leaves the original untouched.

    python tools/enrol_phone_prnu.py download   30 flat + 25 natural + 15 Facebook photos per phone (resumable)
    python tools/enrol_phone_prnu.py enrol      fingerprint per phone from its flat photos only
    python tools/enrol_phone_prnu.py test       every natural / Facebook photo against every fingerprint
    python tools/enrol_phone_prnu.py report

Fingerprint: standard maximum-likelihood estimate K = sum(W*I) / sum(I*I) over the 1024x1024 centre crop (W = the
module's own wavelet noise residual, I = luminance), then rows and columns made zero-mean to remove the JPEG/colour
pattern shared by all phones of one model. Photos are read with the app's own loader (EXIF orientation ignored);
portrait arrays are turned to landscape before cropping and, at test time, both turn directions are tried.
Test photos are never used for enrolment. Several phones are the same model (three iPhone 5c, two iPhone 4s,
two iPhone 6, two iPhone 5, two Galaxy S3 Mini), so the test also shows whether it names the right unit.
"""
import ctypes
import glob
import io
import json
import os
import pickle
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "4")
if os.name == "nt":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
BASE = "https://lesc.dinfo.unifi.it/VISION/dataset/"
RAW = os.path.join(ROOT, "data", "raw", "vision")
DB_OUT = os.path.join(ROOT, "forensics_engine", "prnu", "phone_fingerprint_db.pkl")
TEST_OUT = os.path.join(ROOT, "data", "eval", "phone_prnu", "test.jsonl")
N = {"flat": 30, "nat": 25, "natFBH": 15}
CROP = 1024


def devices():
    import requests
    txt = requests.get(BASE, timeout=60).text
    return [d.strip("/") for d in re.findall(r'href="(D\d\d_[^"]+/)"', txt)]


def download():
    import requests
    jobs = []
    for d in devices():
        for kind, n in N.items():
            os.makedirs(os.path.join(RAW, d, kind), exist_ok=True)
            names = re.findall(r'href="([^"]+\.jpg)"', requests.get(f"{BASE}{d}/images/{kind}/", timeout=60).text, re.I)
            jobs += [(f"{BASE}{d}/images/{kind}/{f}", os.path.join(RAW, d, kind, f)) for f in sorted(names)[:n]]
    print(f"{len(jobs)} files", flush=True)

    def fetch(job):
        url, path = job
        if os.path.isfile(path):
            return True
        for attempt in range(4):
            try:
                r = requests.get(url, timeout=120)
                if r.status_code == 200 and len(r.content) > 10000:
                    open(path + ".tmp", "wb").write(r.content)
                    os.replace(path + ".tmp", path)
                    return True
            except Exception:
                pass
            time.sleep(3 * (attempt + 1))
        return False

    t0, ok = time.time(), 0
    with ThreadPoolExecutor(4) as ex:
        for k, res in enumerate(ex.map(fetch, jobs)):
            ok += res
            if k % 200 == 0:
                print(f"  {k + 1}/{len(jobs)} ({ok} ok, {time.time() - t0:.0f}s)", flush=True)
    print(f"DOWNLOAD DONE {ok}/{len(jobs)}", flush=True)


def load(path):
    from forensics_engine.common.image_io import load_image
    return load_image(path).bgr


def landscape_crops(bgr):
    """Centre crops in landscape sensor layout: one for a landscape array, both turn directions for a portrait one."""
    import cv2
    h, w = bgr.shape[:2]
    if h > w:
        cands = [cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE), cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)]
    else:
        cands = [bgr]
    out = []
    for c in cands:
        h, w = c.shape[:2]
        if h < CROP or w < CROP:
            return []
        y0, x0 = (h - CROP) // 2, (w - CROP) // 2
        out.append(c[y0:y0 + CROP, x0:x0 + CROP])
    return out


def residual_and_lum(crop):
    from forensics_engine.prnu.prnu_module import _extract_residual_color
    w = np.mean(_extract_residual_color(crop), axis=0)
    lum = crop.astype(np.float64).mean(axis=2)
    return w, lum


def enrol():
    db = {}
    for d in sorted(os.listdir(RAW)):
        flats = sorted(glob.glob(os.path.join(RAW, d, "flat", "*.jpg")))
        num = den = None
        used, t0 = 0, time.time()
        for p in flats:
            try:
                crops = landscape_crops(load(p))
            except Exception:
                continue
            if not crops:
                continue
            w, lum = residual_and_lum(crops[0])   # portrait flats: turned clockwise (one fixed direction)
            num = w * lum if num is None else num + w * lum
            den = lum * lum if den is None else den + lum * lum
            used += 1
        if not used:
            print(f"  {d}: no usable flat photos", flush=True)
            continue
        k = num / (den + 1e-9)
        k -= k.mean(axis=1, keepdims=True)
        k -= k.mean(axis=0, keepdims=True)
        db[d] = {"fingerprint": k.astype(np.float32), "flats_used": used}
        print(f"  {d}: {used} flats ({time.time() - t0:.0f}s)", flush=True)
    pickle.dump(db, open(DB_OUT, "wb"), protocol=4)
    print(f"ENROL DONE: {len(db)} phones -> {DB_OUT}", flush=True)


def pce(w, kfft, excl=5):
    a = w - w.mean()
    corr = np.fft.ifft2(np.fft.fft2(a) * kfft).real
    py, px = np.unravel_index(np.argmax(corr), corr.shape)
    peak = corr[py, px]
    mask = np.ones_like(corr, dtype=bool)
    mask[max(0, py - excl):py + excl, max(0, px - excl):px + excl] = False
    return float(np.sign(peak) * peak ** 2 / (np.mean(corr[mask] ** 2) + 1e-9))


def pce_f(wf, kfft, excl=5):
    corr = np.fft.ifft2(wf * kfft).real
    py, px = np.unravel_index(np.argmax(corr), corr.shape)
    peak = corr[py, px]
    mask = np.ones_like(corr, dtype=bool)
    mask[max(0, py - excl):py + excl, max(0, px - excl):px + excl] = False
    return float(peak ** 2 / (np.mean(corr[mask] ** 2) + 1e-9))


def exif_info(path):
    from PIL import Image
    with Image.open(path) as im:
        ex = im.getexif()
        q = getattr(im, "quantization", None) or {}
        return {"make": str(ex.get(271, "")).strip("\x00 "), "model": str(ex.get(272, "")).strip("\x00 "),
                "size": list(im.size), "qtables": {str(i): list(t) for i, t in q.items()}}


def test():
    db = pickle.load(open(DB_OUT, "rb"))
    names = sorted(db)
    kffts = {n: np.conj(np.fft.fft2(db[n]["fingerprint"].astype(np.float64))).astype(np.complex64) for n in names}
    os.makedirs(os.path.dirname(TEST_OUT), exist_ok=True)
    done = {json.loads(l)["file"] for l in open(TEST_OUT, encoding="utf-8")} if os.path.isfile(TEST_OUT) else set()
    t0 = time.time()
    with open(TEST_OUT, "a", encoding="utf-8") as f:
        for d in names:
            for kind in ("nat", "natFBH"):
                for p in sorted(glob.glob(os.path.join(RAW, d, kind, "*.jpg"))):
                    rel = os.path.relpath(p, ROOT)
                    if rel in done:
                        continue
                    row = {"file": rel, "device": d, "kind": kind, **exif_info(p)}
                    try:
                        crops = landscape_crops(load(p))
                    except Exception as e:
                        crops, row["error"] = [], str(e)
                    scores = {}
                    for crop in crops:
                        w, lum = residual_and_lum(crop)
                        wf = np.fft.fft2((w - w.mean()) * lum)   # sum(W * I * K) at zero shift, as corr(W, I*K)
                        for n in names:
                            scores[n] = max(scores.get(n, -1e9), pce_f(wf, kffts[n]))
                    row["pce"] = {n: round(s, 1) for n, s in scores.items()}
                    row["attempted"] = bool(crops)
                    f.write(json.dumps(row) + "\n")
                    f.flush()
            print(f"  {d} tested ({time.time() - t0:.0f}s)", flush=True)
    print("TEST DONE", flush=True)


def brand(dev):
    return dev.split("_")[1]


def report():
    rows = [json.loads(l) for l in open(TEST_OUT, encoding="utf-8")]
    from forensics_engine.prnu.prnu_module import PCE_MATCH_THRESHOLD
    out = {}
    for kind in ("nat", "natFBH"):
        rs = [r for r in rows if r["kind"] == kind]
        att = [r for r in rs if r["attempted"]]
        res = {"photos": len(rs), "attribution_attempted": len(att)}
        for thr in (PCE_MATCH_THRESHOLD, 60.0):
            right = wrong_dev = wrong_brand_n = none = 0
            for r in att:
                best = max(r["pce"], key=r["pce"].get)
                if r["pce"][best] <= thr:
                    none += 1
                elif best == r["device"]:
                    right += 1
                else:
                    wrong_dev += 1
                    wrong_brand_n += brand(best) != brand(r["device"])
            # false matches: highest score among the OTHER phones, per photo
            other = [max(v for n, v in r["pce"].items() if n != r["device"]) for r in att]
            res[f"threshold_{thr:.1f}"] = {
                "right_phone_%": round(100 * right / max(len(att), 1), 1),
                "wrong_phone_%": round(100 * wrong_dev / max(len(att), 1), 1),
                "wrong_brand_%": round(100 * wrong_brand_n / max(len(att), 1), 1),
                "no_match_%": round(100 * none / max(len(att), 1), 1),
                "photos_where_another_phone_passes_%": round(100 * float(np.mean(np.array(other) > thr)), 1)}
        exif = [r for r in rs if r["make"]]
        res["exif_make_present_%"] = round(100 * len(exif) / max(len(rs), 1), 1)
        per = {}
        for r in att:
            best = max(r["pce"], key=r["pce"].get)
            per.setdefault(r["device"], []).append(best == r["device"] and r["pce"][best] > 60)
        res["right_phone_%_per_device_at_60"] = {d: round(100 * float(np.mean(v)), 0) for d, v in sorted(per.items())}
        out[kind] = res
    json.dump(out, open(os.path.join(ROOT, "data", "eval", "phone_prnu_results.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"download": download, "enrol": enrol, "test": test, "report": report}[sys.argv[1]]()
