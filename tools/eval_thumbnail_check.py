"""Measures the MEXA embedded-thumbnail check (Stage 2d) on far more cases than the 8 forged files of eval_forensics.py.

    python tools/eval_thumbnail_check.py

Three kinds of case:
  real      every photo in the test sets that carries a camera-written EXIF thumbnail (false-alarm side)
  honest    a test photo with its own resized copy as thumbnail, saved the same way as the forgeries
  forged    a test photo with a DIFFERENT test photo as thumbnail (what THUMBNAIL_MISMATCH should catch)

For each case it records the current aHash Hamming distance (flag above 20 of 64) and a pixel correlation of the
thumbnail against the downsized main image after trimming letterbox bars (a candidate extra check).
Writes data/eval/thumbnail_check.json.
"""
import glob
import io
import json
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from forensics_engine.mexa.mexa import _average_hash, _hamming, PHASH_HAMMING_THRESHOLD, THUMB_MIN_CORRELATION, thumbnail_match  # noqa: E402

N_PAIRS = 200
SEED = 7


def trim_bars(g, level=6, flat=4):
    """Drops flat near-black rows/columns at the edges (cameras letterbox thumbnails whose aspect differs from 4:3).
    A row only counts as a bar if it is both dark and flat, so dark photo content is kept."""
    rows = np.where((g.mean(axis=1) > level) | (g.std(axis=1) > flat))[0]
    cols = np.where((g.mean(axis=0) > level) | (g.std(axis=0) > flat))[0]
    if len(rows) < 4 or len(cols) < 4:
        return g
    return g[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def _grey(img, longest=512):
    g = img.convert("L")
    g.thumbnail((longest, longest), Image.BILINEAR)
    return trim_bars(np.asarray(g, dtype=np.float64))


def _vec(g, size=32):
    v = np.asarray(Image.fromarray(g.astype(np.uint8)).resize((size, size), Image.BILINEAR), dtype=np.float64).ravel()
    return v - v.mean()


def _centre_crop(g, aspect):
    h, w = g.shape
    if w / h > aspect:
        nw = max(1, int(round(h * aspect))); x = (w - nw) // 2
        return g[:, x:x + nw]
    nh = max(1, int(round(w / aspect))); y = (h - nh) // 2
    return g[y:y + nh, :]


def _pc(a, b):
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def views(thumb, main):
    """The two honest thumbnail styles: the whole photo squashed, or a centre crop at the thumbnail's shape."""
    t, m = _grey(thumb), _grey(main)
    return t, [m, _centre_crop(m, t.shape[1] / t.shape[0])]


def measure(thumb, main):
    ham_best, cor = thumbnail_match(thumb, main)  # the function the app runs
    return {"hamming": _hamming(_average_hash(thumb), _average_hash(main)),  # the original Stage 2d value
            "hamming_best": ham_best, "corr": round(cor, 4)}


def as_jpeg_thumb(img, crop=False):
    """crop=True copies cameras that centre-crop the photo to 4:3 for the thumbnail instead of squashing it."""
    img = img.convert("RGB")
    if crop:
        w, h = img.size
        if w / h > 4 / 3:
            nw = int(h * 4 / 3); img = img.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
        else:
            nh = int(w * 3 / 4); img = img.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))
    buf = io.BytesIO()
    img.resize((160, 120)).save(buf, "JPEG", quality=80)
    return Image.open(io.BytesIO(buf.getvalue()))


def iss_files():
    import csv
    with open(os.path.join(ROOT, "data", "eval", "commons", "meta.csv"), encoding="utf-8") as f:
        return {m["file"] for m in csv.DictReader(f) if "File:ISS" in (m["credit"] or "")}


def photo_list():
    iss = iss_files()
    out = []
    for d in ("mapillary", "commons"):
        out += sorted(glob.glob(os.path.join(ROOT, "data", "eval", d, "images", "*")))
    out += sorted(glob.glob(os.path.join(ROOT, "Test Photos", "*", "*")))
    return [p for p in out if p.lower().endswith((".jpg", ".jpeg", ".png", ".webp")) and os.path.basename(p) not in iss]


def main():
    import piexif
    photos = photo_list()
    real = []
    for p in photos:
        try:
            tb = piexif.load(p).get("thumbnail")
        except Exception:
            tb = None
        if not tb:
            continue
        try:
            m = measure(Image.open(io.BytesIO(tb)), Image.open(p))
        except Exception:
            continue
        real.append({"path": os.path.relpath(p, ROOT), **m})

    ground = photos
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(ground))
    honest, honest_crop, forged = [], [], []
    for k in range(min(N_PAIRS, len(ground) // 2)):
        a, b = ground[idx[2 * k]], ground[idx[2 * k + 1]]
        try:
            ia, ib = Image.open(a).convert("RGB"), Image.open(b).convert("RGB")
        except Exception:
            continue
        honest.append({"main": os.path.relpath(a, ROOT), **measure(as_jpeg_thumb(ia), ia)})
        honest_crop.append({"main": os.path.relpath(a, ROOT), **measure(as_jpeg_thumb(ia, crop=True), ia)})
        forged.append({"main": os.path.relpath(a, ROOT), "thumb_from": os.path.relpath(b, ROOT), **measure(as_jpeg_thumb(ib), ia)})

    def rate(rows, fn):
        return round(100.0 * sum(fn(r) for r in rows) / max(1, len(rows)), 1)

    summary = {"n_real": len(real), "n_honest": len(honest), "n_forged": len(forged),
               "current_rule": f"hamming > {PHASH_HAMMING_THRESHOLD}",
               "current_flag_rate": {k: rate(v, lambda r: r["hamming"] > PHASH_HAMMING_THRESHOLD)
                                     for k, v in (("real", real), ("honest", honest), ("honest_crop", honest_crop), ("forged", forged))},
               "corr_min_real": min((r["corr"] for r in real), default=None),
               "corr_min_honest": min((r["corr"] for r in honest), default=None),
               "corr_min_honest_crop": min((r["corr"] for r in honest_crop), default=None),
               "corr_by_threshold": {}}
    cases = (("real", real), ("honest", honest), ("honest_crop", honest_crop), ("forged", forged))
    summary["shipped_rule"] = f"best-view hamming > {PHASH_HAMMING_THRESHOLD} or correlation < {THUMB_MIN_CORRELATION}"
    summary["shipped_flag_rate"] = {k: rate(v, lambda r: r["hamming_best"] > PHASH_HAMMING_THRESHOLD or r["corr"] < THUMB_MIN_CORRELATION) for k, v in cases}
    summary["best_view_hash_flag_rate"] = {k: rate(v, lambda r: r["hamming_best"] > PHASH_HAMMING_THRESHOLD) for k, v in cases}
    for t in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        summary["corr_by_threshold"][str(t)] = {
            k: rate(v, lambda r: r["hamming_best"] > PHASH_HAMMING_THRESHOLD or r["corr"] < t)
            for k, v in (("real", real), ("honest", honest), ("honest_crop", honest_crop), ("forged", forged))}
    out = {"summary": summary, "real": real, "honest": honest, "honest_crop": honest_crop, "forged": forged}
    with open(os.path.join(ROOT, "data", "eval", "thumbnail_check.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(summary, indent=1))
    print("lowest real-thumbnail correlations:", sorted(real, key=lambda r: r["corr"])[:5])


if __name__ == "__main__":
    main()
