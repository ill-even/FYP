"""Smartphone extension of PRNU-PAD camera attribution.

The original module matches the photo's sensor noise against 20 Dresden digital cameras (fingerprint_db.pkl). This
extension adds smartphone fingerprints (phone_fingerprint_db.pkl, built by tools/enrol_phone_prnu.py from the flat
photos of the VISION dataset) and matches them the way tools/phone_prnu_variants.py measured best:
  * the fingerprint is spectrally whitened (removes JPEG / colour-filter patterns shared by phones of one brand);
  * the correlation is read at zero shift only (an uncropped photo lines up with its phone's sensor exactly);
  * a photo smaller than a phone's native size but of the same shape (a Facebook / WhatsApp copy) is compared with that
    fingerprint shrunk by the same factor.
The decision threshold comes from phone_calibration.json (chosen on a tune split, reported on a separate test split).
"""
from __future__ import annotations

import json
import os
import pickle

import cv2
import numpy as np

_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(_DIR, "phone_fingerprint_db.pkl")
CAL_PATH = os.path.join(_DIR, "phone_calibration.json")
CROP = 1024
MIN_SIDE = 256
_STATE = {}


def available() -> bool:
    return os.path.isfile(DB_PATH) and os.path.isfile(CAL_PATH)


def _load():
    if "db" not in _STATE:
        with open(DB_PATH, "rb") as f:
            _STATE["db"] = pickle.load(f)
        with open(CAL_PATH) as f:
            _STATE["cal"] = json.load(f)
    return _STATE["db"], _STATE["cal"]


def whiten(k):
    f = np.fft.fft2(k)
    local = cv2.blur(np.abs(f).astype(np.float32), (9, 9)).astype(np.float64) + 1e-9
    return np.real(np.fft.ifft2(f / local))


def _pce_zero(corr, excl=5):
    peak = corr[0, 0]
    mask = np.ones_like(corr, dtype=bool)
    idx = np.arange(-excl, excl + 1) % corr.shape[0]
    mask[np.ix_(idx, np.arange(-excl, excl + 1) % corr.shape[1])] = False
    return float(np.sign(peak) * peak ** 2 / (np.mean(corr[mask] ** 2) + 1e-9))


def _crops(bgr, side):
    h, w = bgr.shape[:2]
    cands = [cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE), cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)] if h > w else [bgr]
    out = []
    for c in cands:
        ch, cw = c.shape[:2]
        if ch < side or cw < side:
            continue
        y0, x0 = (ch - side) // 2, (cw - side) // 2
        out.append(c[y0:y0 + side, x0:x0 + side])
    return out


def _weighted_residual_fft(crop):
    from .prnu_module import _extract_residual_color
    w = np.mean(_extract_residual_color(crop), axis=0)
    lum = crop.astype(np.float64).mean(axis=2)
    return np.fft.fft2((w - w.mean()) * lum)


def pretty(name):
    """'D06_Apple_iPhone6' -> ('Apple', 'Apple iPhone6')."""
    parts = name.split("_", 2)
    return parts[1], f"{parts[1]} {parts[2]}" if len(parts) == 3 else name


def match(bgr) -> dict:
    """Scores the photo against every enrolled phone it can be compared with. bgr in native layout (EXIF ignored)."""
    db, cal = _load()
    thr = float(cal["threshold"])
    h, w = bgr.shape[:2]
    long_, short = max(w, h), min(w, h)
    scores, mode, cache = {}, {}, {}
    for name, rec in db.items():
        nl, ns = rec["native"]
        if (nl, ns) == (long_, short):
            side, k = CROP, rec["fingerprint"].astype(np.float64)
            how = "full resolution"
        elif long_ < nl and abs(long_ / short - nl / ns) <= 0.01:
            side = int(CROP * long_ / nl) // 2 * 2
            if side < MIN_SIDE:
                continue
            k = cv2.resize(rec["fingerprint"], (side, side), interpolation=cv2.INTER_AREA).astype(np.float64)
            how = "resized copy"
        else:
            continue
        if side not in cache:
            cache[side] = [_weighted_residual_fft(c) for c in _crops(bgr, side)]
        if not cache[side]:
            continue
        fk = np.conj(np.fft.fft2(whiten(k)))
        scores[name] = max(_pce_zero(np.fft.ifft2(wf * fk).real) for wf in cache[side])
        mode[name] = how
    best = max(scores, key=scores.get) if scores else None
    matched = best if best is not None and scores[best] > thr else None
    brand, label = pretty(matched) if matched else (None, None)
    return {"phones_enrolled": len(db), "phones_compared": len(scores), "threshold": thr,
            "best_phone": best, "best_score": None if best is None else round(scores[best], 1),
            "matched_phone": matched, "matched_label": label, "matched_brand": brand,
            "comparison": mode.get(best) if best else None,
            "top3": sorted(((pretty(n)[1], round(s, 1)) for n, s in scores.items()), key=lambda x: -x[1])[:3]}
