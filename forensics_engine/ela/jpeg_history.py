"""JPEG compression history for the report card (extension; ELA's own mask pipeline is unchanged).

ELA's estimator (ela_module.estimate_compression_history) only accepts the lowest point of the JPEG-ghost curve as a
valley, but the re-save error keeps falling towards QF 98 on almost every image, so it nearly always reports no history
(tools/eval_jpeg_history.py: it found the earlier save on 8 of 60 double-saved images). Looking for local ghost valleys
instead was tested and also failed (15% of double saves, and an imagined earlier save on half of the single saves),
because the ghost curve has natural dips wherever a quality's steps divide the real ones.

This module uses the quantisation itself (double-quantisation analysis, J. Lukas and J. Fridrich, "Estimation of primary
quantization matrix in double compressed JPEG images", DFRWS 2003; T. Pevny and J. Fridrich, IEEE TIFS 2008):

  1. The last save's quality is read from the file's own quantisation table when the file is a JPEG (exact).
  2. The 8x8 DCT of the image on its own JPEG grid is taken for eight low-frequency coefficients, and each value is
     divided by the last save's step (1 for a lossless file).
  3. If the image had been saved before at a lower quality (larger step s1), only the values round(m * s1 / s2) can
     occur and the others stay empty. For every candidate earlier quality the share of values that fall into its
     "impossible" bins is compared with the share a smooth (never double-quantised) histogram would put there.
     A ratio below EMPTY_RATIO means those bins really are empty: the image was saved at that quality before.
     Among the qualities that pass, the one with the largest steps is chosen (smaller steps are always consistent too).

An earlier save at a HIGHER quality than the last one leaves no empty bins and cannot be seen by this test (it is the
known blind spot of double-quantisation analysis); the card says "no earlier save found", not "never saved before".
The JPEG-ghost curve (H. Farid, IEEE TIFS 2009) is still computed for the chart.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

QF_RANGE = range(50, 99)
EMPTY_RATIO = 0.35           # set by tools/eval_jpeg_history.py on the tuning half
MIN_EXPECTED = 60.0          # a hypothesis needs this many values expected in its empty bins to be judged
NEAR_OWN_QF = 3
CROP = 1024
COEFS = [(0, 1), (1, 0), (1, 1), (0, 2), (2, 0), (1, 2), (2, 1), (2, 2)]
MAX_BIN = 40
_STD_LUMA = np.array([16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
                      14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
                      49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], dtype=np.float64)


def ijg_table(qf):
    """IJG (libjpeg) luminance table for a quality, raster order."""
    s = 5000 / qf if qf < 50 else 200 - 2 * qf
    return np.clip(np.floor((_STD_LUMA * s + 50) / 100), 1, 255)


def _read_table(path):
    try:
        from PIL import Image
        with Image.open(path) as im:
            if im.format != "JPEG" or not getattr(im, "quantization", None):
                return None
            return np.array(im.quantization[0], dtype=np.float64)       # Pillow gives raster order
    except Exception:
        return None


def table_quality(q):
    errs = [np.abs(ijg_table(qf) - q).sum() for qf in range(1, 101)]
    return int(np.argmin(errs) + 1)


def file_quality(path):
    q = _read_table(path)
    return None if q is None else table_quality(q)


def _crop_gray(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    if h > CROP or w > CROP:                    # native centre crop that keeps the file's 8x8 grid, never a resize
        y0, x0 = max(0, (h - CROP) // 2) // 8 * 8, max(0, (w - CROP) // 2) // 8 * 8
        g = g[y0:y0 + CROP, x0:x0 + CROP]
    return g


def _at(g, dx, dy):
    g = g[dy:, dx:]
    return g[: g.shape[0] // 8 * 8, : g.shape[1] // 8 * 8]


def _aligned_gray(bgr, is_jpeg=True):
    """A JPEG file's grid always starts at pixel (0, 0). ELA's find_best_alignment was not used: on the test set it
    picked a wrong offset for many single-saved JPEGs. For lossless files the grid of an earlier JPEG save is unknown,
    so analyse() searches all 64 offsets."""
    return _at(_crop_gray(bgr), 0, 0)


def _dct_coefs(gray):
    from .ela_module import _block_dct, _extract_blocks
    d = _block_dct(_extract_blocks(gray) - 128.0)
    return {c: d[:, :, c[0], c[1]].ravel() for c in COEFS}


def ghost_curve(gray):
    out = []
    for qf in QF_RANGE:
        _, enc = cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, qf])
        rec = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
        out.append((qf, float(np.mean((gray.astype(np.float32) - rec.astype(np.float32)) ** 2))))
    return out


def _hist(values, s2):
    k = np.round(values / s2).astype(int)
    k = k[(k != 0) & (np.abs(k) <= MAX_BIN)]
    h = np.bincount(k + MAX_BIN, minlength=2 * MAX_BIN + 1).astype(np.float64)
    smooth = np.convolve(h, np.ones(5) / 5, mode="same")        # what a smooth histogram would hold in each bin
    return h, smooth


def _reachable(s1, s2, tol):
    """Bins (in units of s2) that values first quantised with step s1 can land in."""
    r = np.zeros(2 * MAX_BIN + 1, dtype=bool)
    m = 0
    while True:
        b = int(round(m * s1 / s2))
        if b > MAX_BIN + tol:
            break
        for d in range(-tol, tol + 1):
            for v in (b + d, -b - d):
                if -MAX_BIN <= v <= MAX_BIN:
                    r[v + MAX_BIN] = True
        m += 1
    r[MAX_BIN] = True
    return r


def earlier_quality(coefs, own_table, threshold=None):
    """(quality, ratio) of the earlier save that best explains the empty bins, or (None, best ratio)."""
    hists = {}
    for (i, j), v in coefs.items():
        s2 = own_table[i * 8 + j] if own_table is not None else 1.0
        hists[(i, j)] = (s2, *_hist(v, s2))
    threshold = EMPTY_RATIO if threshold is None else threshold
    tol = 0 if own_table is not None else 1        # lossless file: pixel rounding spreads each spike by about +-1
    passing, best_ratio = [], np.inf
    for qf in QF_RANGE:
        t1 = ijg_table(qf)
        observed = expected = 0.0
        for (i, j), (s2, h, smooth) in hists.items():
            s1 = t1[i * 8 + j]
            if s1 <= s2 * (1 + tol):                # no impossible bins for this coefficient
                continue
            empty = ~_reachable(s1, s2, tol)
            observed += h[empty].sum()
            expected += smooth[empty].sum()
        if expected < MIN_EXPECTED:
            continue
        ratio = observed / expected
        best_ratio = min(best_ratio, ratio)
        if ratio < threshold:
            passing.append((expected, qf, ratio))
    if not passing:
        return None, (None if best_ratio == np.inf else float(best_ratio))
    _, qf, ratio = max(passing)                    # largest steps that are still consistent
    return qf, float(ratio)


def earlier_quality_any_grid(gray_full, threshold=None):
    """Lossless file: try every 8x8 offset, keep the one whose empty bins fit best. Returns (qf, ratio, aligned gray)."""
    best = (None, None, _at(gray_full, 0, 0))
    best_r = np.inf
    for dy in range(8):
        for dx in range(8):
            g = _at(gray_full, dx, dy)
            q1, r = earlier_quality(_dct_coefs(g), None, threshold)
            if r is not None and r < best_r:
                best_r, best = r, (q1, r, g)
    return best


def analyse(bgr, path=None):
    table = _read_table(path) if path else None
    own = None if table is None else table_quality(table)
    if table is not None:
        gray = _aligned_gray(bgr)
        q1, r = earlier_quality(_dct_coefs(gray), table)
    else:
        q1, r, gray = earlier_quality_any_grid(_crop_gray(bgr))
    earlier = [q1] if q1 is not None and (own is None or abs(q1 - own) > NEAR_OWN_QF) else []
    saves = (1 if own is not None else 0) + len(earlier)
    return {"file_quality": own, "earlier_qualities": earlier, "saves": saves, "empty_bin_ratio": r,
            "curve": ghost_curve(gray), "is_jpeg": own is not None, "file_ext": os.path.splitext(path or "")[1].lower()}
