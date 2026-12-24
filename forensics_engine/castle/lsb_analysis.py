"""Sample Pair Analysis (Dumitrescu, Wu and Wang, 2003): estimates the share of pixels whose least significant bit
was overwritten with hidden data (LSB replacement, the method of most simple steganography tools).

Natural images have a fixed statistical relationship between pairs of neighbouring pixels; overwriting LSBs with
message bits disturbs it in a predictable way, so the disturbance can be solved for the embedding rate beta
(0 = clean, 1 = every LSB carries message bits). Unlike a trained classifier it needs no training images, so it does
not depend on the camera or content of the photo. It is computed for the whole image and for each block, which gives a
map of where in the image hidden bits are likely to be. The formulation follows the open-source Aletheia toolkit.

LSB data does not survive JPEG saving, so a JPEG file can only carry hidden data in its DCT coefficients (F5,
OutGuess, Steghide on JPEG), which this method does not measure.
"""
from __future__ import annotations

import numpy as np

BLOCK = 64


def spa_rate(gray: np.ndarray) -> float:
    """Estimated LSB-replacement embedding rate (0-1) of a grayscale uint8 image (vertical pixel pairs)."""
    g = np.asarray(gray, dtype=np.int64)
    if g.shape[0] < 2 or g.size < 64:
        return 0.0
    r, s = g[:-1, :].ravel(), g[1:, :].ravel()
    s_even = s % 2 == 0
    x = np.sum((s_even & (r < s)) | (~s_even & (r > s)))
    y = np.sum((s_even & (r > s)) | (~s_even & (r < s)))
    k = np.sum((s + 1) // 2 == (r + 1) // 2)
    if k == 0:
        return 0.0
    n_pairs = r.size
    a, b, c = 2.0 * k, 2.0 * (2 * x - n_pairs), float(y - x)
    disc = b * b - 4 * a * c
    if disc < 0:
        return 0.0
    beta = min((-b + np.sqrt(disc)) / (2 * a), (-b - np.sqrt(disc)) / (2 * a))
    return float(np.clip(beta, 0.0, 1.0))


def spa_map(gray: np.ndarray, block: int = BLOCK) -> np.ndarray:
    """Per-block embedding-rate estimates, shape (rows, cols)."""
    h, w = gray.shape
    rows, cols = max(1, h // block), max(1, w // block)
    out = np.zeros((rows, cols), dtype=np.float32)
    for i in range(rows):
        for j in range(cols):
            out[i, j] = spa_rate(gray[i * block:(i + 1) * block, j * block:(j + 1) * block])
    return out


def chi_square_p(channel: np.ndarray) -> float:
    """Chi-square attack (Westfeld and Pfitzmann, 1999): writing random bits into LSBs evens out each pair of
    values (2k, 2k+1) in the histogram. Returns the p-value that the pairs are evened out (near 1 = suspicious)."""
    from scipy.stats import chi2
    h = np.bincount(np.asarray(channel, dtype=np.uint8).ravel(), minlength=256).astype(np.float64)
    even, odd = h[0::2], h[1::2]
    expected = (even + odd) / 2
    keep = expected > 4
    if keep.sum() < 2:
        return 0.0
    stat = np.sum((even[keep] - expected[keep]) ** 2 / expected[keep])
    return float(1 - chi2.cdf(stat, keep.sum() - 1))


def lsb_structure(channel: np.ndarray) -> tuple[float, float]:
    """How often a pixel's LSB equals its right and lower neighbour's, minus 0.5 (0 = no structure left)."""
    b = np.asarray(channel, dtype=np.uint8) & 1
    return float(np.mean(b[:, :-1] == b[:, 1:]) - 0.5), float(np.mean(b[:-1, :] == b[1:, :]) - 0.5)


def lsb_features(img_bgr: np.ndarray) -> list[float]:
    """13 LSB statistics of a colour (or grayscale) image, the input of the trained LSB detector."""
    import cv2
    img = img_bgr if img_bgr.ndim == 3 else np.dstack([img_bgr] * 3)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    feats = [spa_rate(img[..., c]) for c in range(3)] + [spa_rate(gray)]
    feats += [chi_square_p(img[..., c]) for c in range(3)]
    for c in range(3):
        feats += list(lsb_structure(img[..., c]))
    return feats


_DETECTOR = {}


def _detector():
    if "clf" not in _DETECTOR:
        import os
        import pickle
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "lsb_detector.pkl"), "rb") as f:
            _DETECTOR.update(pickle.load(f))
    return _DETECTOR


def detector_probability(img_bgr: np.ndarray, castle_probability: float) -> tuple[float, float]:
    """(P[hidden LSB data], decision threshold) of CASTLE + LSB branch (tools/train_lsb_detector.py): the LSB
    statistics of the image together with CASTLE's own rich-model probability."""
    d = _detector()
    x = np.array([lsb_features(img_bgr) + [castle_probability]])
    return float(d["clf"].predict_proba(x)[0, 1]), float(d["threshold"])


def castle_jpeg_threshold() -> float:
    """CASTLE's decision threshold for JPEG files, recalibrated on clean real photos (about 5% flagged)."""
    return float(_detector()["castle_jpeg_threshold"])


def detector_block_map(img_bgr: np.ndarray, castle_probability: float, block: int = 128) -> np.ndarray:
    """The combined detector applied to each block: where the LSB statistics look most like hidden data."""
    d = _detector()
    h, w = img_bgr.shape[:2]
    rows, cols = max(1, h // block), max(1, w // block)
    feats = [lsb_features(img_bgr[i * block:(i + 1) * block, j * block:(j + 1) * block]) + [castle_probability]
             for i in range(rows) for j in range(cols)]
    return d["clf"].predict_proba(np.array(feats))[:, 1].reshape(rows, cols)
