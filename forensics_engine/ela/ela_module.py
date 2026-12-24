"""AECH-ELA -- Adaptive ELA with Compression History Estimation (classical part).

Behaviour is identical to the notebook (FYP_ELA_v2) library that the CNN was
trained on: the only additions are `run_aech_ela_core` (needed by the CNN path,
which reuses the z-map) and a `baseline_table` argument on `hop_normalize`.

Usage:
    from forensics_engine.ela.ela_module import run_aech_ela
    tamper_mask, compression_history_report = run_aech_ela(color_image_bgr)
"""
import os
import pickle
import warnings

import cv2
import numpy as np
from scipy.fft import dctn
from skimage.morphology import binary_closing, binary_opening

_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(_DIR, "baseline_table.pkl"), "rb") as _f:
    _artifact = pickle.load(_f)

BASELINE_TABLE = _artifact["baseline_table"]
Z_THRESHOLD = _artifact["z_threshold"]
MAX_HOPS = _artifact["max_hops"]
DEFAULT_QFS = _artifact["default_qfs"]
BLOCK_SIZE = 8
CANDIDATE_QF_RANGE = range(35, 100, 3)
CONFIDENCE_FLOOR = 0.15


def _extract_blocks(gray):
    h, w = gray.shape
    h2, w2 = h - h % BLOCK_SIZE, w - w % BLOCK_SIZE
    g = gray[:h2, :w2].astype(np.float32)
    nb_y, nb_x = h2 // BLOCK_SIZE, w2 // BLOCK_SIZE
    return g.reshape(nb_y, BLOCK_SIZE, nb_x, BLOCK_SIZE).swapaxes(1, 2)


def _block_dct(blocks):
    return dctn(blocks, type=2, axes=(-2, -1), norm="ortho")


def _comb_strength(coef_values):
    hist, _ = np.histogram(coef_values, bins=200)
    hist = hist.astype(np.float64)
    hist -= hist.mean()
    spec = np.abs(np.fft.rfft(hist))
    spec[0] = 0
    return spec.max()


def find_best_alignment(gray):
    """Finds the true 8x8 JPEG grid offset (dx, dy)."""
    best_shift, best_score = (0, 0), -np.inf
    for dx in range(8):
        for dy in range(8):
            shifted = gray[dy:, dx:]
            if shifted.shape[0] < 16 or shifted.shape[1] < 16:
                continue
            blocks = _extract_blocks(shifted)
            d = _block_dct(blocks)
            score = _comb_strength(d[:, :, 1, 1].ravel())
            if score > best_score:
                best_score, best_shift = score, (dx, dy)
    return best_shift


def estimate_compression_history(gray_aligned):
    """JPEG-ghost style estimator: sweeps candidate QFs, recompresses, and
    looks for a valley in the residual error."""
    errors = {}
    for qf in CANDIDATE_QF_RANGE:
        ok, enc = cv2.imencode(".jpg", gray_aligned, [cv2.IMWRITE_JPEG_QUALITY, qf])
        recompressed = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
        errors[qf] = float(np.mean((gray_aligned.astype(np.float32) - recompressed.astype(np.float32)) ** 2))

    qfs_sorted = sorted(errors.keys())
    vals = np.array([errors[q] for q in qfs_sorted])
    min_idx = int(np.argmin(vals))
    best_qf = qfs_sorted[min_idx]

    is_real_valley = (0 < min_idx < len(vals) - 1
                      and vals[min_idx] < vals[min_idx - 1]
                      and vals[min_idx] < vals[min_idx + 1])
    confidence = float(1.0 - vals[min_idx] / (vals.mean() + 1e-9)) if is_real_valley else 0.0

    hop_count = 0
    if is_real_valley and confidence >= CONFIDENCE_FLOOR:
        hop_count = 1
        thresh = vals[min_idx] * 1.15
        for i in range(1, len(vals) - 1):
            if vals[i] < vals[i - 1] and vals[i] < vals[i + 1] and vals[i] <= thresh and i != min_idx:
                hop_count += 1
        hop_count = min(hop_count, MAX_HOPS)

    qf_sequence = [(best_qf, confidence)] if hop_count > 0 else []
    return qf_sequence, hop_count


def multi_reference_ela(color_image, qf_sequence):
    candidate_qfs = [qf for (qf, conf) in qf_sequence] + DEFAULT_QFS
    weighted_sum = np.zeros(color_image.shape[:2], dtype=np.float64)
    total_weight = 0.0
    for qf in candidate_qfs:
        ok, enc = cv2.imencode(".jpg", color_image, [cv2.IMWRITE_JPEG_QUALITY, int(qf)])
        recompressed = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        diff = np.mean(np.abs(color_image.astype(np.float32) - recompressed.astype(np.float32)), axis=2)
        weight = 0.1
        for (est_qf, conf) in qf_sequence:
            if qf == est_qf:
                weight = max(weight, 0.5 + conf)
        weighted_sum += weight * diff
        total_weight += weight
    return weighted_sum / total_weight


def qf_bucket(qf):
    return int(round(qf / 5.0) * 5)


def hop_normalize(ela_combined, hop_count, qf_sequence, baseline_table=None):
    """Converts raw ELA brightness into z-scores against the clean-image
    baseline for the matching compression history."""
    baseline_table = BASELINE_TABLE if baseline_table is None else baseline_table
    primary_qf = qf_sequence[0][0] if qf_sequence else 100
    key = (min(hop_count, MAX_HOPS), qf_bucket(primary_qf))
    if key in baseline_table:
        mu, sigma = baseline_table[key]
    else:
        same_hop_keys = [k for k in baseline_table if len(k) > 1 and k[0] == key[0]]
        if same_hop_keys:
            nearest = min(same_hop_keys, key=lambda k: abs(k[1] - key[1]))
            mu, sigma = baseline_table[nearest]
        else:
            mu, sigma = baseline_table.get(("GLOBAL",), (0.0, 1.0))
    sigma = max(sigma, 1e-6)
    return (ela_combined - mu) / sigma


def generate_mask(z_map, z_threshold=None, max_coverage=0.5):
    """Threshold + morphological open/close. If more than `max_coverage` of the
    frame is flagged, that's treated as an estimator failure (not genuine
    widespread tampering): returns an EMPTY mask and localization_reliable=False,
    so an unusable mask can never blank out a whole photo downstream (OCR)."""
    z_threshold = Z_THRESHOLD if z_threshold is None else z_threshold
    raw_mask = z_map > z_threshold
    with warnings.catch_warnings():   # skimage >= 0.26 deprecates binary_* (same behaviour, just noisy)
        warnings.simplefilter("ignore")
        opened = binary_opening(raw_mask)
        closed = binary_closing(opened)
    mask = closed.astype(np.uint8)
    if mask.mean() > max_coverage:
        return np.zeros_like(mask), False
    return mask, True


def run_aech_ela_core(color_image):
    """Alignment + compression history + multi-reference ELA map (no baseline
    needed yet). Returns (ela_combined, compression_history_report). Note that
    ela_combined is smaller than the input by the alignment shift."""
    gray = cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY)
    shift = find_best_alignment(gray)
    dy, dx = shift[1], shift[0]
    aligned_gray = gray[dy:, dx:] if (dy or dx) else gray
    aligned_color = color_image[dy:, dx:] if (dy or dx) else color_image

    qf_sequence, hop_count = estimate_compression_history(aligned_gray)
    ela_combined = multi_reference_ela(aligned_color, qf_sequence)

    report = {
        "block_alignment_shift": shift,
        "estimated_hop_count": hop_count,
        "estimated_qf_sequence": qf_sequence,
    }
    return ela_combined, report


def pad_z_map_to_image(z_map, image_shape, shift):
    """Puts an alignment-cropped z-map back into full-image coordinates."""
    h, w = image_shape[:2]
    if z_map.shape == (h, w):
        return z_map
    full_z = np.zeros((h, w), dtype=np.float64)
    dy, dx = shift[1], shift[0]
    full_z[dy:dy + z_map.shape[0], dx:dx + z_map.shape[1]] = z_map
    return full_z


def run_aech_ela(color_image):
    """Classical entry point. color_image: BGR uint8.
    Returns (tamper_mask, compression_history_report)."""
    ela_combined, report = run_aech_ela_core(color_image)
    z_map = hop_normalize(ela_combined, report["estimated_hop_count"], report["estimated_qf_sequence"])
    tamper_mask, localization_reliable = generate_mask(z_map)

    if tamper_mask.shape != color_image.shape[:2]:
        full_mask = np.zeros(color_image.shape[:2], dtype=np.uint8)
        dy, dx = report["block_alignment_shift"][1], report["block_alignment_shift"][0]
        full_mask[dy:dy + tamper_mask.shape[0], dx:dx + tamper_mask.shape[1]] = tamper_mask
        tamper_mask = full_mask

    report["z_map_max"] = float(z_map.max())
    report["z_map_mean"] = float(z_map.mean())
    report["localization_reliable"] = localization_reliable
    return tamper_mask, report
