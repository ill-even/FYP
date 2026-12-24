
"""
PRNU-PAD -- Sensor fingerprint attribution + AI-processing detection.
Self-contained inference module. No GPU, no PyTorch/diffusers required at
inference time -- Stable Diffusion was only used offline to generate
training data, it does not ship with this module.

Usage:
    from prnu_module import analyze_image
    result = analyze_image(color_image_bgr)   # BGR uint8, any resolution
"""
import pickle, os
import numpy as np
import cv2
import pywt
from scipy.ndimage import uniform_filter

_DIR = os.path.dirname(__file__)
with open(os.path.join(_DIR, "fingerprint_db.pkl"), "rb") as f:
    FINGERPRINT_DB = pickle.load(f)
with open(os.path.join(_DIR, "prnu_rf_model.pkl"), "rb") as f:
    MODEL = pickle.load(f)
with open(os.path.join(_DIR, "config.pkl"), "rb") as f:
    _CFG = pickle.load(f)

PCE_MATCH_THRESHOLD = _CFG["pce_threshold"]
WORKING_RESOLUTION = _CFG["working_resolution"]   # (512, 512) -- for the RF classifier
CROP_SIZE = _CFG["crop_size"]                     # 1024 -- for PCE attribution


def _wavelet_denoise(channel, wavelet="db8", levels=4):
    coeffs = pywt.wavedec2(channel, wavelet, level=levels)
    finest_cH, finest_cV, finest_cD = coeffs[-1]
    sigma = np.median(np.abs(finest_cD)) / 0.6745

    def wiener_shrink(subband, window=3):
        local_var = uniform_filter(subband ** 2, size=window)
        atten = np.clip(local_var - sigma ** 2, 0, None) / (local_var + 1e-9)
        return subband * atten

    new_coeffs = [coeffs[0]]
    for (cH, cV, cD) in coeffs[1:]:
        new_coeffs.append((wiener_shrink(cH), wiener_shrink(cV), wiener_shrink(cD)))
    denoised = pywt.waverec2(new_coeffs, wavelet)
    return denoised[:channel.shape[0], :channel.shape[1]]


def _extract_residual_color(color_image):
    return [ch.astype(np.float64) - _wavelet_denoise(ch.astype(np.float64))
            for ch in cv2.split(color_image)]


def _extract_features(residuals):
    luminance_residual = np.mean(residuals, axis=0)
    spectrum = np.fft.fft2(luminance_residual)
    mag = np.abs(np.fft.fftshift(spectrum))
    h, w = mag.shape
    cy, cx = h // 2, w // 2
    Y, X = np.ogrid[:h, :w]
    r = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
    max_r = r.max()
    band_energies = []
    for i in range(8):
        lo, hi = i * max_r / 8, (i + 1) * max_r / 8
        m = (r >= lo) & (r < hi)
        band_energies.append(float((mag[m] ** 2).mean()) if m.any() else 0.0)

    def norm_xcorr(a, b):
        a = (a - a.mean()).ravel(); b = (b - b.mean()).ravel()
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

    B, G, R = residuals
    return np.array(band_energies + [norm_xcorr(R, G), norm_xcorr(G, B), norm_xcorr(R, B)])


def _pce_test(luminance_residual, fingerprint, excl_radius=5):
    a = luminance_residual - luminance_residual.mean()
    b = fingerprint - fingerprint.mean()
    corr = np.fft.ifft2(np.fft.fft2(a) * np.conj(np.fft.fft2(b))).real
    peak_idx = np.unravel_index(np.argmax(corr), corr.shape)
    peak = corr[peak_idx]
    mask = np.ones_like(corr, dtype=bool)
    py, px = peak_idx
    mask[max(0, py - excl_radius):py + excl_radius, max(0, px - excl_radius):px + excl_radius] = False
    noise_energy = np.mean(corr[mask] ** 2)
    return float(peak ** 2 / (noise_energy + 1e-9))


def analyze_image(color_image):
    """color_image: BGR uint8 numpy array, ideally native/full resolution
    (needed for accurate PCE attribution -- a pre-downscaled image will
    still work for the PAD verdict but will skip camera attribution if
    smaller than CROP_SIZE)."""

    # --- Pathway 1: PAD classification (real vs AI-processed) -- needs 512x512 ---
    resized = cv2.resize(color_image, WORKING_RESOLUTION)
    residuals_resized = _extract_residual_color(resized)
    features = _extract_features(residuals_resized).reshape(1, -1)
    PAD_verdict = MODEL.predict(features)[0]
    PAD_confidence = float(MODEL.predict_proba(features).max())

    # --- Pathway 2: PCE camera attribution -- needs a native-res CENTER CROP,
    # never a resize, to preserve the fine per-pixel PRNU detail ---
    h, w = color_image.shape[:2]
    matched_camera, PCE_score, has_match = None, 0.0, False
    if h >= CROP_SIZE and w >= CROP_SIZE:
        y0, x0 = (h - CROP_SIZE) // 2, (w - CROP_SIZE) // 2
        cropped = color_image[y0:y0 + CROP_SIZE, x0:x0 + CROP_SIZE]
        residuals_full = _extract_residual_color(cropped)
        luminance_residual = np.mean(residuals_full, axis=0)
        scores = {dev: _pce_test(luminance_residual, fp) for dev, fp in FINGERPRINT_DB.items()}
        if scores:
            matched_camera, PCE_score = max(scores, key=scores.get), max(scores.values())
            has_match = PCE_score > PCE_MATCH_THRESHOLD

    if has_match and PAD_verdict == "REAL_CAMERA":
        message = f"High confidence: image likely from {matched_camera}"
    elif has_match and PAD_verdict == "AI_PROCESSED":
        message = (f"CAUTION: fingerprint matches {matched_camera} but pattern shows "
                   f"AI-processing signatures. Possible false attribution -- flag for manual review.")
    elif not has_match and PAD_verdict == "AI_PROCESSED":
        message = "No camera match; pattern consistent with AI-generated/processed content."
    else:
        message = "No camera match, but pattern is camera-like -- possibly an unknown/uncatalogued camera."

    return {
        "PAD_verdict": PAD_verdict,
        "PAD_confidence": PAD_confidence,
        "PCE_score": PCE_score,
        "matched_camera": matched_camera if has_match else None,
        "message": message,
    }
