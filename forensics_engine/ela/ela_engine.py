"""ELA engine: the entry point the pipeline calls.

Combines the two halves of AECH-ELA v2:
  * classical AECH-ELA  -> compression_history_report (+ fallback tamper mask)
  * TamperNetTwoStream  -> primary tamper mask (multi-scale sliding window)

Why the CNN sits on top of the classical stage instead of replacing it: the
CNN takes the classical hop-normalised z-map as one of its input channels, so
the classical stage always runs.

Working resolution: the CNN and the baseline table were trained/calibrated on
images of at most 900 px on the long side, so the z-map + CNN run on a copy
capped at that size (exactly as in training). A resize destroys the original
JPEG block grid, so for larger images the compression history is estimated
separately on a native-resolution centre crop instead.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import ela_module as classical

MAX_WORKING_DIM = 900          # same cap as training (build_sample)
NATIVE_CROP = 1024             # native-resolution crop used for compression history on big images
MAX_MASK_COVERAGE = 0.5        # same safety cap as the classical stage
_CNN_CACHE = {}


def _get_cnn(device=None):
    import torch  # imported lazily so the classical path works without torch
    from . import tampernet
    dev = tampernet.pick_device() if device is None else torch.device(device)
    key = str(dev)
    if key not in _CNN_CACHE:
        model, cfg = tampernet.load_tampernet(dev)
        _CNN_CACHE[key] = (model, cfg, dev)
    return _CNN_CACHE[key]


def _downscale(img, max_dim):
    h, w = img.shape[:2]
    if max(h, w) <= max_dim:
        return img, 1.0
    scale = max_dim / max(h, w)
    return cv2.resize(img, (int(w * scale), int(h * scale))), scale


def _native_crop(img, size=NATIVE_CROP):
    h, w = img.shape[:2]
    ch, cw = min(h, size), min(w, size)
    y0 = ((h - ch) // 2) // 8 * 8      # multiples of 8 keep the JPEG grid alignment
    x0 = ((w - cw) // 2) // 8 * 8
    return img[y0:y0 + ch, x0:x0 + cw]


def _upscale_mask(mask, out_hw):
    h, w = out_hw
    if mask.shape == (h, w):
        return mask.astype(np.uint8)
    return cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)


def _real_photo_threshold():
    """TamperNet's window threshold recalibrated on genuine real-world photos (forensics_engine/localiser_calibration.json,
    tools/calibrate_localisers.py): at the trained threshold of 0.5 the mask flagged 77% of genuine photos."""
    import json
    import os
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "localiser_calibration.json")
    try:
        with open(p, encoding="utf-8") as f:
            return float(json.load(f).get("ela_real_photo_threshold", 0.0))
    except (OSError, ValueError):
        return 0.0


def run_ela(bgr, use_cnn=True, device=None):
    """bgr: uint8 HxWx3 (native resolution).

    Returns dict with
      tamper_mask                 uint8 HxW at the ORIGINAL image size (1 = suspected edit)
      mask_source                 'cnn_sliding_window' | 'classical' | 'none'
      mask_coverage               fraction of pixels flagged
      localization_reliable       False if the mask was discarded as an estimator failure
      compression_history_report  {block_alignment_shift, estimated_hop_count,
                                   estimated_qf_sequence, z_map_max, z_map_mean,
                                   localization_reliable}
      compression_history_source  'working_image' | 'native_crop'
      cnn                         {ran, max_window_probability, scan_threshold, error}
      warnings                    list[str]
    """
    warnings = []
    orig_hw = bgr.shape[:2]
    work, _scale = _downscale(bgr, MAX_WORKING_DIM)

    # ---- classical stage on the working image (identical to training) ----
    ela_combined, core = classical.run_aech_ela_core(work)
    z_small = classical.hop_normalize(ela_combined, core["estimated_hop_count"], core["estimated_qf_sequence"])
    z_map = classical.pad_z_map_to_image(z_small, work.shape, core["block_alignment_shift"])
    classical_mask_small, classical_reliable = classical.generate_mask(z_small)
    if classical_mask_small.shape != work.shape[:2]:
        full = np.zeros(work.shape[:2], dtype=np.uint8)
        dy, dx = core["block_alignment_shift"][1], core["block_alignment_shift"][0]
        full[dy:dy + classical_mask_small.shape[0], dx:dx + classical_mask_small.shape[1]] = classical_mask_small
        classical_mask_small = full

    report = dict(core)
    report["z_map_max"] = float(z_small.max())
    report["z_map_mean"] = float(z_small.mean())
    report["localization_reliable"] = bool(classical_reliable)
    history_source = "working_image"

    # ---- big images: recover the real compression history from native pixels ----
    if work.shape[:2] != orig_hw:
        try:
            _, native = classical.run_aech_ela_core(_native_crop(bgr))
            report["block_alignment_shift"] = native["block_alignment_shift"]
            report["estimated_hop_count"] = native["estimated_hop_count"]
            report["estimated_qf_sequence"] = native["estimated_qf_sequence"]
            history_source = "native_crop"
        except Exception as exc:  # keep the working-image estimate
            warnings.append(f"Native-resolution compression history failed ({exc}); using the resized image's estimate, which is unreliable.")
    if history_source == "working_image" and work.shape[:2] != orig_hw:
        warnings.append("Image was downscaled for ELA; compression history comes from the resized copy and is unreliable.")

    # ---- primary mask: CNN sliding window ----
    cnn_info = {"ran": False, "max_window_probability": None, "scan_threshold": None, "error": None}
    mask_small, mask_source, reliable = None, "none", True

    if use_cnn:
        try:
            from . import tampernet
            model, cfg, dev = _get_cnn(device)
            # The real-photo threshold was calibrated on the highest window classification score, so it gates that score.
            # The mask itself keeps the trained threshold, because the pixel map is an average over windows and rarely
            # gets near the window score.
            gate, thr = _real_photo_threshold(), float(cfg["scan_threshold"])
            prob_map, max_prob = tampernet.scan_sliding_window(work, z_map, model, dev,
                                                               patch_size=int(cfg["img_size"]))
            cand = (prob_map > thr).astype(np.uint8) if max_prob >= gate else np.zeros(prob_map.shape, dtype=np.uint8)
            cnn_info.update(ran=True, max_window_probability=float(max_prob), scan_threshold=thr, window_gate=gate)
            if cand.mean() > MAX_MASK_COVERAGE:
                mask_small, mask_source, reliable = np.zeros_like(cand), "cnn_sliding_window", False
                warnings.append("CNN mask covered more than 50% of the image and was discarded as unreliable.")
            else:
                mask_small, mask_source, reliable = cand, "cnn_sliding_window", True
        except Exception as exc:  # torch missing, weights missing, out of memory ...
            cnn_info["error"] = f"{type(exc).__name__}: {exc}"
            warnings.append(f"CNN mask unavailable ({cnn_info['error']}); fell back to classical ELA mask.")

    if mask_small is None:  # fallback (or use_cnn=False)
        mask_small, mask_source, reliable = classical_mask_small, "classical", bool(classical_reliable)
        if not classical_reliable:
            warnings.append("Classical ELA flagged >50% of the image; mask discarded as unreliable.")

    tamper_mask = _upscale_mask(mask_small, orig_hw)
    return {
        "tamper_mask": tamper_mask,
        "mask_source": mask_source,
        "mask_coverage": float(tamper_mask.mean()),
        "localization_reliable": bool(reliable),
        "compression_history_report": report,
        "compression_history_source": history_source,
        "cnn": cnn_info,
        "warnings": warnings,
    }
