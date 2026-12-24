"""Thin adapters: one function per module, all with the same shape --

    run_<module>(bundle: ImageBundle) -> dict

Each adapter hands the module the input format it was trained/built for
(path, BGR or grayscale), converts numpy scalars to plain Python, and attaches
the caveats that apply to that module's output. Heavy imports happen inside the
functions so one broken module can never stop the others from loading.
"""
from __future__ import annotations

import numpy as np

from .common import ImageBundle

CASTLE_TRAIN_SIZE = 512      # CASTLE was trained on native 512x512 BOSSBase covers
LSB_BLOCK = 128              # block size of the steganalysis map


# ---------------------------------------------------------------- ELA
def run_ela_module(bundle: ImageBundle) -> dict:
    from .ela import run_ela
    out = run_ela(bundle.bgr)
    if not bundle.is_jpeg:
        out["warnings"].append(
            f"Input is {bundle.file_format}, not JPEG: there is no JPEG history to analyse, so ELA "
            "results are low-confidence (compression history is expected to be empty).")
    return out


# ---------------------------------------------------------------- MEXA
def run_mexa_module(bundle: ImageBundle) -> dict:
    from .mexa import run_mexa
    return run_mexa(bundle.path)


# ---------------------------------------------------------------- PRNU-PAD
def _pad_real_photo_threshold():
    """Decision threshold for the PAD classifier recalibrated on genuine photos (tools/calibrate_prnu_pad.py), or None."""
    import json
    import os
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prnu", "pad_calibration.json")
    try:
        with open(path) as f:
            return float(json.load(f)["threshold_5pct"])
    except (OSError, KeyError, ValueError):
        return None


def run_prnu_module(bundle: ImageBundle) -> dict:
    from .prnu import prnu_module as p
    r = p.analyze_image(bundle.bgr)
    h, w = bundle.height, bundle.width
    attempted = h >= p.CROP_SIZE and w >= p.CROP_SIZE
    notes = []
    work_h, work_w = p.WORKING_RESOLUTION
    if min(h, w) < min(work_h, work_w):
        notes.append(f"Image ({w}x{h}) is smaller than the {work_w}x{work_h} working size and was UPSCALED for the "
                     "real-vs-AI classifier, which was trained on downsized/native images. Treat the PAD verdict as unreliable.")
    if not attempted:
        notes.append(f"Image is smaller than {p.CROP_SIZE}x{p.CROP_SIZE}: camera attribution (PCE) was skipped; "
                     "only the real-vs-AI-processed verdict is available.")
    verdict, conf = str(r["PAD_verdict"]), float(r["PAD_confidence"])
    out_verdict, out_conf, message, threshold = verdict, conf, str(r["message"]), _pad_real_photo_threshold()
    if threshold is not None:
        prob_ai = conf if verdict == "AI_PROCESSED" else 1 - conf
        out_verdict = "AI_PROCESSED" if prob_ai >= threshold else "REAL_CAMERA"
        out_conf = prob_ai if out_verdict == "AI_PROCESSED" else 1 - prob_ai
        if out_verdict != verdict:
            match = r["matched_camera"] if r["PCE_score"] > p.PCE_MATCH_THRESHOLD else None
            message = (f"High confidence: image likely from {match}" if match else
                       "No camera match, but pattern is camera-like -- possibly an unknown/uncatalogued camera.")
            notes.append(f"The PAD classifier's own call was {verdict.replace('_', ' ')} ({100 * prob_ai:.0f}% AI-processing "
                         f"likelihood), below the {100 * threshold:.0f}% threshold recalibrated on real photos (at 50% it "
                         "flagged most genuine photos).")
    phone = None
    from .prnu import phone_match
    if phone_match.available():
        # smartphone extension (prnu/phone_match.py): the original 20-camera match above is unchanged
        try:
            phone = phone_match.match(bundle.bgr)
        except Exception as e:      # never let the extension stop the original module
            notes.append(f"Phone fingerprint matching failed: {e}")
        if phone and phone["matched_phone"]:
            message += f" Sensor fingerprint matches the phone {phone['matched_label']} (PCE {phone['best_score']:.0f})."
        elif phone and phone["phones_compared"] == 0:
            notes.append("No enrolled phone has this photo's size or shape, so phone fingerprints were not compared.")
    return {
        "phone_match": phone,
        "PAD_verdict": out_verdict,
        "PAD_confidence": out_conf,
        "PAD_original_verdict": verdict,
        "PAD_threshold": threshold,
        "PCE_score": float(r["PCE_score"]),
        "matched_camera": None if r["matched_camera"] is None else str(r["matched_camera"]),
        "message": message,
        "pce_threshold": float(p.PCE_MATCH_THRESHOLD),
        "attribution_attempted": bool(attempted),
        "reference_devices": len(p.FINGERPRINT_DB),
        "notes": notes,
    }


# ---------------------------------------------------------------- CC-MAD
def run_ccmad_module(bundle: ImageBundle) -> dict:
    """CC-MAD runs as before; when its CLIP-probe extension is installed (ccmad/clip_probe.py) the verdict comes from
    CC-MAD's probability combined with the probe, and CC-MAD's own probability is kept in the output."""
    from .ccmad import run_ccmad
    from .ccmad import clip_probe
    from .ccmad.ccmad_module import DECISION_THRESHOLD
    out = run_ccmad(bundle.bgr)
    out["ccmad_original_probability"] = out["aigi_probability"]
    out["decision_branch"] = "CC-MAD"
    if clip_probe.available():
        ext = clip_probe.score(bundle.bgr, out["aigi_probability"])
        p = ext["combined_probability"]
        out.update(aigi_probability=p, aigi_confidence=max(p, 1 - p),
                   aigi_verdict="AI_GENERATED" if p >= DECISION_THRESHOLD else "REAL",
                   decision_branch="CC-MAD + CLIP probe")
    # provenance label written by the generator itself (ccmad/provenance.py): decisive when present
    from .ccmad import provenance
    try:
        prov = provenance.check(bundle.path) if bundle.path else None
    except Exception as e:              # a damaged header must never stop CC-MAD
        prov = {"ai_label": False, "details": [f"provenance check failed: {e}"]}
    out["provenance"] = prov
    if prov and prov["ai_label"]:
        out["model_probability"] = out["aigi_probability"]
        out.update(aigi_probability=max(out["aigi_probability"], 0.99), aigi_confidence=0.99, aigi_verdict="AI_GENERATED",
                   decision_branch=f"Provenance label ({prov['source']})")
    return out


# ---------------------------------------------------------------- CASTLE
def run_castle_module(bundle: ImageBundle) -> dict:
    """CASTLE's rich-model classifier runs as before on a native 512x512 centre crop (it was trained on 512x512
    BOSSBase covers; resizing would destroy embedding traces). It is extended with an LSB branch
    (castle/lsb_analysis.py, trained by tools/train_lsb_detector.py on real photos): sample pair analysis, chi-square
    and LSB-plane statistics of every colour channel, combined with CASTLE's own probability into one verdict.
    A JPEG file cannot carry LSB data (it does not survive JPEG saving), so for JPEGs CASTLE stays the only branch,
    with its threshold recalibrated on clean real photos (at the default 0.5 it flagged most clean photos)."""
    from .castle.castle_module import _extract_lsb, _triage, run_castle
    from .castle.lsb_analysis import castle_jpeg_threshold, detector_block_map, detector_probability
    gray = bundle.gray
    h, w = gray.shape
    size = CASTLE_TRAIN_SIZE
    if h >= size and w >= size:
        y0, x0 = (h - size) // 2, (w - size) // 2
        crop = np.ascontiguousarray(gray[y0:y0 + size, x0:x0 + size])
    else:
        y0 = x0 = 0
        crop = gray
    rich = run_castle(crop)
    castle_p = float(rich["stego_probability"])
    notes = []
    if crop.shape[0] != size or crop.shape[1] != size:
        notes.append("Image is smaller than CASTLE's 512x512 training size; its rich-model score is extrapolated.")

    if bundle.is_jpeg:
        threshold = castle_jpeg_threshold()
        probability, stego = castle_p, castle_p >= threshold
        flagged = np.asarray(rich["payload_map"], dtype=bool) if stego else np.zeros_like(rich["payload_map"], dtype=bool)
        region = {"y0": int(y0), "x0": int(x0), "height": int(crop.shape[0]), "width": int(crop.shape[1]), "block_size": 16}
        block_map, branch = None, "CASTLE rich model (JPEG file)"
        notes.append("JPEG file: data hidden in pixel LSBs does not survive JPEG saving, so the LSB branch does not apply "
                     f"and CASTLE's rich-model score decides (threshold {100 * threshold:.1f}%, recalibrated on clean photos). "
                     "Data hidden in JPEG DCT coefficients (F5, OutGuess, Steghide on JPEG) is only screened by it.")
        payload = _triage(_extract_lsb(crop, flagged, 16)) if stego and flagged.any() else "N/A"
    else:
        probability, threshold = detector_probability(bundle.bgr, castle_p)
        stego = probability >= threshold
        block_map = detector_block_map(bundle.bgr, castle_p, LSB_BLOCK) if stego else None
        flagged = block_map >= threshold if block_map is not None else np.zeros((max(1, h // LSB_BLOCK), max(1, w // LSB_BLOCK)), bool)
        region = {"y0": 0, "x0": 0, "height": int(h), "width": int(w), "block_size": LSB_BLOCK}
        branch = "CASTLE + LSB branch"
        notes.append(f"Combined score {100 * probability:.0f}% (CASTLE rich model {100 * castle_p:.0f}% plus the LSB branch; "
                     f"threshold {100 * threshold:.0f}%, set so that about 5% of clean real photos are flagged).")
        payload = _triage(_extract_lsb(gray, flagged, LSB_BLOCK)) if stego and flagged.any() else "N/A"
    return {
        "stego_verdict": "STEGO" if stego else "CLEAN",
        "stego_probability": float(probability),
        "decision_branch": branch,
        "lsb_threshold": float(threshold),
        "lsb_block_map": block_map,
        "payload_map": flagged,
        "payload_map_region": region,
        "payload_classification": str(payload),
        "rich_model_probability": castle_p,
        "analysed_fraction": float(crop.size / gray.size) if bundle.is_jpeg else 1.0,
        "notes": notes,
    }


# ---------------------------------------------------------------- EDIT-LOC (manipulation localisation)
def run_edit_loc_module(bundle: ImageBundle) -> dict:
    """Pixel-level manipulation map. Catches small local edits (e.g. an AI-inpainted face or sign) that the
    whole-image classifiers average away. Needs forensics_engine/edit_loc/weights/ (notebook 04)."""
    from .edit_loc import run_edit_loc
    r = run_edit_loc(bundle.bgr)
    return {
        "integrity_score": float(r["integrity_score"]),
        "regions": r["regions"],
        "manipulated_fraction": float(r["manipulated_fraction"]),
        "heatmap": r["heatmap"],
        "analysed_size": r["analysed_size"],
        "det_threshold": r["det_threshold"],
        "notes": [] if max(bundle.width, bundle.height) <= r["analysed_size"][0] + 2 else
                 [f"Analysed at {r['analysed_size'][0]}x{r['analysed_size'][1]} (downscaled for CPU time)."],
    }
