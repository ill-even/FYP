"""Runs one full analysis (Forensics Engine -> PAKGEO pipelines 1-3 -> Fusion)
through backend.py and packages the result as a JSON-ready "case" for the UI.

All display formatting happens here and in plain.py, which turns every score
into YES, NO or NOT SURE, so the UI only prints ready texts.
"""
from __future__ import annotations

import base64
import datetime as _dt
import os
import time
import traceback

import cv2
import numpy as np

import backend
from desktop.config import data_paths
from forensics_engine.pipeline import to_jsonable
from pakgeo.common import PipelineOutput
from pakgeo.common.regions import describe_area, in_area, normalize_area
from pakgeo.fusion.fusion_engine import run_fusion
from pakgeo.common.geo import haversine_km
from .plain import NO, UNSURE, YES, city_sure, exact_sure, overall, plain, plain_list, yes, EASY_MIN

# (key, label, share of the progress bar)
STAGES = [
    ("ela", "AECH-ELA · tamper localisation", 0.12),
    ("mexa", "MEXA · metadata analysis", 0.03),
    ("prnu", "PRNU-PAD · sensor fingerprint", 0.08),
    ("ccmad", "CC-MAD · AI-generation detector", 0.20),
    ("castle", "CASTLE · steganalysis", 0.05),
    ("editloc", "EDIT-LOC · edit localisation", 0.06),
    ("gapx3", "GAP X3 · forensic fusion", 0.02),
    ("p1", "PIPELINE 1 · metadata geolocation", 0.02),
    ("p2", "PIPELINE 2 · OCR + gazetteer", 0.20),
    ("p3", "PIPELINE 3 · satellite + regional style", 0.25),
    ("fusion", "PAKGEO FUSION · ranking", 0.03),
]
_START = {}
_acc = 0.0
for _k, _l, _w in STAGES:
    _START[_k] = _acc
    _acc += _w

MODULE_LABELS = {"ela": "AECH-ELA", "mexa": "MEXA", "prnu": "PRNU-PAD", "ccmad": "CC-MAD", "castle": "CASTLE",
                 "editloc": "EDIT-LOC"}


# ---------------------------------------------------------------- formatting
def km(x):
    if x is None:
        return "—"
    return f"{x * 1000:.0f} m" if x < 1 else f"{x:.1f} km"


def _status_from_prob(p, hi=0.7, mid=0.4):
    if p is None:
        return "OFFLINE"
    return "ANOMALY" if p >= hi else "SUSPICIOUS" if p >= mid else "CLEAN"


def _b64_jpeg(img_bgr, max_side=960, quality=85):
    h, w = img_bgr.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        img_bgr = cv2.resize(img_bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else None


def _tamper_overlay(img, mask):
    if mask is None or not np.any(mask):
        return None
    m = (mask > 0).astype(np.uint8)
    red = img.copy()
    red[m > 0] = (40, 40, 235)
    out = cv2.addWeighted(img, 0.55, red, 0.45, 0)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (60, 60, 255), max(1, img.shape[1] // 400))
    return _b64_jpeg(out)


def _draw_boxes(img, boxes, colour=(40, 40, 235)):
    out = img.copy()
    t = max(2, img.shape[1] // 300)
    for x0, y0, x1, y1 in boxes:
        cv2.rectangle(out, (x0, y0), (x1, y1), colour, t)
    return out


def _heat_overlay(img, heat, boxes=(), alpha=0.5):
    """heat in [0, 1] -> inferno-coloured overlay where the heat is meaningful, plus red boxes."""
    h = np.clip(heat, 0, 1)
    colour = cv2.applyColorMap((h * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    a = (np.clip((h - 0.15) / 0.6, 0, 1) * alpha)[..., None]
    out = (img * (1 - a) + colour * a).astype(np.uint8)
    return _b64_jpeg(_draw_boxes(out, boxes))


def _ela_overlay(img, mask):
    """Texture-normalised error-level heat map + the CNN tamper mask as thin red contours."""
    try:
        from forensics_engine.localization import ela_error_map
        heat = ela_error_map(img)
    except Exception:
        return _tamper_overlay(img, mask) if mask is not None else None
    h = np.clip(heat, 0, 1)
    colour = cv2.applyColorMap((h * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    a = (np.clip((h - 0.15) / 0.6, 0, 1) * 0.6)[..., None]
    out = (img * (1 - a) + colour * a).astype(np.uint8)
    if mask is not None and np.any(mask):
        contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, (60, 60, 255), max(1, img.shape[1] // 500))
    return _b64_jpeg(out)


def _noise_overlay(img, boxes):
    try:
        from forensics_engine.localization import noise_inconsistency_map
        heat, _, _ = noise_inconsistency_map(img)
    except Exception:
        return None
    return _heat_overlay(img, heat, boxes, alpha=0.6)


def _spectrum_image(img, side=512):
    """Log-magnitude Fourier spectrum of the noise residual (what CC-MAD's frequency branch looks at). Camera photos
    give an even, structureless texture; generator upsampling leaves bright dots or lines at regular positions."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    s = min(1.0, side / max(g.shape))
    g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else g
    g = g.astype(np.float32)
    res = g - cv2.medianBlur(g.astype(np.uint8), 3).astype(np.float32)
    res *= np.outer(np.hanning(res.shape[0]), np.hanning(res.shape[1])).astype(np.float32)
    mag = cv2.GaussianBlur(np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(res)))).astype(np.float32), (0, 0), 1.2)
    lo, hi = np.percentile(mag, (5, 99.7))
    u8 = (np.clip((mag - lo) / (hi - lo + 1e-9), 0, 1) * 255).astype(np.uint8)
    return _b64_jpeg(cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO))


def _lsb_overlay(img, rate_map, block, threshold=0.5):
    """Per-block LSB detector scores as a heat overlay: only blocks above the decision threshold are coloured."""
    if rate_map is None:
        return None
    h, w = img.shape[:2]
    heat = np.zeros((h, w), dtype=np.float32)
    for r in range(rate_map.shape[0]):
        for c in range(rate_map.shape[1]):
            heat[r * block:(r + 1) * block, c * block:(c + 1) * block] = rate_map[r, c]
    shown = np.clip((heat - threshold) / max(1e-6, 1 - threshold), 0, 1)
    colour = cv2.applyColorMap((shown * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    a = (np.where(heat >= threshold, 0.35 + 0.45 * shown, 0.0))[..., None]
    gray = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return _b64_jpeg((gray * (1 - a) + colour * a).astype(np.uint8))


def _patch_overlay(img, patch_map, lo=0.5):
    """CLIP-probe patch scores (16 x 16 grid over the picture) as a heat overlay; only patches above `lo` are coloured."""
    h, w = img.shape[:2]
    heat = cv2.resize(np.asarray(patch_map, dtype=np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    shown = np.clip((heat - lo) / (1 - lo), 0, 1)
    colour = cv2.applyColorMap((shown * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    a = (np.where(heat >= lo, 0.25 + 0.5 * shown, 0.0))[..., None]
    return _b64_jpeg((img * (1 - a) + colour * a).astype(np.uint8))


def _dct_histogram(img, coef=(0, 1), span=40):
    """Histogram of one low-frequency DCT coefficient over the image's 8x8 JPEG grid (centre crop, native pixels).
    One JPEG save leaves evenly spaced spikes at multiples of that coefficient's quantisation step; a second save at a
    different quality leaves a periodic pattern of tall and empty bins (double quantisation); a never-compressed image
    gives a smooth curve."""
    from forensics_engine.ela.ela_module import _block_dct, _extract_blocks, find_best_alignment
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    c = 1024
    if h > c or w > c:
        y0, x0 = max(0, (h - c) // 2) // 8 * 8, max(0, (w - c) // 2) // 8 * 8
        g = g[y0:y0 + c, x0:x0 + c]
    dx, dy = find_best_alignment(g)
    vals = _block_dct(_extract_blocks(g[dy:, dx:]) - 128.0)[:, :, coef[0], coef[1]].ravel()
    counts, _ = np.histogram(np.round(vals), bins=np.arange(-span - 0.5, span + 1.5))
    return {"x0": -span, "counts": counts.astype(int).tolist(), "coef": f"({coef[0]},{coef[1]})"}


def _compression_chart(img, jh):
    try:
        hist = _dct_histogram(img)
    except Exception:
        hist = None
    if not jh and not hist:
        return None
    return {"kind": "jpeg", "ghost": [[int(q), float(e)] for q, e in (jh or {}).get("curve", [])],
            "valleys": [int(q) for q in (jh or {}).get("earlier_qualities", [])], "own": (jh or {}).get("file_quality"),
            "hist": hist}


def _compression_card(img, path, fr):
    """Compression history card from forensics_engine/ela/jpeg_history.py (file quantisation table + JPEG ghosts)."""
    from forensics_engine.ela import jpeg_history
    try:
        jh = jpeg_history.analyse(img, path)
    except Exception as exc:
        return {"key": "compression", "title": "JPEG Compression History", "module": "AECH-ELA", "status": "OFFLINE",
                "metric": "—", "metric_label": "unavailable", "bar": None, "summary": f"{type(exc).__name__}: {exc}",
                "details": [], "notes": [], "reliability": None, "image": None}
    own, earlier, saves = jh["file_quality"], jh["earlier_qualities"], jh["saves"]
    qs = ", ".join(f"Q{q}" for q in earlier)
    if own is not None:
        summary = f"JPEG file, last saved at quality Q{own}." + (
            f" The DCT histogram has the empty bins left by an earlier save at {qs}: the image was compressed before this file was saved."
            if earlier else " No trace of an earlier JPEG save.")
    elif earlier:
        summary = f"Stored without JPEG compression, but the DCT histogram shows it was a JPEG at {qs} before."
    else:
        summary = "Stored without JPEG compression, and no trace of an earlier JPEG save."
    return {
        "key": "compression", "title": "JPEG Compression History", "module": "AECH-ELA",
        "status": "SUSPICIOUS" if earlier else "CLEAN",
        "metric": yes(bool(earlier)), "metric_label": "saved as JPEG before?", "bar": None,
        "summary": summary,
        "details": [{"label": "JPEG saves found", "value": str(saves)},
                    {"label": "Last save quality (file header)", "value": f"Q{own}" if own is not None else "not a JPEG"},
                    {"label": "Earlier save quality (DCT double quantisation)", "value": qs or "none found"}],
        "notes": [], "reliability": _reliability(fr, "ela"), "image": None, "chart": _compression_chart(img, jh),
    }


def _provenance_rows(prov):
    if not prov:
        return []
    if prov.get("ai_label"):
        gens = ", ".join(prov.get("generators") or []) or "generator not named"
        return [{"label": "Provenance label in the file", "value": f"AI-GENERATED · {prov['source']} · {gens}"}]
    if prov.get("c2pa_present"):
        return [{"label": "Provenance label in the file", "value": "Content Credentials without an AI claim"}]
    return [{"label": "Provenance label in the file", "value": "none (removed by re-saving, or never added)"}]


def _ai_chart(ai, c_out, pr):
    """What each AI-generation signal says on its own, measured against its own decision threshold."""
    from forensics_engine.ccmad.ccmad_module import DECISION_THRESHOLD
    rows = []
    if c_out.get("ccmad_original_probability") is not None:
        rows.append({"label": "CC-MAD", "answer": yes(c_out["ccmad_original_probability"] >= DECISION_THRESHOLD)})
    if "CLIP probe" in c_out.get("decision_branch", "") or c_out.get("model_probability") is not None:
        rows.append({"label": "CC-MAD + CLIP probe",
                     "answer": yes(c_out.get("model_probability", ai["probability"]) >= DECISION_THRESHOLD)})
    if pr is not None:
        rows.append({"label": "PRNU-PAD sensor noise", "answer": yes(pr["pad"] == "AI_PROCESSED")})
    return {"kind": "answers", "rows": rows} if rows else None


def _payload_overlay(img, payload_map, region):
    if payload_map is None or not np.any(payload_map):
        return None
    gray = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    out = gray.copy()
    b = region["block_size"]
    for r, c in zip(*np.nonzero(payload_map)):
        y, x = region["y0"] + r * b, region["x0"] + c * b
        cv2.rectangle(out, (x, y), (x + b - 1, y + b - 1), (80, 200, 120), -1)
    out = cv2.addWeighted(gray, 0.5, out, 0.5, 0)
    cv2.rectangle(out, (region["x0"], region["y0"]),
                  (region["x0"] + region["width"] - 1, region["y0"] + region["height"] - 1), (246, 130, 59), 2)
    return _b64_jpeg(out)


# ---------------------------------------------------------------- forensic cards
RELIABILITY_TEXT = {"HIGH": "This test is rarely wrong.", "MODERATE": "This test is usually right. Check it by eye.",
                    "LOW": "This test is often wrong on its own. Use it as a hint."}


def _reliability(fr, key):
    r = (fr.get("module_reliability") or {}).get(key)
    return {"level": r["level"], "basis": RELIABILITY_TEXT[r["level"]]} if r else None


def _phone_rows(pm, exif_make):
    """Detail rows for the smartphone fingerprint extension (forensics_engine/prnu/phone_match.py)."""
    if not pm:
        return []
    if pm["matched_phone"]:
        rows = [{"label": "Phone named by sensor fingerprint", "value": f"{pm['matched_label']} (PCE {pm['best_score']:.0f}, "
                 f"{pm['comparison']})"}]
        if exif_make and pm["matched_brand"].lower() not in str(exif_make).lower():
            rows.append({"label": "Fingerprint vs file", "value": f"CONFLICT: file says {exif_make}, "
                         f"sensor says {pm['matched_brand']}"})
        return rows
    return [{"label": "Phone named by sensor fingerprint",
             "value": f"no match among {pm['phones_enrolled']} enrolled phones ({pm['phones_compared']} compared)"}]


ORIGIN_TEXT = {
    "REAL CAMERA": "The sensor noise matches a known camera fingerprint: the photo was taken by a real camera.",
    "REAL UNKNOWN CAMERA": "The sensor noise is camera-like but does not match any enrolled fingerprint: a real photo "
                           "from a camera outside the reference set.",
    "AI GENERATED": "The image shows no real camera sensor pattern and the AI-generation evidence is positive.",
}


# AI-generation wording (display only; CC-MAD's own verdict and Gap X3 still use DECISION_THRESHOLD 0.5). Measured on
# data/eval/ai_modern (2026-12-27): real photos scoring >= 0.8 were 6.7% of DOCCI and 0% of ImageNet (40% and 13% at
# >= 0.5), while most AI images score above 0.8. So 0.5-0.8 reads "LIKELY AI" rather than a hard "AI GENERATED".
AI_STRONG = 0.8


def ai_answer(p):
    from forensics_engine.ccmad.ccmad_module import DECISION_THRESHOLD
    return YES if p >= AI_STRONG else UNSURE if p >= DECISION_THRESHOLD else NO


def ai_label(p):
    from forensics_engine.ccmad.ccmad_module import DECISION_THRESHOLD
    return "AI GENERATED" if p >= AI_STRONG else "LIKELY AI" if p >= DECISION_THRESHOLD else "REAL"


def _image_origin(pr, ai):
    """Real camera / Real unknown camera / AI generated (the three classes the supervisor asked for). A fingerprint
    match is physical evidence of a real sensor, so it wins; otherwise the AI-generation detector decides at its strong
    level (AI_STRONG), or from its normal level when the sensor-noise classifier also calls AI. The sensor-noise call
    alone is too weak to overrule the detector (it flagged 7% of genuine Mapillary photos, with the detector's
    agreement 0%, and lost no AI image: 583-file test), and it made this card contradict the AI card."""
    from forensics_engine.ccmad.ccmad_module import DECISION_THRESHOLD
    pm = pr.get("phone_match") or {}
    if pr.get("matched_camera") or pm.get("matched_phone"):
        return "REAL CAMERA"
    p = (ai or {}).get("probability", 0)
    if p >= AI_STRONG or (pr["pad"] == "AI_PROCESSED" and p >= DECISION_THRESHOLD):
        return "AI GENERATED"
    return "REAL UNKNOWN CAMERA"


def build_forensic_cards(result):
    """One card per finding, already formatted for display."""
    fr = result["forensic_report"]
    outs = result["module_outputs"]
    status = result["module_status"]
    img = result["bundle"].bgr
    cards = []

    def offline(key, title):
        err = (status.get(key) or {}).get("error") or "module did not run"
        cards.append({"key": key, "title": title, "module": MODULE_LABELS[key], "status": "OFFLINE",
                      "metric": "—", "metric_label": "unavailable", "bar": None, "summary": err,
                      "details": [], "notes": [], "reliability": _reliability(fr, key), "image": None})

    # EDIT-LOC -- manipulation localisation (small AI edits)
    lv = fr.get("localisation_verdict")
    t_out = outs.get("editloc")
    loc_boxes = (lv or {}).get("regions") or []
    loc_found = bool(lv and lv["edit_found"])
    if lv is None:
        offline("editloc", "AI Edit / Manipulation Localisation")
    else:
        cards.append({
            "key": "editloc", "title": "AI Edit / Manipulation Localisation", "module": "EDIT-LOC",
            "status": ("ANOMALY" if lv["integrity_score"] >= 0.5 + lv["det_threshold"] / 2 else "SUSPICIOUS") if loc_found
                      else "CLEAN",
            "metric": yes(loc_found), "metric_label": "edited part found?", "bar": None,
            "summary": (f"{len(loc_boxes)} manipulated region(s) localised, outlined in red."
                        if loc_found else "No manipulated region localised."),
            "details": [{"label": "Regions", "value": str(len(loc_boxes))},
                        {"label": "Corroborated by ELA", "value": yes(lv.get("ela_corroborated_regions", 0))}],
            "notes": (t_out or {}).get("notes", []), "reliability": None,
            "image": _heat_overlay(img, t_out["heatmap"], loc_boxes if loc_found else []) if t_out else None,
            "image_caption": ("Colour is EDIT-LOC's estimate, pixel by pixel, of how likely that part of the photo was edited "
                              "(no colour = unedited, yellow = most likely edited). Only regions inside a red box passed the "
                              "decision threshold; faint colour without a box is normal on genuine photos."),
        })

    # ELA -- tamper localisation
    ela = fr.get("ela_verdict")
    if ela is None:
        offline("ela", "Tamper Localisation")
    else:
        cov = ela["mask_coverage"]
        flagged = cov >= 0.005
        st = ("ANOMALY" if ela["localization_reliable"] else "SUSPICIOUS") if flagged else "CLEAN"
        cards.append({
            "key": "ela", "title": "Tamper Localisation", "module": "AECH-ELA", "status": st,
            "metric": UNSURE if flagged else NO, "metric_label": "tampered area found?", "bar": None,
            "summary": ("Regions with inconsistent error levels were found (CNN mask outlined in red; heat = error level "
                        "relative to texture, bright where a region was saved fewer times). This test alone also marks some "
                         "real photos, so it asks for a check by eye and does not decide." if flagged
                        else "No region with inconsistent error levels was found."),
            "details": [{"label": "Mask source", "value": ela["tamper_mask_source"].replace("_", " ")},
                        {"label": "Localisation reliable", "value": "Yes" if ela["localization_reliable"] else "No"}],
            "notes": ela["warnings"], "reliability": _reliability(fr, "ela"),
            "image": _ela_overlay(img, outs["ela"]["tamper_mask"] if outs.get("ela") else None),
            "image_caption": ("Bright areas re-save differently from the rest of the photo once texture is allowed for, as "
                              "content pasted or regenerated after the last save does. Edges and fine texture always glow a "
                              "little, so judge the red outlines (regions where the TamperNet CNN passed its threshold), not "
                              "the glow. No red outline means nothing passed."),
        })
        cards.append(_compression_card(img, getattr(result["bundle"], "path", None), fr))

    # CC-MAD -- AI generated
    ai = fr.get("aigi_verdict")
    if ai is None:
        offline("ccmad", "AI-Generated Imagery")
    else:
        c_out = outs.get("ccmad") or {}
        label = ai_label(ai["probability"])
        st = _status_from_prob(ai["probability"], hi=AI_STRONG)
        summary = f"Verdict: {label}."
        if label == "LIKELY AI":
            summary += (" Some sharp, heavily processed real photos look like this too, so this is a warning to check, "
                        "not a final call.")
        if loc_found and st == "CLEAN":
            st = "SUSPICIOUS"
            summary += (" CC-MAD scores the whole image, but a localised manipulation was found (outlined): a small "
                        "AI edit can sit inside an otherwise real photo without moving the whole-image score.")
        cards.append({
            "key": "ccmad", "title": "AI-Generated Imagery", "module": "CC-MAD",
            "status": st,
            "metric": ai_answer(ai["probability"]), "metric_label": "AI generated?", "bar": None,
            "summary": summary,
            "details": ([{"label": "Decided by", "value": c_out.get("decision_branch", "CC-MAD")}]
                        if c_out.get("decision_branch") else [])
                       + _provenance_rows(c_out.get("provenance")),
            "notes": [],
            "reliability": _reliability(fr, "ccmad"),
            # CC-MAD and its CLIP branch judge the whole image and do not say where; a per-patch view of the CLIP probe
            # was tested and rejected (it coloured 93% of a genuine photo it had correctly called real), and the old
            # noise spectrum looked the same on every photo. The card shows EDIT-LOC's boxes when it found an edit.
            "chart": _ai_chart(ai, c_out, fr.get("prnu_verdict")),
            "image": _b64_jpeg(_draw_boxes(img, loc_boxes)) if loc_found else None,
            "image_caption": ("Red boxes are the edited regions EDIT-LOC found; CC-MAD scores the whole image."
                              if loc_found else None),
        })

    # PRNU-PAD -- image origin. Shown as one of three classes, never as a named camera or phone: no fingerprint
    # database can hold every camera, so naming devices promises something no system can deliver.
    pr = fr.get("prnu_verdict")
    if pr is None:
        offline("prnu", "Sensor Fingerprint · Image Origin")
    else:
        origin = _image_origin(pr, ai)
        cards.append({
            "key": "prnu", "title": "Sensor Fingerprint · Image Origin", "module": "PRNU-PAD",
            "status": {"AI GENERATED": "ANOMALY", "REAL CAMERA": "CLEAN"}.get(origin, "CLEAN"),
            "metric": origin, "metric_label": "image origin", "bar": None,
            "summary": ORIGIN_TEXT[origin] + (f" The AI-generation detector rates the image LIKELY AI, "
                                              "below the level where the origin is called "
                                              "AI GENERATED." if origin != "AI GENERATED" and ai
                                              and ai_label(ai["probability"]) == "LIKELY AI" else ""),
            "details": [{"label": "Origin", "value": origin},
                        {"label": "Sensor noise looks AI-processed", "value": yes(pr["pad"] == "AI_PROCESSED")},
                        {"label": "Matches a known camera", "value": yes(origin == "REAL CAMERA")}],
            "notes": [n for n in pr["notes"] if "phone" not in n.lower()],
            "image_caption": ("Every camera sensor leaves the same faint noise all over a photo. Each block's noise is compared "
                              "with other blocks of the same brightness; bright blocks have noise unlike the rest, as pasted or "
                              "AI-generated content does. Smooth sky, blur and heavy JPEG also light up, so it points to places "
                              "to check rather than proving an edit. Red boxes are regions EDIT-LOC localised."),
            "reliability": _reliability(fr, "prnu"),
            "image": _noise_overlay(img, loc_boxes if loc_found else []),
        })

    # CASTLE -- steganography (rich model, extended with the LSB branch for lossless files)
    sg = fr.get("stego_verdict")
    if sg is None:
        offline("castle", "Steganography")
    else:
        c_out = outs.get("castle") or {}
        thr = c_out.get("lsb_threshold", 0.5)
        found = sg["verdict"] == "STEGO"
        if found and c_out.get("lsb_block_map") is not None:
            image = _lsb_overlay(img, c_out["lsb_block_map"], c_out["payload_map_region"]["block_size"], thr)
            image_note = ("The detector run on each 128-pixel block. Coloured blocks are the ones whose least significant "
                          "bits (the last bit of every pixel value, where hiding tools write data) look like hidden data "
                          "rather than a normal photo; the brighter, the stronger. Uncoloured blocks look normal.")
        elif found and c_out.get("payload_map") is not None:
            image = _payload_overlay(img, c_out["payload_map"], c_out["payload_map_region"])
            image_note = ("Blue frame: the centre region CASTLE analysed. Green: its noisiest blocks, where an embedding tool "
                          "would hide data. This shows where CASTLE looked, not where data was found.")
        else:
            image, image_note = None, None
        cards.append({
            "key": "castle", "title": "Steganography", "module": "CASTLE",
            "status": ("ANOMALY" if sg["probability"] >= thr + (1 - thr) / 2 else "SUSPICIOUS") if found else "CLEAN",
            "metric": yes(found), "metric_label": "hidden data found?", "bar": None,
            "summary": (f"Possible hidden payload. Triage: {sg['payload_type'].replace('_', ' ').lower()}."
                        if found else "No statistically significant embedding detected."),
            "details": [{"label": "Verdict", "value": sg["verdict"]},
                        {"label": "Decided by", "value": c_out.get("decision_branch", "CASTLE")},
                        {"label": "Payload class", "value": sg["payload_type"].replace("_", " ")}],
            "notes": sg["notes"],
            "image_caption": image_note,
            "reliability": _reliability(fr, "castle"),
            "image": image,
        })

    # MEXA -- metadata
    md = fr.get("metadata_verdict")
    if md is None:
        offline("mexa", "Metadata Integrity")
    else:
        n = len(md["anomaly_flags"])
        sev = md["severity"]
        cards.append({
            "key": "mexa", "title": "Metadata Integrity", "module": "MEXA",
            "status": {"HIGH": "ANOMALY", "MEDIUM": "SUSPICIOUS"}.get(sev, "CLEAN"),
            "metric": yes(n), "metric_label": "metadata problem found?", "bar": None,
            "summary": f"Severity {sev}." + (" Flags: " + ", ".join(f.replace("_", " ").lower() for f in md["anomaly_flags"])
                                              if n else " EXIF/IPTC/XMP fields are internally consistent."),
            "details": [{"label": "Problems", "value": str(n)}], "notes": [], "reliability": _reliability(fr, "mexa"), "image": None,
        })
    for c in cards:                 # module notes are written with percentages; the screen shows them without
        c["summary"], c["notes"] = (c["summary"] if c["status"] == "OFFLINE" else plain(c["summary"])), plain_list(c["notes"])
    return cards


# the cards that look for a problem; JPEG history and image origin describe the file and do not count
PROBLEM_CARDS = ("editloc", "ela", "ccmad", "castle", "mexa")


def problem_answers(cards):
    return {c["key"]: c["metric"] for c in cards if c["key"] in PROBLEM_CARDS and c["status"] != "OFFLINE"}


def build_metadata_table(mexa):
    if not mexa:
        return []
    rows = [("Device", " ".join(x for x in (mexa.get("device_make"), mexa.get("device_model")) if x)),
            ("Software", mexa.get("software")), ("Editing software", mexa.get("editing_software")),
            ("Captured", mexa.get("capture_time")), ("Modified", mexa.get("modify_time")),
            ("Timezone offset", mexa.get("timezone_offset")),
            ("EXIF GPS", ", ".join(f"{v:.6f}" for v in mexa["gps_coords"]) if mexa.get("gps_coords") else None),
            ("XMP GPS", ", ".join(f"{v:.6f}" for v in mexa["xmp_gps"]) if mexa.get("xmp_gps") else None),
            ("GPS altitude", f"{mexa['gps_altitude']:.0f} m" if mexa.get("gps_altitude") is not None else None),
            ("IPTC location", ", ".join(x for x in (mexa.get("iptc_city"), mexa.get("iptc_province"), mexa.get("iptc_country")) if x)),
            ("Embedded thumbnail", "present" if mexa.get("thumbnail_present") else "absent")]
    return [{"label": k, "value": str(to_jsonable(v))} for k, v in rows if v not in (None, "", [])]


# ---------------------------------------------------------------- full run
def _outlined_preview(image_bgr, fr):
    lv = (fr or {}).get("localisation_verdict")
    if not lv or lv["integrity_score"] < 0.5 or not lv["regions"]:
        return None
    return _b64_jpeg(_draw_boxes(image_bgr, lv["regions"]), max_side=1280)


def _fuse(outputs, locatability, area):
    """Fusion, then the search-area restriction. Returns (GeolocationResult, number of candidates dropped
    for lying outside the area)."""
    geo = run_fusion(outputs, locatability_score=locatability)
    if not area:
        return geo, 0
    kept = [c for c in geo.ranked_candidates if in_area(c.coords[0], c.coords[1], area)]
    dropped = len(geo.ranked_candidates) - len(kept)
    for i, c in enumerate(kept, 1):
        c.rank = i
    geo.ranked_candidates = kept
    return geo, dropped


# 417 test photos: "city sure" is right within 25 km for 32 of 38 with this rule, 33 of 39 without it; it stops a common
# surname on a shop sign from naming one village when another place of that name scores the same
RIVAL_KM, RIVAL_SHARE = 25, 0.8


def _rival_far_away(c, ranked):
    """Another place more than RIVAL_KM away scores nearly as well (two places with the same name, usually)."""
    return any(o is not c and o.composite_score >= RIVAL_SHARE * c.composite_score
               and haversine_km(*o.coords, *c.coords) > RIVAL_KM for o in ranked)


def _package(geo):
    out = [{
        "rank": c.rank, "lat": float(c.coords[0]), "lon": float(c.coords[1]),
        "radius_km": float(c.estimated_radius_km), "radius_text": km(c.estimated_radius_km),
        "score": float(c.composite_score), "city_sure": city_sure(c.composite_score, c.evidence_chain),
        "exact_sure": exact_sure(c.evidence_chain),
        "province": c.admin_levels.get("province"), "admin_levels": c.admin_levels,
        "evidence": plain_list(c.evidence_chain), "evidence_raw": list(c.evidence_chain),
        "contributions": [{"pipeline": k, "value": yes(v > 0)} for k, v in c.pipeline_contributions.items()],
    } for c in geo.ranked_candidates]
    for d, c in zip(out, geo.ranked_candidates):
        if d["exact_sure"] == NO and _rival_far_away(c, geo.ranked_candidates):
            d["city_sure"] = NO
    return out


def ocr_gate_mask(forensics, hw):
    """Region whose text is kept out of the main location answer: the edits EDIT-LOC localised. The ELA mask alone no
    longer hides text. On everyday edits (tools/eval_tamper_realistic.py, 30 photos x pasted patch / erased object /
    unedited) ELA's mask lay on the edit 0% of the time while flagging 10% of unedited photos, and on the user's
    Bhayani Heights photo it covered the genuine red sign (the watermark, the real edit, was unmarked); EDIT-LOC boxed
    100% of erased objects with 3.3% false alarms. The ungated answer is still shown beside it, as before."""
    if not forensics:
        return None
    lv = forensics["forensic_report"].get("localisation_verdict") or {}
    if not lv.get("edit_found") or not lv.get("regions"):
        return None
    m = np.zeros(hw, dtype=np.uint8)
    for x0, y0, x1, y1 in lv["regions"]:
        m[int(y0):int(y1), int(x0):int(x1)] = 1
    return m


def run_case(image_path, settings, progress=lambda **kw: None, area=None):
    """progress(stage=, label=, fraction=, state=) is called as each stage starts/ends.
    area: optional {"province", "city", "radius_km"} to narrow the search (pakgeo.common.regions)."""
    t_start = time.time()
    case_id = "PKG-" + _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    paths = data_paths(settings)
    os.environ["PAKGEO_DATA_DIR"] = settings["data_dir"]      # POI table + province polygons live there
    os.environ["PAKGEO_AI_VISION"] = "1" if settings.get("ai_vision") else "0"
    os.environ["PAKGEO_AI_VISION_BACKEND"] = settings.get("ai_vision_backend") or "ollama"
    if settings.get("ai_vision") and os.environ["PAKGEO_AI_VISION_BACKEND"] == "ollama":
        from pakgeo.pipeline3 import ai_vision
        ai_vision.ensure_ollama()
    if settings.get("anthropic_api_key"):
        os.environ["ANTHROPIC_API_KEY"] = settings["anthropic_api_key"]
    area = normalize_area(area)
    stage_state = {}

    def tick(stage, state, inner=0.0):
        stage_state[stage] = state
        w = next(w for k, _, w in STAGES if k == stage)
        progress(stage=stage, state=state, fraction=min(1.0, _START[stage] + w * (1.0 if state != "running" else inner)),
                 label=next(lbl for k, lbl, _ in STAGES if k == stage))

    # --- forensics (run_forensics reports "Running ELA" ... "Fusing results")
    current = {"stage": None}

    def fprog(text, frac):
        name = text.replace("Running ", "").lower()
        stage = name if name in MODULE_LABELS else ("gapx3" if text.startswith("Fusing") else None)
        if stage and stage != current["stage"]:
            if current["stage"]:
                tick(current["stage"], "done")
            current["stage"] = stage
            tick(stage, "running")

    forensics, image_bgr, handoff = None, None, None
    try:
        forensics = backend.run_forensics(image_path, progress=fprog)
        tick("gapx3", "done")
        for m, st in forensics["module_status"].items():
            if not st["ok"]:
                stage_state[m] = "failed"
                progress(stage=m, state="failed", fraction=_START[m], label=next(l for k, l, _ in STAGES if k == m))
        image_bgr, handoff = forensics["bundle"].bgr, forensics["handoff"]
    except backend.BackendUnavailable as exc:
        for k in ("ela", "mexa", "prnu", "ccmad", "castle", "editloc", "gapx3"):
            tick(k, "failed")
        forensics_error = exc.reason
    else:
        forensics_error = None
    if image_bgr is None:
        image_bgr = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)

    # --- geolocation pipelines
    outputs, locatability, pipe_notes = [], 1.0, {}

    def run_pipe(stage, name, fn):
        tick(stage, "running")
        try:
            out = fn()
        except backend.BackendUnavailable as exc:
            out = PipelineOutput.unavailable(name, exc.reason)
        except Exception as exc:                       # a crashing pipeline must not take the case down
            out = PipelineOutput.unavailable(name, f"{type(exc).__name__}: {exc}")
            traceback.print_exc()
        tick(stage, "done" if out.ran else "failed")
        notes = plain(out.notes) if out.notes else None
        pipe_notes[name] = {"ran": out.ran, "notes": notes, "candidates": len(out.candidates)}
        return out

    md_report = handoff["metadata_report"] if handoff else None
    outputs.append(run_pipe("p1", "metadata", lambda: backend.run_pipeline1(md_report) if md_report
                            else PipelineOutput.unavailable("metadata", "no metadata report")))

    ocr_ungated, ocr_excluded = None, 0

    def p2():
        nonlocal ocr_ungated, ocr_excluded
        gated, ocr_ungated, ocr_excluded = backend.run_pipeline2_dual(
            image_bgr, ocr_gate_mask(forensics, image_bgr.shape[:2]),
            online_lookup=bool(settings.get("online_intel")), area=area)
        return gated

    outputs.append(run_pipe("p2", "ocr", p2))

    def p3():
        nonlocal locatability
        style_dir = paths["regional_style"] if os.path.isdir(paths["regional_style"]) else None
        out, locatability = backend.run_pipeline3(image_bgr, paths["index"], paths["meta"],
                                                  regional_style_model_dir=style_dir, area=area)
        return out

    outputs.append(run_pipe("p3", "visual", p3))

    tick("fusion", "running")
    geo, dropped = _fuse(outputs, locatability, area)
    # blue circle: the same fusion with OCR not gated by the edited areas (a real sign can be flagged by mistake)
    geo_no_ela, same_as_ela = geo, True
    if ocr_ungated is not None and ocr_excluded:
        geo_no_ela, _ = _fuse([o if o.pipeline != "ocr" else ocr_ungated for o in outputs], locatability, area)
        same_as_ela = False
    tick("fusion", "done")

    # --- package
    fr = forensics["forensic_report"] if forensics else None
    cards = build_forensic_cards(forensics) if forensics else []
    candidates = _package(geo)
    candidates_no_ela = candidates if same_as_ela else _package(geo_no_ela)

    answers = problem_answers(cards)
    if answers.get("ccmad") == YES:             # a generated scene has no real place to be sure of
        for c in candidates + candidates_no_ela:
            c["city_sure"] = c["exact_sure"] = NO
    problems = [k for k, a in answers.items() if a == YES]
    flags = (fr or {}).get("analyst_priority_flags", [])
    summary = forensics["image_summary"] if forensics else {"filename": os.path.basename(image_path)}
    return {
        "case_id": case_id,
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "duration_s": round(time.time() - t_start, 1),
        "image": {**to_jsonable(summary), "preview": _b64_jpeg(image_bgr, max_side=1280),
                  "outlined": _outlined_preview(image_bgr, fr)},
        "forensics": {
            "available": fr is not None, "error": forensics_error,
            "score": None if fr is None else fr["overall_manipulation_score"],
            "answer": "—" if fr is None else overall(answers.values()),
            "reasons": [c["title"] for c in cards if answers.get(c["key"]) in (YES, UNSURE)],
            "headline": None if fr is None else fr.get("headline_verdict"),
            "score_notes": [] if fr is None else plain_list(n for n in fr["score_notes"]
                                                                  if not n.startswith(("overall_", "ELA evidence term"))),
            "raw": None if fr is None else to_jsonable({"evidence": fr.get("raw_evidence_terms"), "notes": fr["score_notes"]}),
            "cards": cards, "anomaly_count": len(problems),
            "flags": [{**f, "message": plain(f["message"])} for f in to_jsonable(flags)],
            "modules": {k: {"label": MODULE_LABELS[k], "ok": v["ok"], "seconds": v["seconds"], "error": v["error"],
                            "traceback": v.get("traceback")}
                        for k, v in (forensics or {}).get("module_status", {}).items()},
            "metadata": build_metadata_table((forensics or {}).get("module_outputs", {}).get("mexa")),
        },
        "geolocation": {
            "candidates": candidates,
            "candidates_no_ela": candidates_no_ela,
            "no_ela_same": same_as_ela,
            "ocr_text_regions_excluded": ocr_excluded,
            "area": area, "area_text": describe_area(area), "dropped_outside_area": dropped,
            "locatability": locatability, "easy_text": yes(locatability >= EASY_MIN),
            "ocr_regions_excluded": geo.tampered_region_ocr_exclusion,
            "pipelines": pipe_notes,
        },
        "threat_count": len(problems),
    }
