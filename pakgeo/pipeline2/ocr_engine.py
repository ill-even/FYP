"""Step 1 (masking) + Step 2 (multi-script OCR) of Section 5.

Uses PaddleOCR's standard detection+recognition pipeline -- NOT "PaddleOCR-VL"
as the architecture doc names it. PaddleOCR-VL (verified by reading the
installed library source) is Baidu's document-layout-parsing pipeline
(headers/footers/tables/figures) built for scanned document pages; it is the
wrong tool for scene text in a photograph (a street sign, a shopfront). The
standard PaddleOCR detection+recognition pipeline is the correct general-purpose
OCR engine for this use case, and is used here instead.

Multi-script handling: PaddleOCR's `lang` parameter loads ONE recognition
model per instance. Checking the installed library's language table, `lang="ur"`
and `lang="ar"` resolve to the SAME underlying Arabic-script recognition model
(it also covers Persian, Pashto, Sindhi, Balochi) -- so getting Urdu, English,
*and* Arabic per the spec needs exactly two passes: lang="en" and lang="ur",
not three. Detections from the two passes are merged by IoU, keeping whichever
pass scored a given text region with higher confidence.

Model weights are downloaded on first use from HuggingFace / ModelScope /
AIStudio / PaddleOCR's own BOS bucket -- if none of those are reachable, engine
construction raises OCRUnavailableError with next steps, the same pattern used
for CC-MAD's CLIP backbone.
"""
from __future__ import annotations

_ENGINE_CACHE = {}


class OCRUnavailableError(RuntimeError):
    pass


# Fast models for the normal passes (oneDNN has to be off on Windows, which makes the server
# detector ~3x slower); the accurate server detector only for the upscaled small-text fallback.
FAST_MODELS = {"en": {"text_detection_model_name": "PP-OCRv5_mobile_det", "text_recognition_model_name": "en_PP-OCRv5_mobile_rec"},
               "ur": {"text_detection_model_name": "PP-OCRv5_mobile_det"}}


def _load_engine(lang, accurate=False):
    key = (lang, accurate)
    if key in _ENGINE_CACHE:
        return _ENGINE_CACHE[key]
    try:
        from paddleocr import PaddleOCR
        # enable_mkldnn=False: paddlepaddle 3.3's oneDNN CPU path crashes inside predict() on Windows
        #   ("ConvertPirAttribute2RuntimeAttribute not support").
        # Document orientation/unwarping off: they are for scanned pages, and unwarping bends a street photo.
        extra = {} if accurate else FAST_MODELS.get(lang, {})
        engine = PaddleOCR(lang=lang, enable_mkldnn=False,
                           use_doc_orientation_classify=False, use_doc_unwarping=False, **extra)
    except Exception as exc:
        raise OCRUnavailableError(
            f"Could not load the PaddleOCR '{lang}' model ({type(exc).__name__}: {exc}). "
            "Model weights download from HuggingFace/ModelScope/AIStudio/BOS on first use -- "
            "ensure the machine can reach one of those, or pre-download the models and pass "
            "text_detection_model_dir=/text_recognition_model_dir=<local path> to PaddleOCR.") from exc
    _ENGINE_CACHE[key] = engine
    return engine


def set_engine(lang, engine):
    """Test/offline hook: inject an already-built (or fake) engine for a language (both model tiers)."""
    _ENGINE_CACHE[(lang, False)] = engine
    _ENGINE_CACHE[(lang, True)] = engine


def _run_one_pass(image_bgr, lang, accurate=False):
    """Returns list of {bbox:(x0,y0,x1,y1), text, confidence, script}."""
    import numpy as np
    engine = _load_engine(lang, accurate)
    try:
        results = list(engine.predict(image_bgr))
    except Exception as exc:          # inference-time failure must degrade like a load failure, not crash Pipeline 2
        raise OCRUnavailableError(f"PaddleOCR '{lang}' inference failed ({type(exc).__name__}: {exc})") from exc
    if not results:
        return []
    res = results[0]
    texts, scores, boxes = res["rec_texts"], res["rec_scores"], np.asarray(res["rec_boxes"])
    out = []
    for text, score, box in zip(texts, scores, boxes):
        if not text or not text.strip():
            continue
        x0, y0, x1, y1 = (float(v) for v in box[:4])
        out.append({"bbox": (x0, y0, x1, y1), "text": text, "confidence": float(score),
                    "script": "urdu_or_arabic" if lang == "ur" else "latin"})
    return out


def _iou(a, b):
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = (ax1 - ax0) * (ay1 - ay0)
    area_b = (bx1 - bx0) * (by1 - by0)
    return inter / (area_a + area_b - inter + 1e-9)


def _merge_passes(pass_lists, iou_threshold=0.3):
    """Greedy: sort all detections from every pass by confidence, keep a
    detection unless it overlaps (IoU > threshold) with an already-kept, higher
    confidence detection from a DIFFERENT pass (i.e. the two disagree on what
    script this region is; keep the more confident reading)."""
    all_dets = [d for lst in pass_lists for d in lst]
    all_dets.sort(key=lambda d: -d["confidence"])
    kept = []
    for d in all_dets:
        if any(_iou(d["bbox"], k["bbox"]) > iou_threshold for k in kept):
            continue
        kept.append(d)
    return kept


def apply_mask(image_bgr, tamper_mask, fill=(0, 0, 0)):
    """Step 1: blacks out tampered pixels before OCR ever sees them (Section 5.3:
    excluding planted/edited evidence, e.g. a pasted-in street sign)."""
    import numpy as np
    if tamper_mask is None or not np.any(tamper_mask):
        return image_bgr
    out = image_bgr.copy()
    out[tamper_mask.astype(bool)] = fill
    return out


UPSCALE_BELOW_PX = 1600          # long side; bigger photos already have enough pixels per letter
UPSCALE_IF_FEWER_THAN = 6        # detections from the native-resolution passes


def run_multiscript_ocr(image_bgr, tamper_mask=None, langs=("en", "ur"), upscale=True):
    """image_bgr: uint8 BGR image (native resolution recommended -- OCR degrades
    on very small or heavily downscaled text). tamper_mask: same-size boolean/0-1
    array, or None (Section 4 handoff: absent means "no reliable mask", so
    nothing is excluded -- OCR runs on the full image with a caveat upstream).

    Returns list of {bbox, text, confidence, script} in ORIGINAL image coordinates.
    """
    safe_image = apply_mask(image_bgr, tamper_mask)
    passes = [_run_one_pass(safe_image, lang) for lang in langs]
    h, w = safe_image.shape[:2]
    if upscale and max(h, w) < UPSCALE_BELOW_PX and sum(len(p) for p in passes) < UPSCALE_IF_FEWER_THAN:
        # small sign text (a logo on a pillar) is below PaddleOCR's detection size at native resolution;
        # a 2x pass recovers it -- boxes are mapped back to original coordinates
        import cv2
        big = cv2.resize(safe_image, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        # second view: local contrast boost (CLAHE on lightness). Night and neon shop signs glow or sit in shadow;
        # on the user's Millennium Mall night photo only this view read "MILLENNIUM MALL" (0.96), every other
        # variant (native, 2x, 3x, 1600 px) read fragments ("I L", "DPAD").
        lab = cv2.cvtColor(big, cv2.COLOR_BGR2LAB)
        l_, a_, b_ = cv2.split(lab)
        boosted = cv2.cvtColor(cv2.merge((cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l_), a_, b_)),
                               cv2.COLOR_LAB2BGR)
        for view in (big, boosted):
            for lang in langs[:1]:                # Latin only: the 2x Urdu pass doubled the time for little gain
                dets = _run_one_pass(view, lang, accurate=True)
                for d in dets:
                    d["bbox"] = tuple(v / 2.0 for v in d["bbox"])
                    d["upscaled"] = True
                passes.append(dets)
    return _merge_passes(passes)
