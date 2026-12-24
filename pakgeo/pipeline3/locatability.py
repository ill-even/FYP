"""Locatability estimator (Section 6.4 design note): "a lightweight classifier
that assesses whether an image contains discriminating visual geography at
all... prevents the system from producing false high-confidence results on,
e.g., indoor forensic images."

No trained locatability model or dataset is named anywhere in the spec, so
this is built as a real, self-contained classical-vision heuristic -- no
external model download needed, works today, fully testable. It is
deliberately simple and explainable rather than a black box: an analyst
reading the forensic report should be able to see WHY an image was judged
low-locatability (e.g. "mostly uniform, indoor-lit, no sky/horizon").

Signals used (all classical CV, no learned weights):
  - sky_fraction:       near-uniform bright region in the image's top third
                        (a rough stand-in for "has a visible sky/horizon")
  - edge_density:       Canny edge density in the lower two-thirds (outdoor
                        scenes with buildings/streets are texture-rich;
                        blank indoor walls are not)
  - color_variance:     overall color diversity (a plain indoor wall or a
                        close-up object shot has very low variance)

This is a heuristic, not a trained classifier -- it will make mistakes (e.g.
an overcast outdoor photo with no visible sky will score low). A CLIP/SigLIP
zero-shot version (comparing the image against prompts like "a photo taken
indoors" vs. "an outdoor street scene") would likely do better, and the hook
for that is `set_vlm_scorer()` below -- but it needs a vision-language model
this sandbox cannot download, so the classical heuristic is the one actually
running and tested today.
"""
from __future__ import annotations

import cv2
import numpy as np

_VLM_SCORER = None   # optional: a callable(image_bgr) -> float in [0,1], injected later


def set_vlm_scorer(fn):
    """Swap in a model-based scorer (e.g. CLIP/SigLIP zero-shot) once one is
    available. Falls back to the classical heuristic if never called."""
    global _VLM_SCORER
    _VLM_SCORER = fn


def _sky_fraction(image_bgr):
    """Real sky is either blue-hued (clear sky) or bright-and-desaturated
    (overcast/white sky) -- checking for blue hue specifically (not just any
    bright, low-saturation pixel) avoids confusing this with a plain bright
    indoor wall or ceiling, which also satisfies "bright and desaturated" but
    is not sky. This is a partial fix, not a full one: a bright, evenly-lit
    white wall can still be misread as an overcast sky -- documented as a
    known limitation, which is why this term is only one of three votes."""
    top_third = image_bgr[: image_bgr.shape[0] // 3]
    hsv = cv2.cvtColor(top_third, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    blue_sky = (hue > 90) & (hue < 135) & (sat > 40) & (val > 100)
    overcast_sky = (sat < 30) & (val > 150)
    return float((blue_sky | overcast_sky).mean())


def _edge_density(image_bgr):
    lower = image_bgr[image_bgr.shape[0] // 3:]
    gray = cv2.cvtColor(lower, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    return float((edges > 0).mean())


def _color_variance(image_bgr):
    return float(image_bgr.reshape(-1, 3).astype(np.float32).std())


def classical_locatability_score(image_bgr):
    """Returns (score in [0,1], breakdown dict) -- higher means more likely to
    contain useful outdoor geographic evidence."""
    sky = _sky_fraction(image_bgr)
    edges = _edge_density(image_bgr)
    color_var = _color_variance(image_bgr)

    # Weights are illustrative, not fit to data (no labeled locatability
    # dataset exists) -- documented as a heuristic, not tuned coefficients.
    sky_term = min(1.0, sky / 0.15)             # any real sky fraction quickly saturates this term
    edge_term = min(1.0, edges / 0.08)          # outdoor scenes are usually well above this
    variance_term = min(1.0, color_var / 40.0)  # a flat indoor wall/object shot is well below this

    score = 0.4 * sky_term + 0.4 * edge_term + 0.2 * variance_term
    return float(min(1.0, score)), {"sky_fraction": sky, "edge_density": edges, "color_variance": color_var}


def estimate_locatability(image_bgr):
    """Returns (score, method, breakdown)."""
    if _VLM_SCORER is not None:
        try:
            return float(_VLM_SCORER(image_bgr)), "vlm_zero_shot", {}
        except Exception:
            pass   # fall through to the classical heuristic on any failure
    score, breakdown = classical_locatability_score(image_bgr)
    return score, "classical_heuristic", breakdown
