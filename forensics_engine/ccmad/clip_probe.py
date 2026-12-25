"""CC-MAD's CLIP-probe extension (trained by tools/train_aigen_probe.py).

CC-MAD itself was trained on the GenImage generators. This branch is a logistic regression on the CLIP ViT-L/14 image
feature (the same CLIP model CC-MAD's branch C already loads) trained on DALL-E 3, Flux, Midjourney, Stable Diffusion
and Gemini images and on real photos; its combiner also takes CC-MAD's own probability, so the original model stays part
of every verdict. Left-one-generator-out, the combination reached an AUC of 0.99-1.00 against CC-MAD's 0.88-0.94.
"""
from __future__ import annotations

import os
import pickle

import numpy as np

_DIR = os.path.dirname(os.path.abspath(__file__))
# v2 (tools/train_aigen_probe_v2.py) adds 2024-25 generators, AI edits of real photos and high-quality real photos;
# on generators it never saw (2025-26) it caught more (Nano Banana Pro 74 -> 93%, text edits 37 -> 63%) with fewer false
# alarms on genuine photos (data/eval/aigen_probe_v2_results.json). v1 stays as the fallback.
# v3 (tools/train_aigen_probe_v3.py) adds 300 Stable Diffusion redraws of Pakistani scenes: v2 had seen real Pakistani
# photos but no AI ones and let AI Pakistani street scenes through (held-out AI Pakistani scenes caught 0.3% -> 33%); same
# false-alarm rate on the team's test photos (3.9%), Mapillary 0 -> 1.7%, Commons 6.7 -> 10%
# (data/eval/aigen_probe_v3_results.json). v2 and v1 stay as fallbacks.
_PATH = next((p for p in (os.path.join(_DIR, n) for n in ("aigen_probe_v3.pkl", "aigen_probe_v2.pkl", "aigen_probe.pkl"))
              if os.path.isfile(p)), os.path.join(_DIR, "aigen_probe.pkl"))
_STATE = {}


def available() -> bool:
    return os.path.isfile(_PATH)


def _model():
    if "clf" not in _STATE:
        with open(_PATH, "rb") as f:
            _STATE.update(pickle.load(f))
    return _STATE["clf"]


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return float(np.log(p / (1 - p)))


def clip_tokens(image_bgr: np.ndarray):
    """(pooled feature [1024], patch features [n, 1024]) of CLIP ViT-L/14 after its final layer norm."""
    import cv2
    import torch

    from .ccmad_module import get_branch_c_backbone
    processor, model, _, device = get_branch_c_backbone()
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    with torch.no_grad():
        out = model(pixel_values=processor(images=[rgb], return_tensors="pt")["pixel_values"].to(device))
        pooled = torch.nn.functional.normalize(out.pooler_output, dim=-1)[0]
        norm = model.post_layernorm if hasattr(model, "post_layernorm") else model.vision_model.post_layernorm
        patches = norm(out.last_hidden_state[0, 1:, :])
        patches = torch.nn.functional.normalize(patches, dim=-1)
    return pooled.cpu().numpy(), patches.cpu().numpy()


def score(image_bgr: np.ndarray, ccmad_probability: float) -> dict:
    """Combined probability of CC-MAD + CLIP probe (CC-MAD's own probability is one of the combiner's inputs)."""
    clf = _model()
    pooled, _ = clip_tokens(image_bgr)
    return {"combined_probability": float(clf.predict_proba(np.r_[pooled, _logit(ccmad_probability)][None])[0, 1])}
