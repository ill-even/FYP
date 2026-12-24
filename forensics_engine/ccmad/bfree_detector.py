"""B-Free detector: an extra AI-generated image detector next to CC-MAD (extension, CC-MAD unchanged).

Source: F. Guillaro, G. Zingarini, B. Cozzolino, L. Verdoliva (GRIP-UNINA) and Google DeepMind, "A Bias-Free Training
Paradigm for More General AI-generated Image Detection", CVPR 2025. Code and weights: github.com/grip-unina/B-Free,
licence in bfree/LICENSE.txt (non-profit use, authors credited). The 5-crop wrapper in bfree/wrapper5crops.py is the
authors' file, unchanged.

A DINOv2 ViT-B/14 with registers, trained on fake images regenerated FROM real photos, so real and fake share the same
content and the detector has to learn the generation traces rather than the subject. The image is not resized (resizing
would remove the traces): the network looks at five 504 x 504 crops (centre and corners) and averages them, exactly as in
the authors' main_bfree_single.py. Output: one logit, P[AI] = sigmoid(logit).

Weights: forensics_engine/ccmad/bfree/model_epoch_best.pth (346 MB, MD5 of the authors' zip checked on download).
"""
from __future__ import annotations

import os
import threading

import numpy as np

_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bfree")
WEIGHTS = os.path.join(_DIR, "model_epoch_best.pth")
ARCH = "vit_base_patch14_reg4_dinov2.lvd142m"
PATCH = 504
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
MAX_SIDE = 3000        # only the five 504 px crops are used; larger images are centre-cropped to keep memory bounded

_model = None
_lock = threading.Lock()


def available():
    return os.path.isfile(WEIGHTS)


def _load():
    global _model
    with _lock:
        if _model is None:
            import timm
            import torch
            from .bfree.wrapper5crops import Wrapper5crops
            model = Wrapper5crops(timm.create_model(ARCH, num_classes=1, pretrained=False), PATCH)
            dat = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
            model.load_state_dict(dat["model"])
            model.eval()
            _model = model
    return _model


def probability(image_bgr):
    """P[AI-generated] for a BGR uint8 image."""
    import torch
    model = _load()
    h, w = image_bgr.shape[:2]
    if max(h, w) > MAX_SIDE:
        y0, x0 = max(0, (h - MAX_SIDE) // 2), max(0, (w - MAX_SIDE) // 2)
        image_bgr = image_bgr[y0:y0 + MAX_SIDE, x0:x0 + MAX_SIDE]
    rgb = image_bgr[..., ::-1].astype(np.float32) / 255.0
    x = torch.from_numpy(((rgb - MEAN) / STD).transpose(2, 0, 1).copy()).unsqueeze(0)
    with torch.no_grad():
        logit = model(x).flatten()[0].item()
    return float(1.0 / (1.0 + np.exp(-logit)))
