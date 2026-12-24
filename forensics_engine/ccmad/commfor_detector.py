"""Community Forensics detector: an extra AI-generated image detector next to CC-MAD (extension, CC-MAD unchanged).

Source: J. Park and A. Owens, "Community Forensics: Using Thousands of Generators to Train Fake Image Detectors",
CVPR 2025. Weights: huggingface.co/OwensLab/commfor-model-384 (MIT licence), code: github.com/JeongsooP/Community-Forensics.
A ViT-Small/16 at 384 px trained on images from 4,803 generators, so it looks at generator traces rather than at what
the picture shows. The architecture and test-time preprocessing below follow the authors' models.py and dataloader.py
(resize the short side to 440, centre crop 384, ImageNet normalisation, one logit, sigmoid = P[AI]).

Weights: forensics_engine/ccmad/commfor/model.safetensors (87 MB).
"""
from __future__ import annotations

import os
import threading

import numpy as np

_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "commfor")
WEIGHTS = os.path.join(_DIR, "model.safetensors")
INPUT, RESIZE = 384, 440
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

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
            from safetensors.torch import load_file
            vit = timm.create_model("vit_small_patch16_384", pretrained=False, num_classes=1)
            sd = {k[4:]: v for k, v in load_file(WEIGHTS).items() if k.startswith("vit.")}
            vit.load_state_dict(sd, strict=True)
            vit.eval()
            torch.set_grad_enabled(False)
            _model = vit
    return _model


def _preprocess(rgb):
    """rgb uint8 HxWx3 -> 1x3x384x384 float tensor, as torchvision Resize(440) + CenterCrop(384) in the original."""
    import torch
    from PIL import Image
    im = Image.fromarray(rgb)
    w, h = im.size
    s = RESIZE / min(w, h)
    im = im.resize((max(RESIZE, round(w * s)), max(RESIZE, round(h * s))), Image.BILINEAR)
    w, h = im.size
    l, t = int(round((w - INPUT) / 2.0)), int(round((h - INPUT) / 2.0))
    im = im.crop((l, t, l + INPUT, t + INPUT))
    x = (np.asarray(im, dtype=np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy()).unsqueeze(0)


def probability(image_bgr):
    """P[AI-generated] for a BGR uint8 image."""
    import torch
    model = _load()
    rgb = np.ascontiguousarray(image_bgr[..., ::-1])
    with torch.no_grad():
        logit = model(_preprocess(rgb)).flatten()[0].item()
    return float(1.0 / (1.0 + np.exp(-logit)))
