"""Shared SigLIP image embedder -- used by both the coarse satellite matcher
(query embedding must live in the same space as the index built by
colab_notebooks/01_satellite_index_builder.ipynb) and, optionally, a
VLM-based locatability scorer.

Same lazy-load / injectable pattern as CC-MAD's CLIP backbone: real weights
aren't downloadable in this sandbox (no network path to HuggingFace), so
`set_model()` lets tests (and, in production, a real loaded model) supply one.
"""
from __future__ import annotations

_MODEL_CACHE = {}
DEFAULT_MODEL_NAME = "google/siglip-base-patch16-224"


class SigLIPUnavailableError(RuntimeError):
    pass


def load_siglip(model_name=DEFAULT_MODEL_NAME, device=None):
    if model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]
    try:
        import torch
        from transformers import SiglipImageProcessor, SiglipModel
    except Exception as exc:
        raise SigLIPUnavailableError(f"transformers/torch not available: {exc}") from exc

    try:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device is None else torch.device(device)
        # Image processor only: the full SiglipProcessor also builds the text tokenizer, which needs
        # sentencepiece and is never used here. Image preprocessing is identical to the one the
        # satellite index was built with (01_satellite_index_builder.ipynb calls processor(images=...)).
        processor = SiglipImageProcessor.from_pretrained(model_name)
        model = SiglipModel.from_pretrained(model_name).to(dev).eval()
    except Exception as exc:
        raise SigLIPUnavailableError(
            f"Could not load SigLIP '{model_name}' ({type(exc).__name__}: {exc}). "
            "Weights download from HuggingFace on first use -- ensure network access, "
            "or pre-download and point HF_HOME at a local cache.") from exc

    _MODEL_CACHE[model_name] = (processor, model, dev)
    return _MODEL_CACHE[model_name]


def set_model(model_name, processor, model, device):
    _MODEL_CACHE[model_name] = (processor, model, device)


def embed_image(image_bgr, model_name=DEFAULT_MODEL_NAME):
    import cv2
    import numpy as np
    import torch

    processor, model, device = load_siglip(model_name)
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    inputs = processor(images=[rgb], return_tensors="pt").to(device)
    with torch.no_grad():
        feats = model.get_image_features(**inputs)
        if not torch.is_tensor(feats):        # transformers >= 5 returns a model output, not a tensor
            feats = feats.pooler_output
        feats = torch.nn.functional.normalize(feats, dim=-1)
    return feats.squeeze(0).cpu().numpy().astype(np.float32)
