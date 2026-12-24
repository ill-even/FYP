"""Loads the regional-style model exported by
notebooks/02_regional_style_trainer_v3.ipynb (section B6; see that notebook
for why this replaces the spec's "infrastructure feature matching").

Expected in model_dir (e.g. data/regional_style/):
    regional_style_model.pt      state_dict of RegionalStyleNet (features + 128-d embedding + province head)
    regional_style_config.json   provinces, normalisation, per-province embedding centroids,
                                 centroid softmax temperature, per-province reliability
                                 (validation F1 of the nearest-centroid classifier)

The config is JSON and the weights load with weights_only=True: nothing in
model_dir is executed. The model class comes from the vendored
regional_style_net.py, not from the copy the notebook exports.

get_regional_style_model() raises RegionalStyleUnavailableError with next
steps if the files are missing, the same pattern used throughout this project
for artifacts that have to be produced elsewhere.
"""
from __future__ import annotations

import json
import os

MODEL_FILE = "regional_style_model.pt"
CONFIG_FILE = "regional_style_config.json"
DEFAULT_TEMPERATURE = 0.1

_MODEL_CACHE = {}


class RegionalStyleUnavailableError(RuntimeError):
    pass


def load_regional_style_model(model_dir):
    """Returns (embed_fn, transform, config); embed_fn(batch) -> (N, embed_dim) tensor."""
    if model_dir in _MODEL_CACHE:
        return _MODEL_CACHE[model_dir]

    weights_path = os.path.join(model_dir, MODEL_FILE)
    config_path = os.path.join(model_dir, CONFIG_FILE)
    if not (os.path.isfile(weights_path) and os.path.isfile(config_path)):
        raise RegionalStyleUnavailableError(
            f"{MODEL_FILE} / {CONFIG_FILE} not found in {model_dir}. "
            "Run notebooks/02_regional_style_trainer_v3.ipynb and copy the files from its export/ folder here.")

    try:
        import torch
        from torchvision import transforms

        from .regional_style_net import RegionalStyleNet
    except ImportError as exc:
        raise RegionalStyleUnavailableError(f"torch/torchvision not installed: {exc}") from exc

    with open(config_path, encoding="utf-8") as f:
        config = json.load(f)

    try:
        model = RegionalStyleNet(config["n_classes"], embed_dim=config["embed_dim"], unfreeze_last=0, pretrained=False)
        model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    except Exception as exc:
        raise RegionalStyleUnavailableError(
            f"Could not load {weights_path} into RegionalStyleNet ({type(exc).__name__}: {exc}). "
            "Is pakgeo/pipeline3/regional_style_net.py identical to the notebook's copy?") from exc
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((config["input_size"], config["input_size"])),
        transforms.ToTensor(),
        transforms.Normalize(mean=config["normalize_mean"], std=config["normalize_std"]),
    ])

    _MODEL_CACHE[model_dir] = (model.embedding, transform, config)
    return _MODEL_CACHE[model_dir]


def get_config(model_dir):
    return load_regional_style_model(model_dir)[2]


def set_model(model_dir, backbone, transform, config):
    """Test hook: inject an already-built (or fake) embedder for a given dir key."""
    _MODEL_CACHE[model_dir] = (backbone, transform, config)


def embed_image(image_bgr, model_dir):
    """Returns the float32 regional-style embedding (L2-normalised unless the config says otherwise)."""
    import cv2
    import numpy as np
    import torch
    from PIL import Image

    embed_fn, transform, config = load_regional_style_model(model_dir)
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    tensor = transform(Image.fromarray(rgb)).unsqueeze(0)
    with torch.no_grad():
        embedding = embed_fn(tensor)
    embedding = embedding.squeeze(0).float().numpy().astype(np.float32)
    if config.get("l2_normalize_embedding", True):
        embedding = embedding / (np.linalg.norm(embedding) + 1e-9)
    return embedding


def province_probabilities(embedding, config, centroids=None):
    """P(province | photo): softmax over cosine similarity to each province
    centroid, divided by the temperature fitted on validation data. Returns {}
    when there are no centroids (fine re-ranking then skips the style term)."""
    import numpy as np
    centroids = centroids if centroids is not None else config.get("province_centroids")
    if not centroids:
        return {}
    names = list(centroids)
    sims = np.array([cosine_similarity(embedding, centroids[n]) for n in names])
    z = sims / float(config.get("centroid_temperature", DEFAULT_TEMPERATURE))
    p = np.exp(z - z.max())
    return dict(zip(names, (p / p.sum()).tolist()))


def cosine_similarity(a, b):
    import numpy as np
    a, b = np.asarray(a), np.asarray(b)
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-9
    return float(np.dot(a, b) / denom)
