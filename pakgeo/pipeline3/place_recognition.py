"""Exact-spot matching with a visual place recognition model (extension; the GeoCLIP street matching is unchanged).

GeoCLIP's encoder was trained to tell regions apart, so its nearest street photos are often similar-looking streets
elsewhere. MegaLoc (Berton & Masone 2025, MIT) is trained for the opposite question, "is this the same place?", across
viewpoint, time and lighting. Here it compares the photo with geotagged Mapillary street photos of the big cities and
reports a pin only when the match is close enough that, on held-out photos from other drives, such matches were
right within 250 m most of the time. Thresholds and confidences are measured per city by tools/dense_place_index.py
eval N <city> (data/eval/dense_megaloc_results_<city>.json; held-out photos of that city, the query's own drive
hidden, searched against the whole shipped index): the confidence of a pin is the share of held-out matches in the
same band whose best match was right within 250 m. A city gets only the bands that were measured reliable there.

Index (optional; the step is a silent no-op without it), data/place_index/:
    megaloc_emb.npy      float16 [N, 8448], L2-normalised MegaLoc descriptors
    meta.parquet         id, lat, lon, city, province, sequence   (row i <-> descriptor i)
Weights: Hugging Face cache, models--gberton--MegaLoc (copied into the exe by build_exe.ps1).
"""
import os
import threading

import numpy as np

# city of the best match -> [(best similarity >=, support >=, confidence = held-out right within 250 m, radius km)],
# strongest first. A city missing here gets no pin.
TIERS = {
    "Karachi": [(0.353, 0, 0.95, 0.10), (0.277, 0, 0.82, 0.15), (0.217, 1, 0.53, 0.25), (0.19, 0, 0.31, 0.25)],   # 3,000 held-out
    "Lahore": [(0.353, 0, 0.82, 0.10), (0.277, 0, 0.39, 0.25)],   # 2,500 held-out; weaker bands 24% / 9% right: left out
}
SIM_MIN = min(t[0] for ts in TIERS.values() for t in ts)
AGREE_KM = 0.25          # neighbours this close to the best match support it
TOP_K = 5

_lock = threading.Lock()
_state = {}


def index_dir(data_dir=None):
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    for d in filter(None, (data_dir, os.environ.get("PAKGEO_DATA_DIR"), os.path.join(here, "data"))):
        p = os.path.join(d, "place_index")
        if os.path.isfile(os.path.join(p, "megaloc_emb.npy")):
            return p
    return None


def enabled():
    return bool(TIERS) and index_dir() is not None


def _model():
    with _lock:
        if "model" not in _state:
            import torch
            from huggingface_hub import hf_hub_download
            from safetensors.torch import load_file
            from .megaloc.megaloc_model import MegaLoc
            m = MegaLoc()
            m.load_state_dict(load_file(hf_hub_download(repo_id="gberton/MegaLoc", filename="model.safetensors")))
            _state["model"] = m.eval()
            _state["torch"] = torch
        return _state["model"]


def _index():
    with _lock:
        d = index_dir()
        if d not in _state:
            import pandas as pd
            emb = np.load(os.path.join(d, "megaloc_emb.npy"), mmap_mode="r")
            meta = pd.read_parquet(os.path.join(d, "meta.parquet"))
            if len(meta) != emb.shape[0]:
                raise RuntimeError(f"place index is inconsistent: {emb.shape[0]} descriptors, {len(meta)} rows")
            _state[d] = (emb, meta)
        return _state[d]


def describe(image_bgr):
    """MegaLoc descriptor of one BGR image, with the authors' evaluation preprocessing (ImageNet norm, 322x322)."""
    import cv2
    import torch
    model = _model()
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    x = torch.nn.functional.interpolate(((x - mean) / std)[None], size=(322, 322), mode="bilinear",
                                        antialias=True, align_corners=False)
    with torch.inference_mode():
        return model(x)[0].numpy().astype(np.float32)


def match(image_bgr, area=None):
    """[{lat, lon, radius_km, confidence, sim, support, city}] (at most one), plus the best similarity seen."""
    from ..common.geo import haversine_km
    if not enabled():
        return [], None
    emb, meta = _index()
    q = describe(image_bgr)
    sims = np.empty(emb.shape[0], dtype=np.float32)
    for s in range(0, emb.shape[0], 20000):                 # chunks keep memory flat with a float16 memmap
        sims[s:s + 20000] = emb[s:s + 20000].astype(np.float32) @ q
    if area:
        from ..common.regions import in_area
        lat, lon = meta["lat"].to_numpy(), meta["lon"].to_numpy()
        keep = np.array([in_area(a, b, area) for a, b in zip(lat, lon)])
        sims = np.where(keep, sims, -1.0)
    top = np.argsort(-sims)[:TOP_K]
    best = int(top[0])
    best_sim = float(sims[best])
    if best_sim < SIM_MIN:
        return [], best_sim
    b = meta.iloc[best]
    support = sum(1 for i in top[1:] if haversine_km(b["lat"], b["lon"], meta.iloc[int(i)]["lat"],
                                                     meta.iloc[int(i)]["lon"]) <= AGREE_KM)
    tier = next((t for t in TIERS.get(b.get("city"), []) if best_sim >= t[0] and support >= t[1]), None)
    if tier is None:
        return [], best_sim
    return [{"lat": float(b["lat"]), "lon": float(b["lon"]), "radius_km": tier[3], "confidence": tier[2],
             "sim": best_sim, "support": support, "city": b.get("city")}], best_sim
