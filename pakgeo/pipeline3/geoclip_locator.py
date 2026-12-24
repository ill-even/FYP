"""Approach 2: GeoCLIP (Vivanco et al., NeurIPS 2023, MIT licence) -- a CLIP ViT-L/14 image encoder trained
against a GPS location encoder on millions of geotagged photos. Given a photo it scores ANY coordinate,
so instead of GeoCLIP's worldwide 100k-point gallery we score a dense grid of points inside Pakistan
(every ~5 km, plus every gazetteer town): the result is a probability map over Pakistan only.

The same CLIP forward pass also answers two questions zero-shot, for free:
  * ground-level or aerial? -- satellite tile matching only makes sense for aerial/drone photos
  * is there identifiable outdoor scenery at all? -- a real locatability score (replaces the
    sky/edge heuristic, which rated a studio portrait 100%)
The world-gallery probability that falls inside Pakistan is reported too ("is this even Pakistan?").

When data/geoclip_pk_adapter/ is installed (tools/train_geoclip_pk_adapter.py), the Pakistan grid is scored with our
Pakistan adapter: a residual layer on GeoCLIP's image feature trained on 126,695 of our geotagged street photos. On
2,319 street photos from map areas held out of training it cut the median error from 218 km to 20 km and raised the
correct province from 40% to 79%. It is blended half and half with the original GeoCLIP score (ADAPTER_BLEND).
"""
from __future__ import annotations

import math
import os
import threading

GRID_DEG = 0.05                   # ~5.5 km between gallery points
CLUSTER_KM = 30.0                 # neighbouring high-probability points merge into one candidate
TOP_POINTS = 400
MAX_CANDIDATES = 3
CANDIDATE_RADIUS_KM = 25.0        # largest circle: GeoCLIP is a city/region-level estimator, not a street-level one
MIN_RADIUS_KM = 5.0               # gallery spacing is ~5.5 km, so nothing finer is meaningful
ADAPTER_BLEND = 0.0               # off: on the Test Photos the adapter alone (24/51 provinces) and a 50% blend (27/51) both did
                                  # worse than GeoCLIP alone (30/51), although the blend raised the province accuracy on
                                  # held-out web photos from 59% to 78%; set to 0.5 to use it
PRIOR_WEIGHT = 0.5                # population (OSM place density) prior; 0.5 measured best on 33 street photos (median 40 km)

GROUND_PROMPTS = ["a photo taken at street level", "a photo of people outdoors", "a photo of a building from the street",
                  "a landscape photo taken by a person standing on the ground"]
AERIAL_PROMPTS = ["a satellite image", "an aerial photo taken from a drone", "a top-down aerial view of a city"]
LOCATABLE_PROMPTS = ["a street with buildings and shops", "a road with vehicles", "a city skyline", "a village with houses",
                     "a mountain landscape", "a famous landmark or monument", "an outdoor market", "a rural field with trees"]
UNLOCATABLE_PROMPTS = ["an indoor room", "a close-up portrait of a face", "a plain background", "a close-up of an object",
                       "a screenshot or document", "a studio photo"]

_lock = threading.Lock()
_state = {}


class GeoCLIPUnavailableError(RuntimeError):
    pass


def _model():
    with _lock:
        if "model" not in _state:
            try:
                import torch  # noqa: F401
                from geoclip import GeoCLIP
            except ImportError as exc:
                raise GeoCLIPUnavailableError(f"geoclip not installed ({exc})") from exc
            try:
                m = GeoCLIP()          # bundled weights + openai/clip-vit-large-patch14 (shared with CC-MAD)
                m.eval()
            except Exception as exc:
                raise GeoCLIPUnavailableError(f"could not load GeoCLIP ({type(exc).__name__}: {exc})") from exc
            _state["model"] = m
        return _state["model"]


def _adapter():
    """(W, b, scale, prior_weight) of the Pakistan adapter, or None when it is not installed."""
    with _lock:
        if "adapter" not in _state:
            _state["adapter"] = None
            import torch
            here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            for d in filter(None, (os.environ.get("PAKGEO_DATA_DIR"), os.path.join(here, "data"))):
                p = os.path.join(d, "geoclip_pk_adapter", "adapter.pt")
                if os.path.isfile(p):
                    a = torch.load(p, map_location="cpu", weights_only=True)
                    _state["adapter"] = (a["W"].float(), a["b"].float(), float(a["log_scale"].exp()), float(a["prior_weight"]))
                    break
        return _state["adapter"]


def _pakistan_gallery():
    """[(lat, lon)] grid inside the province polygons, plus every gazetteer town; location features are
    computed once and cached for the session."""
    with _lock:
        if "gallery" in _state:
            return _state["gallery"]
    import numpy as np
    import torch
    from ..common.pk_gazetteer_data import get_gazetteer
    from ..common.regions import province_of
    pts = []
    lat = 23.6
    while lat <= 37.1:
        lon = 60.8
        while lon <= 77.8:
            if province_of(lat, lon):
                pts.append((round(lat, 4), round(lon, 4)))
            lon += GRID_DEG
        lat += GRID_DEG
    for e in get_gazetteer().entries:
        if e.entity_type in ("CITY", "LANDMARK") and province_of(e.lat, e.lon):
            pts.append((e.lat, e.lon))
    gps = torch.tensor(pts, dtype=torch.float32)
    m = _model()
    with torch.no_grad():
        feats = torch.cat([m.location_encoder(gps[i:i + 8192]) for i in range(0, len(gps), 8192)])
        feats = torch.nn.functional.normalize(feats, dim=1)
    provinces = [province_of(a, b) for a, b in pts]
    prior = torch.from_numpy(_density_prior(np.asarray(pts))).float()
    with _lock:
        _state["gallery"] = (np.asarray(pts), feats, provinces, prior)
    return _state["gallery"]


def _density_prior(pts):
    """log(1 + named OpenStreetMap places near each gallery point), a population proxy: photos are taken where
    people are, and a uniform grid would give empty desert the same prior as Karachi (GeoCLIP's own gallery
    has this prior built in, because it was sampled from where its training photos were taken)."""
    import numpy as np
    from .. import pipeline2  # noqa: F401  (same data folder lookup as the landmark search)
    from ..pipeline2.landmark_search import _get_index
    idx = _get_index()
    if not idx:
        return np.zeros(len(pts))
    lat = np.array([r["lat"] for r in idx.rows])
    lon = np.array([r["lon"] for r in idx.rows])
    ys, xs = np.floor((lat - 23.0) / GRID_DEG).astype(int), np.floor((lon - 60.0) / GRID_DEG).astype(int)
    h = np.zeros((int(15 / GRID_DEG) + 3, int(19 / GRID_DEG) + 3))
    ok = (ys >= 0) & (ys < h.shape[0]) & (xs >= 0) & (xs < h.shape[1])
    np.add.at(h, (ys[ok], xs[ok]), 1)
    hp = np.pad(h, 1)
    h = sum(hp[1 + dy:1 + dy + h.shape[0], 1 + dx:1 + dx + h.shape[1]] for dy in (-1, 0, 1) for dx in (-1, 0, 1))
    py = np.clip(np.floor((pts[:, 0] - 23.0) / GRID_DEG).astype(int), 0, h.shape[0] - 1)
    px = np.clip(np.floor((pts[:, 1] - 60.0) / GRID_DEG).astype(int), 0, h.shape[1] - 1)
    return np.log1p(h[py, px])


def _text_features(prompts):
    import torch
    m = _model()
    key = ("text",) + tuple(prompts)
    if key not in _state:
        proc = m.image_encoder.image_processor
        tok = proc.tokenizer if hasattr(proc, "tokenizer") else proc
        clip = m.image_encoder.CLIP
        with torch.no_grad():
            t = tok(text=list(prompts), return_tensors="pt", padding=True)
            # pool at the real end-of-text token ourselves: with transformers 5 the CLIP text config's eos id is
            # mis-read, get_text_features() pools the wrong position and every prompt comes out identical
            hidden = clip.text_model(input_ids=t["input_ids"], attention_mask=t["attention_mask"]).last_hidden_state
            eos = t["attention_mask"].sum(dim=1) - 1
            f = clip.text_projection(hidden[torch.arange(hidden.shape[0]), eos])
            _state[key] = torch.nn.functional.normalize(f, dim=-1)
    return _state[key]


def _zero_shot(clip_feat, positives, negatives):
    import torch
    t = torch.cat([_text_features(positives), _text_features(negatives)])
    p = (100.0 * clip_feat @ t.T).softmax(-1)[0]
    return float(p[:len(positives)].sum())


def retrieval_embedding(image_bgr, side=256):
    """GeoCLIP image feature (512-d, L2-normalised) of the photo squashed to side x side -- the same
    preprocessing the street index was built with (its photos are 256x256 squashed thumbnails)."""
    import cv2
    import torch
    from PIL import Image
    m = _model()
    sq = cv2.resize(image_bgr, (side, side), interpolation=cv2.INTER_AREA)
    with torch.no_grad():
        pix = m.image_encoder.preprocess_image(Image.fromarray(cv2.cvtColor(sq, cv2.COLOR_BGR2RGB)))
        f = torch.nn.functional.normalize(m.image_encoder(pix), dim=1)
    return f[0].numpy()


def locate(image_bgr, area=None):
    """Returns {candidates: [{lat, lon, prob, radius_km, province}], province_probs, ground_prob, locatability,
    pakistan_prob, notes}. area: normalised search area -- only gallery points inside it are scored."""
    import cv2
    import numpy as np
    import torch
    from PIL import Image

    from ..common.geo import haversine_km
    m = _model()
    pts, loc_feats, provinces, prior = _pakistan_gallery()
    rgb = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    with torch.no_grad():
        pix = m.image_encoder.preprocess_image(rgb)
        clip_feat = m.image_encoder.CLIP.get_image_features(pixel_values=pix)
        clip_feat = clip_feat if torch.is_tensor(clip_feat) else clip_feat.pooler_output
        clip_feat = torch.nn.functional.normalize(clip_feat, dim=-1)
        img_feat = torch.nn.functional.normalize(m.image_encoder(pix), dim=1)
        scale = m.logit_scale.exp()
        world = (scale * img_feat @ torch.nn.functional.normalize(m.location_encoder(m.gps_gallery), dim=1).T).softmax(-1)[0]
        g = m.gps_gallery.numpy()
        in_pk = (g[:, 0] >= 23.5) & (g[:, 0] <= 37.1) & (g[:, 1] >= 60.5) & (g[:, 1] <= 77.8)
        pakistan_prob = float(world[torch.from_numpy(in_pk)].sum())
        adapter = _adapter()
        if adapter is None or ADAPTER_BLEND <= 0:
            logits = (scale * img_feat @ loc_feats.T)[0] + PRIOR_WEIGHT * prior
        else:
            # the adapter was trained on the feature of the photo squashed to 256 x 256 (as the street index stores it)
            W, b, a_scale, a_prior = adapter
            sq = cv2.resize(image_bgr, (256, 256), interpolation=cv2.INTER_AREA)
            f = torch.nn.functional.normalize(
                m.image_encoder(m.image_encoder.preprocess_image(Image.fromarray(cv2.cvtColor(sq, cv2.COLOR_BGR2RGB)))), dim=1)
            f = torch.nn.functional.normalize(f + f @ W + b, dim=1)
            adapted = (a_scale * f @ loc_feats.T)[0] + a_prior * prior
            original = (scale * img_feat @ loc_feats.T)[0] + PRIOR_WEIGHT * prior
            logits = ADAPTER_BLEND * adapted + (1 - ADAPTER_BLEND) * original

    notes = []
    mask = np.ones(len(pts), dtype=bool)
    if area:
        from ..common.regions import in_area
        mask = np.array([in_area(a, b, area) for a, b in pts])
        if not mask.any():
            mask[:] = True
            notes.append("GeoCLIP: no gallery point inside the search area; scored all of Pakistan.")
    logits = logits.masked_fill(~torch.from_numpy(mask), float("-inf"))
    probs = logits.softmax(-1).numpy()

    prov_probs = {}
    for p, pr in zip(provinces, probs):
        prov_probs[p] = prov_probs.get(p, 0.0) + float(pr)

    order = np.argsort(-probs)[:TOP_POINTS]
    clusters = []
    for i in order:
        lat, lon = pts[i]
        for c in clusters:
            d = haversine_km(lat, lon, c["lat"], c["lon"])
            if d <= CLUSTER_KM:
                c["prob"] += float(probs[i])
                c["_d"].append((float(probs[i]), d))
                break
        else:
            clusters.append({"lat": float(lat), "lon": float(lon), "prob": float(probs[i]), "province": provinces[i],
                             "_d": [(float(probs[i]), 0.0)]})
    clusters.sort(key=lambda c: -c["prob"])
    for c in clusters:
        w, d = np.array(c.pop("_d")).T
        c["spread_km"] = float(np.sqrt(np.sum(w * d ** 2) / np.sum(w)))    # probability-weighted RMS distance from the peak
        # radius = the cluster's own spread: on 33 street photos this halved the median radius (25 -> 12.4 km)
        # while the true location stayed inside as often (45% vs 48%) -- GeoCLIP is either ~10 km right or far off
        c["radius_km"] = float(min(CANDIDATE_RADIUS_KM, max(MIN_RADIUS_KM, c["spread_km"])))

    ground = _zero_shot(clip_feat, GROUND_PROMPTS, AERIAL_PROMPTS)
    locatable = _zero_shot(clip_feat, LOCATABLE_PROMPTS, UNLOCATABLE_PROMPTS)
    return {"candidates": clusters[:MAX_CANDIDATES], "province_probs": prov_probs, "ground_prob": ground,
            "locatability": locatable, "pakistan_prob": pakistan_prob, "notes": notes,
            "clip_feat": clip_feat[0].numpy()}          # reused by landmark_recognition (same CLIP ViT-L/14)
