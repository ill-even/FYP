"""Landmark recognition: is this a photo of a known place (Faisal Mosque, Empress Market, Clock Tower Faisalabad ...)?
If so, its exact coordinates are known.

Index (tools/build_landmark_index.py -> data/landmark_index/): every Wikidata item in Pakistan with coordinates and
a photo, with its main image and extra Commons views embedded by CLIP ViT-L/14, plus a CLIP text embedding of its
name. The query photo's CLIP embedding (computed once by GeoCLIP, see geoclip_locator.locate) is scored against
every place by name (CLIP zero-shot: "a photo of Faisal Mosque, Pakistan") plus how close its best reference photo
is. A place is recognised only when it is clearly ahead of every other place and lies inside the region GeoCLIP
already suggests, so generic streets do not get pinned to a random landmark.
"""
from __future__ import annotations

import os
import re
import threading

import numpy as np

IMG_WEIGHT = 0.15           # score = CLIP name similarity + IMG_WEIGHT * (best reference photo similarity - IMG_FLOOR);
                            # 0 was best with one photo per place, 0.15 once the index had 3,684 photos (Test Photos: 7
                            # correct pins, 0 wrong, against 6 and 1)
IMG_FLOOR = 0.6
MARGIN_MIN = 0.025          # the best place must be this far ahead of every other place more than DISTINCT_KM away
STRONG_IMG_SIM = 0.85       # a reference photo this similar is accepted even outside GeoCLIP's regions
REGION_KM = 60.0            # ... otherwise the landmark must lie within this distance of a GeoCLIP cluster
AMBIGUOUS_IMG_SIM = 0.80    # look-alike landmarks that tie are offered together when their photos match this well
AMBIGUOUS_TOP = 3           # ... among the top places by score
AMBIGUOUS_CONFIDENCE = 0.35
REGION_FIRST = False        # True = only places inside the regions compete (more pins, but more wrong ones on the Test Photos)
DISTINCT_KM = 2.0
MAX_CANDIDATES = 3

# Only places with a point location can be "recognised". A city, district, river or mountain range has a photo too, but
# its coordinates are the middle of an area and its photo is usually a generic street or landscape, so matching it
# would pin ordinary streets to random towns. Events and languages (Wikidata has them located in Pakistan) are dropped.
AREA_TYPES = re.compile(r"settlement|village|city|town|district|tehsil|union council|province|division|territor|region|"
                        r"river|stream|canal|lake|reservoir|wetland|bay|island|beach|valley|glacier|desert|mountain|summit|"
                        r"pass|hill station|national park|protected area|neighbo|suburb|cantonment|hamlet|border|"
                        r"latitude|language|attack|bombing|earthquake|battle|siege|disaster|accident|organization|"
                        r"publisher|mine|highway", re.I)
POINT_TYPES = re.compile(r"mosque|fort|building|structure|tomb|monument|mausoleum|museum|temple|shrine|church|gurdwara|"
                         r"stupa|palace|hotel|stadium|field|gate|tower|lighthouse|bridge|dam|barrage|station|airport|"
                         r"university|college|school|hospital|library|market|shopping|square|park|garden|zoo|street|"
                         r"road|cathedral|ruins|archaeological|convention|haveli|minar|memorial|parliament|court", re.I)

EVENT_TYPES = re.compile(r"attack|bombing|explosion|skirmish|battle|siege|earthquake|disaster|accident|crash|riot|protest|"
                         r"massacre|election|festival|tournament|conflict|war|operation", re.I)


def is_point_place(types):
    return bool(POINT_TYPES.search(types or "")) and not EVENT_TYPES.search(types or "")

_lock = threading.Lock()
_state = {}


class LandmarkIndexUnavailableError(RuntimeError):
    pass


def index_dir(data_dir=None):
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    for d in filter(None, (data_dir, os.environ.get("PAKGEO_DATA_DIR"), os.path.join(here, "data"))):
        p = os.path.join(d, "landmark_index")
        if os.path.isfile(os.path.join(p, "landmark_photo_embeddings.npy")):
            return p
    return None


def load_index(data_dir=None):
    d = index_dir(data_dir)
    if d is None:
        raise LandmarkIndexUnavailableError("landmark index not installed (data/landmark_index/, built by "
                                            "tools/build_landmark_index.py)")
    with _lock:
        if d not in _state:
            import pandas as pd
            photos = pd.read_parquet(os.path.join(d, "landmark_photos.parquet"))
            items = pd.read_parquet(os.path.join(d, "landmark_items.parquet"))
            items_keep = np.array([is_point_place(t) for t in items["types"]])
            items = items[items_keep].reset_index(drop=True)
            row_of = {q: i for i, q in enumerate(items["qid"])}
            photos = photos[photos["qid"].isin(row_of)]
            keep = photos.index.to_numpy()
            photos = photos.reset_index(drop=True)
            _state[d] = {
                "photo_emb": np.load(os.path.join(d, "landmark_photo_embeddings.npy")).astype(np.float32)[keep],
                "photo_item": np.array([row_of[q] for q in photos["qid"]]),
                "photo_file": photos["file"].tolist(),
                "text_emb": np.load(os.path.join(d, "landmark_text_embeddings.npy")).astype(np.float32)[items_keep],
                "items": items,
                "lat": items["lat"].to_numpy(), "lon": items["lon"].to_numpy(),
            }
        return _state[d]


def _km(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(a))


def recognise(clip_feat, area=None, regions=None, data_dir=None):
    """clip_feat: L2-normalised CLIP ViT-L/14 image embedding (768) of the query photo.
    regions: [(lat, lon, radius_km)] where the rest of the pipeline thinks the photo is (GeoCLIP's clusters); a
    landmark is only accepted inside one of them, unless its reference photo matches very strongly.
    Returns (matches, info): matches = [{qid, label, lat, lon, score, margin, img_sim, text_sim, confidence, file}] that
    pass (best first); info has the best raw match even when nothing passes."""
    idx = load_index(data_dir)
    q = np.asarray(clip_feat, dtype=np.float32).ravel()
    q /= np.linalg.norm(q) + 1e-9
    n_items = len(idx["items"])
    img = np.zeros(n_items, dtype=np.float32)                  # best reference photo per place (0 = no photo)
    best_photo = np.full(n_items, -1, dtype=np.int64)
    if len(idx["photo_item"]):
        sims = idx["photo_emb"] @ q
        order = np.argsort(sims)                               # ascending, so the max ends up stored last
        img[idx["photo_item"][order]] = sims[order]
        best_photo[idx["photo_item"][order]] = order
    text = idx["text_emb"] @ q
    # CLIP knows famous places by name (zero-shot); a matching reference photo adds to that
    score = text + IMG_WEIGHT * np.maximum(0.0, img - IMG_FLOOR)
    if area:
        from ..common.regions import in_area
        keep = np.array([in_area(a, b, area) for a, b in zip(idx["lat"], idx["lon"])])
        score = np.where(keep, score, -1.0)
    if regions and REGION_FIRST:
        # only places inside GeoCLIP's regions compete (plus any whose reference photo matches very strongly)
        near = np.zeros(n_items, dtype=bool)
        for a, b, r in regions:
            near |= _km(a, b, idx["lat"], idx["lon"]) <= max(REGION_KM, r)
        score = np.where(near | (img >= STRONG_IMG_SIM), score, -1.0)
    top = np.argsort(-score)[:20]
    matches = []
    for i in top:
        far = _km(idx["lat"][i], idx["lon"][i], idx["lat"], idx["lon"]) > DISTINCT_KM
        margin = float(score[i] - np.max(np.where(far, score, -1.0)))
        it = idx["items"].iloc[i]
        m = {"qid": it["qid"], "label": it["label"], "lat": float(it["lat"]), "lon": float(it["lon"]),
             "score": float(score[i]), "margin": margin, "img_sim": float(img[i]), "text_sim": float(text[i]),
             "types": it["types"], "file": idx["photo_file"][best_photo[i]] if best_photo[i] >= 0 else None,
             "sitelinks": int(it["sitelinks"])}
        strong_photo = m["img_sim"] >= STRONG_IMG_SIM
        in_region = not regions or any(_km(m["lat"], m["lon"], a, b) <= max(REGION_KM, r) for a, b, r in regions)
        m["in_region"] = in_region
        m["ambiguous"] = False
        m["passed"] = margin >= MARGIN_MIN and (in_region or strong_photo)
        m["confidence"] = float(min(0.95, 0.45 + 10.0 * margin + (0.15 if strong_photo else 0.0))) if m["passed"] else 0.0
        matches.append(m)
    info = {"best": matches[0] if matches else None}
    out = []
    for m in (m for m in matches if m["passed"]):              # one per place
        if all(_km(m["lat"], m["lon"], o["lat"], o["lon"]) > DISTINCT_KM for o in out):
            out.append(m)
    if not out and AMBIGUOUS_IMG_SIM < 1:
        # two look-alike landmarks (Empress Market and Lahore Junction station, both red-brick colonial towers) can
        # tie: if the leading places all have a very similar reference photo and lie in GeoCLIP's regions, offer each
        # of them at low confidence and let the rest of the pipeline (GeoCLIP, street matches, OCR) decide
        lead = [m for m in matches[:AMBIGUOUS_TOP] if m["img_sim"] >= AMBIGUOUS_IMG_SIM and m["in_region"]
                and matches[0]["score"] - m["score"] < MARGIN_MIN]
        for m in lead:
            if all(_km(m["lat"], m["lon"], o["lat"], o["lon"]) > DISTINCT_KM for o in out):
                m["ambiguous"], m["passed"], m["confidence"] = True, True, AMBIGUOUS_CONFIDENCE
                out.append(m)
    return out[:MAX_CANDIDATES], info
