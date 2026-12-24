"""Approach 1: match the photo against our own geotagged street-level photos (the v3 Mapillary set + v5
Mapillary/Commons top-up, ~170k images), the idea behind GeoSpy's "Superbolt".

Embeddings are GeoCLIP's image encoder (CLIP ViT-L/14 + GeoCLIP's MLP, 512-d), which was trained to put photos
of nearby places close together. The index is built by notebooks/03_street_retrieval_index.ipynb and lives in
data/street_index/:
    street_embeddings.npy   float16 [N, 512], L2-normalised
    street_meta.parquet     id, lat, lon, province, source (row i <-> embedding i)

The query's nearest neighbours are grouped by location; a group becomes a candidate whose confidence grows
with how many of the top-K neighbours agree on that spot and how similar they are.
"""
from __future__ import annotations

import os
import threading

import numpy as np

TOP_K = 50
CLUSTER_KM = 1.5
MIN_SUPPORT = 3              # neighbours that must agree before a spot becomes a candidate
MAX_CANDIDATES = 3
SIM_FLOOR = 0.55             # neighbours below this cosine similarity are ignored
EXCLUDE_NEAR = None          # evaluation only: (lat, lon, km) hides index photos this close to the test photo, so a
                             # test photo cannot be located by finding itself or its own road in the index

_lock = threading.Lock()
_index = {}


class StreetIndexUnavailableError(RuntimeError):
    pass


def index_dir(data_dir=None):
    for d in filter(None, (data_dir, os.environ.get("PAKGEO_DATA_DIR"))):
        p = os.path.join(d, "street_index")
        if os.path.isfile(os.path.join(p, "street_embeddings.npy")):
            return p
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    p = os.path.join(here, "data", "street_index")
    return p if os.path.isfile(os.path.join(p, "street_embeddings.npy")) else None


def load_index(data_dir=None):
    d = index_dir(data_dir)
    if d is None:
        raise StreetIndexUnavailableError("street index not installed (data/street_index/, built by "
                                          "notebooks/03_street_retrieval_index.ipynb)")
    with _lock:
        if d not in _index:
            import pandas as pd
            emb = np.load(os.path.join(d, "street_embeddings.npy"), mmap_mode="r")
            meta = pd.read_parquet(os.path.join(d, "street_meta.parquet"))
            if len(meta) != emb.shape[0]:
                raise StreetIndexUnavailableError(f"street index is inconsistent: {emb.shape[0]} embeddings, {len(meta)} rows")
            _index[d] = (np.asarray(emb, dtype=np.float32), meta)
        return _index[d]


def set_index(key, embeddings, meta):
    """Test hook."""
    _index[key] = (np.asarray(embeddings, dtype=np.float32), meta)
    os.environ["PAKGEO_STREET_INDEX_KEY"] = key


def search(query_embedding, area=None, data_dir=None, exclude_ids=()):
    """query_embedding: 512-d GeoCLIP image feature (any norm). Returns
    [{lat, lon, radius_km, confidence, support, mean_sim, province, sources}] best first, plus the raw neighbours."""
    from ..common.geo import haversine_km
    key = os.environ.get("PAKGEO_STREET_INDEX_KEY")
    emb, meta = _index[key] if key in _index else load_index(data_dir)
    q = np.asarray(query_embedding, dtype=np.float32).ravel()
    q /= np.linalg.norm(q) + 1e-9
    sims = emb @ q
    if area or exclude_ids or EXCLUDE_NEAR:
        keep = np.ones(len(sims), dtype=bool)
        if EXCLUDE_NEAR:
            elat, elon, ekm = EXCLUDE_NEAR
            la, lo = meta["lat"].to_numpy(), meta["lon"].to_numpy()
            d = 12742 * np.arcsin(np.sqrt(np.sin(np.radians(la - elat) / 2) ** 2 + np.cos(np.radians(la))
                                          * np.cos(np.radians(elat)) * np.sin(np.radians(lo - elon) / 2) ** 2))
            keep &= d > ekm
        if exclude_ids:
            keep &= ~meta["id"].astype(str).isin([str(x) for x in exclude_ids]).to_numpy()
        if area:
            from ..common.regions import in_area
            lat, lon = meta["lat"].to_numpy(), meta["lon"].to_numpy()
            if area.get("lat") is not None:
                d = 12742 * np.arcsin(np.sqrt(np.sin(np.radians(lat - area["lat"]) / 2) ** 2 + np.cos(np.radians(lat))
                                              * np.cos(np.radians(area["lat"])) * np.sin(np.radians(lon - area["lon"]) / 2) ** 2))
                keep &= d <= area["radius_km"]
            else:
                keep &= meta["province"].to_numpy() == area["province"]
        sims = np.where(keep, sims, -1.0)
    top = np.argpartition(-sims, min(TOP_K, len(sims) - 1))[:TOP_K]
    top = top[np.argsort(-sims[top])]
    neigh = [{"lat": float(meta.iloc[i]["lat"]), "lon": float(meta.iloc[i]["lon"]), "sim": float(sims[i]),
              "province": meta.iloc[i].get("province"), "source": meta.iloc[i].get("source")}
             for i in top if sims[i] >= SIM_FLOOR]
    groups = []
    for n in neigh:                                   # best-first greedy grouping
        for g in groups:
            if haversine_km(n["lat"], n["lon"], g["lat"], g["lon"]) <= CLUSTER_KM:
                g["members"].append(n)
                break
        else:
            groups.append({"lat": n["lat"], "lon": n["lon"], "members": [n]})
    out = []
    for g in groups:
        m = g["members"]
        if len(m) < MIN_SUPPORT:
            continue
        w = np.array([x["sim"] for x in m])
        lat = float(np.average([x["lat"] for x in m], weights=w))
        lon = float(np.average([x["lon"] for x in m], weights=w))
        spread = max(haversine_km(lat, lon, x["lat"], x["lon"]) for x in m)
        support = len(m) / TOP_K
        conf = float(min(0.95, (support ** 0.5) * (float(w.mean()) - SIM_FLOOR) / (1 - SIM_FLOOR) * 2.0))
        out.append({"lat": lat, "lon": lon, "radius_km": float(max(0.5, min(CLUSTER_KM, spread))), "confidence": conf,
                    "support": len(m), "mean_sim": float(w.mean()), "province": m[0]["province"],
                    "sources": sorted({str(x["source"]) for x in m})})
    out.sort(key=lambda c: -c["confidence"])
    return out[:MAX_CANDIDATES], neigh
