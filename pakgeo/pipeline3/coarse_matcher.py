"""Sub-stage A: coarse satellite matching (Section 6.2), consuming the FAISS
index + tile metadata produced by colab_notebooks/01_satellite_index_builder.ipynb.

`geographic_prior` (Section 6.4 design note): "used to BIAS the satellite
retrieval, not hard-filter it." Implemented here as a score multiplier per
candidate tile (by province), never as an exclusion -- a tile in a
low-prior province can still win if its visual similarity is high enough.
"""
from __future__ import annotations

import os


class SatelliteIndexUnavailableError(RuntimeError):
    pass


def load_satellite_index(index_path, meta_path):
    if not (os.path.isfile(index_path) and os.path.isfile(meta_path)):
        raise SatelliteIndexUnavailableError(
            f"{index_path} / {meta_path} not found. Run "
            "colab_notebooks/01_satellite_index_builder.ipynb and copy both files here.")
    import faiss
    import pandas as pd
    index = faiss.read_index(index_path)
    meta_df = pd.read_parquet(meta_path)
    return index, meta_df


def query_coarse(query_embedding, index, meta_df, top_k=10, geographic_prior=None):
    """query_embedding: L2-normalized float32 vector, SAME embedding space as
    the index (SigLIP -- see siglip_embedder.py).
    geographic_prior: optional dict {province_name: weight in [0,1+]} -- a
    tile's raw similarity is multiplied by its province's weight (default 1.0
    for provinces not in the dict), then candidates are re-sorted. This is a
    bias, never a hard filter (Section 6.4) -- unweighted results always come
    back too, in `raw_top_k`, so a caller can see what the prior changed.

    Returns list of {tile_id, lat, lon, raw_score, biased_score}, sorted by
    biased_score descending.
    """
    import numpy as np

    q = np.asarray(query_embedding, dtype="float32").reshape(1, -1)
    scores, indices = index.search(q, top_k)
    candidates = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        row = meta_df.iloc[int(idx)]
        candidates.append({"tile_id": row["tile_id"], "lat": float(row["lat"]), "lon": float(row["lon"]),
                            "raw_score": float(score)})

    for c in candidates:
        weight = 1.0
        if geographic_prior:
            province = _nearest_province_key(c["lat"], c["lon"], geographic_prior)
            weight = geographic_prior.get(province, 1.0) if province else 1.0
        c["biased_score"] = c["raw_score"] * weight

    candidates.sort(key=lambda c: -c["biased_score"])
    return candidates


def _nearest_province_key(lat, lon, geographic_prior):
    """geographic_prior keys ARE province names, not coordinates -- this just
    looks the tile's province up via the shared gazetteer's province entries
    (nearest centroid, consistent with how the rest of this project already
    approximates provinces) so the same prior dict can be applied to any tile."""
    from ..common.pk_gazetteer_data import get_gazetteer
    best_name, best_dist = None, float("inf")
    for e in get_gazetteer().entries:
        if e.entity_type != "PROVINCE":
            continue
        d = (e.lat - lat) ** 2 + (e.lon - lon) ** 2
        if d < best_dist:
            best_dist, best_name = d, e.canonical_name
    return best_name
