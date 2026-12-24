"""Sub-stage B: fine-grained re-ranking (Section 6.3) -- REDESIGNED against
the artifacts this project actually produces, not the spec's literal
"OSM-derived street-level reference imagery" (no such downloadable dataset
exists at the needed scale/API -- see colab_notebooks/02's docstring).

Combined fine score for each top-K coarse candidate:
    0.6 * cosine_similarity(query_SigLIP_embedding, candidate_tile_SigLIP_embedding)
  + 0.4 * regional_style_match(query_photo, candidate_location)

The 0.6/0.4 split mirrors the spec's own visual/infrastructure weighting
(Section 6.3's `0.6 * best_fine_score + 0.4 * infra_match_score`) applied to
the two real signals available here instead of the spec's literal two steps.
Honest limitation: the first term reuses the SAME embedding space as the
coarse match (no independent higher-resolution reference imagery exists to
compare against), so it is a second look at similar evidence, not a fully
independent confirmation -- documented rather than presented as more than
it is.

regional_style_match = P(candidate's province | photo) x province reliability.
P comes from the style embedding's similarity to each province centroid
(regional_style.province_probabilities). The reliability factor is the
validation F1 the notebook measured for that province, shipped in
regional_style_config.json -- the same idea as gap_x3.py's MODULE_RELIABILITY:
the training data is ~95% Sindh+Punjab, so a province the model demonstrably
can't recognise (Balochistan in the first run) gets ~no style vote instead of
a confident wrong one.
"""
from __future__ import annotations

from .regional_style import (RegionalStyleUnavailableError, embed_image, get_config,
                             province_probabilities)

DEFAULT_RELIABILITY = 0.5   # province missing from the config's reliability table: neither trusted nor zeroed


def _nearest_province(lat, lon):
    from ..common.pk_gazetteer_data import get_gazetteer
    best_prov, best_dist = None, float("inf")
    for e in get_gazetteer().entries:
        if e.entity_type != "PROVINCE":
            continue
        d = (e.lat - lat) ** 2 + (e.lon - lon) ** 2
        if d < best_dist:
            best_dist, best_prov = d, e.canonical_name
    return best_prov


def rerank_candidates(query_image_bgr, coarse_candidates, locatability_score,
                      siglip_model_name="google/siglip-base-patch16-224",
                      regional_style_model_dir=None, province_centroids=None, top_k=3):
    """coarse_candidates: output of coarse_matcher.query_coarse (already has
    tile_id/lat/lon/raw_score -- this function does NOT re-embed the query
    against the satellite index again; pass the SAME query_embedding used for
    the coarse stage via `query_embedding` for the first (visual) term.

    province_centroids: optional {province_name: embedding} override. By
    default the centroids exported in regional_style_config.json are used;
    with neither, the regional-style term is skipped and the fine score is
    visual-similarity-only (noted in the output, not silently substituted).
    """
    from . import siglip_embedder
    notes = []
    try:
        query_embedding = siglip_embedder.embed_image(query_image_bgr, siglip_model_name)
    except siglip_embedder.SigLIPUnavailableError as exc:
        return [], [f"Fine re-ranking skipped: {exc}"]

    style_probs, reliability = {}, {}
    if regional_style_model_dir is not None:
        try:
            style_embedding = embed_image(query_image_bgr, regional_style_model_dir)
            config = get_config(regional_style_model_dir)
            style_probs = province_probabilities(style_embedding, config, province_centroids)
            reliability = config.get("province_reliability") or {}
            if not style_probs:
                notes.append("Regional-style embedding computed, but no province centroids (neither in "
                             "regional_style_config.json nor passed in); visual-similarity-only fine score used.")
        except RegionalStyleUnavailableError as exc:
            notes.append(f"Regional-style term unavailable: {exc}")
    style_ok = bool(style_probs)

    results = []
    for cand in coarse_candidates[:top_k]:
        # NOTE: cand["raw_score"] IS the visual similarity already, from the
        # SAME embedding space -- no separate reference-image fetch happens
        # (see module docstring for why).
        visual_term = cand["raw_score"]
        infra_term, province, style_prob, prov_reliability = 0.0, None, None, None
        if style_ok:
            province = _nearest_province(cand["lat"], cand["lon"])
            style_prob = style_probs.get(province, 0.0)
            prov_reliability = float(reliability.get(province, DEFAULT_RELIABILITY))
            infra_term = style_prob * prov_reliability

        combined = (0.6 * visual_term + 0.4 * infra_term) if style_ok else visual_term
        results.append({**cand, "fine_score": combined * locatability_score,
                        "visual_term": visual_term, "infra_term": infra_term if style_ok else None,
                        "style_province": province, "style_prob": style_prob,
                        "style_reliability": prov_reliability})

    results.sort(key=lambda c: -c["fine_score"])
    return results, notes
