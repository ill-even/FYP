"""Pipeline 3 -- Visual geolocation (Section 6).

Flow:
  GeoCLIP pass (geoclip_locator.py): one CLIP forward pass gives a Pakistan-only probability map, a
  ground-vs-aerial score and a scene locatability score.
    ground-level photo -> GeoCLIP candidates (city/region level) + province prior
    aerial / drone     -> Sentinel-2 satellite tile matching (coarse FAISS -> fine re-rank), as before
  Without GeoCLIP installed, the satellite path runs for every photo (the original design).
Matching ground photos against satellite tiles was measured to be close to random (median error several hundred km
on Mapillary street photos), which is why ground photos no longer go down that path.
Output is LocationCandidate/RegionPrior lists, the same shape as Pipelines 1 and 2.
"""
from __future__ import annotations

import os

from ..common import LocationCandidate, RegionPrior, haversine_km
from . import coarse_matcher, locatability, siglip_embedder
from .fine_reranker import rerank_candidates

FINE_RERANK_THRESHOLD = 0.5   # Section 6.3: "Triggered ... when locatability_score > 0.5"
AREA_SEARCH_K = 400
GEOCLIP_ENABLED = True          # tests switch this off to exercise the satellite path with fake models
GROUND_THRESHOLD = 0.1          # CLIP zero-shot P(ground level) below this = near-vertical view, satellite matching added
                                # (street photos ~0.96, oblique drone shots ~0.1-0.4, satellite tiles ~0)
PROVINCE_PRIOR_MIN = 0.45       # GeoCLIP province mass needed to emit a province RegionPrior


STREET_TRUST = 0.55          # street match trusted on its own above this confidence
STREET_AGREE_KM = 50.0       # ... or when it lands this close to a GeoCLIP candidate
STREET_DAMP = 0.4            # otherwise it stays on the list as an alternative at this fraction
CORROBORATE_KM = 5.0         # a GeoCLIP / street guess this close to a recognised landmark supports it
LANDMARK_DAMP = 0.6          # ... one further away is a coarser rival and is kept as an alternative at this fraction


def _gate_street(street, geoclip):
    """Measured on 33 held-out street photos (300 m exclusion): street matches >= 0.6 confidence were a median
    1.1 km off, weak ones hundreds of km (Karachi photos matched to Peshawar-looking streets), where GeoCLIP was
    better. A weak match that agrees with GeoCLIP's region is kept and ranked just above it."""
    from ..common.geo import haversine_km
    for s in street:
        if s.confidence >= STREET_TRUST:
            continue
        near = [g for g in geoclip if haversine_km(s.lat, s.lon, g.lat, g.lon) <= STREET_AGREE_KM]
        if near:
            s.confidence = min(0.95, max(s.confidence, max(g.confidence for g in near) + 0.05))
            s.evidence += "; agrees with GeoCLIP's region"
        else:
            s.confidence *= STREET_DAMP
            s.evidence += "; weak match outside GeoCLIP's regions, kept as an alternative"
    return street


def _street_candidates(image_bgr, area, notes):
    """Approach 1: nearest geotagged street photos (data/street_index/). Silent no-op when not installed."""
    from . import geoclip_locator, street_retrieval
    if street_retrieval.index_dir() is None and not os.environ.get("PAKGEO_STREET_INDEX_KEY"):
        return []
    try:
        groups, _ = street_retrieval.search(geoclip_locator.retrieval_embedding(image_bgr), area=area)
    except Exception as exc:
        notes.append(f"Street-photo matching unavailable ({type(exc).__name__}: {exc}).")
        return []
    if not groups:
        notes.append("Street-photo matching: no spot where several of the most similar reference photos agree.")
    out = []
    for g in groups:
        out.append(LocationCandidate(g["lat"], g["lon"], g["confidence"], "VISUAL_STREET_MATCH",
                                     f"{g['support']} of the {street_retrieval.TOP_K} most similar geotagged street photos "
                                     f"were taken within {g['radius_km']:.1f} km of here (mean similarity "
                                     f"{100 * g['mean_sim']:.0f}%; {', '.join(g['sources'])})", radius_km=g["radius_km"]))
    return out


def _landmark_candidates(gc, area, notes):
    """Recognised landmarks (landmark_recognition.py): exact coordinates of a known place. Silent no-op without the index."""
    from . import landmark_recognition as lr
    if lr.index_dir() is None:
        return []
    try:
        regions = [(c["lat"], c["lon"], c["radius_km"]) for c in gc["candidates"]]
        matches, info = lr.recognise(gc["clip_feat"], area=area, regions=regions)
    except Exception as exc:
        notes.append(f"Landmark recognition unavailable ({type(exc).__name__}: {exc}).")
        return []
    if not matches:
        b = info.get("best")
        if b:
            notes.append(f"No landmark recognised (closest: {b['label']}, {100 * b['margin']:.1f} points ahead).")
        return []
    out = []
    for m in matches:
        out.append(LocationCandidate(m["lat"], m["lon"], m["confidence"], "VISUAL_LANDMARK",
                                     f"Recognised landmark: {m['label']} (name match {100 * m['text_sim']:.0f}%, reference "
                                     f"photo {100 * m['img_sim']:.0f}%, {100 * m['margin']:.1f} points ahead of any other "
                                     f"place" + (f"; Wikimedia Commons '{m['file']}'" if m["file"] else "") + ")",
                                     radius_km=0.15))
    notes.append("Landmark recognised: " + ", ".join(m["label"] for m in matches) + ".")
    return out


def _place_candidates(image_bgr, area, notes):
    """Exact-spot street match (place_recognition.py, MegaLoc). Silent no-op until its index and thresholds exist."""
    from . import place_recognition as pr
    if not pr.enabled():
        return []
    try:
        hits, best = pr.match(image_bgr, area=area)
    except Exception as exc:
        notes.append(f"Exact-spot street matching unavailable ({type(exc).__name__}: {exc}).")
        return []
    if not hits:
        notes.append(f"Exact-spot street matching: no close match (best similarity {100 * (best or 0):.0f}%).")
        return []
    h = hits[0]
    notes.append(f"Exact-spot street match in {h['city']} (similarity {100 * h['sim']:.0f}%).")
    return [LocationCandidate(h["lat"], h["lon"], h["confidence"], "VISUAL_PLACE_MATCH",
                              f"Same place as a geotagged Mapillary street photo in {h['city']} (MegaLoc similarity "
                              f"{100 * h['sim']:.0f}%; {h['support']} of the next {pr.TOP_K - 1} closest photos were taken "
                              f"within {int(1000 * pr.AGREE_KM)} m of it)", radius_km=h["radius_km"])]


def _corroborate(landmarks, others):
    """A GeoCLIP or street-photo guess a few km from a recognised landmark is the same answer at a coarser
    resolution: it raises the landmark's confidence and is folded into it, so it does not compete with the exact
    pin in fusion (whose clusters are only 1 km wide). A guess further away is damped: a named landmark that already
    passed the region check is more specific evidence than a 5-25 km visual cluster."""
    exact = [l for l in landmarks if l.radius_km <= 1.0]
    if not exact:
        return others
    rest = []
    for o in others:
        near = [l for l in exact if haversine_km(l.lat, l.lon, o.lat, o.lon) <= CORROBORATE_KM]
        if not near:
            o.confidence *= LANDMARK_DAMP
            rest.append(o)
            continue
        l = near[0]
        l.confidence = min(0.97, l.confidence + 0.5 * o.confidence * (1 - l.confidence))
        l.evidence += f"; supported by {o.source.replace('VISUAL_', '').lower()} {haversine_km(l.lat, l.lon, o.lat, o.lon):.1f} km away"
    return rest


def _ai_vision_candidates(image_bgr, area, notes):
    """Optional AI vision assist (ai_vision.py): a local model through Ollama, or the Claude API with a key. Off unless
    enabled in settings."""
    from . import ai_vision
    if not ai_vision.enabled():
        return []
    try:
        res = ai_vision.locate(image_bgr)
    except Exception as exc:
        notes.append(f"AI vision assist unavailable ({exc}).")
        return []
    from ..common.regions import in_area
    out = []
    for c in res.get("candidates", [])[:3]:
        if area and not in_area(c["lat"], c["lon"], area):
            continue
        conf = float(min(0.9, max(0.0, c["confidence"])))
        out.append(LocationCandidate(float(c["lat"]), float(c["lon"]), conf, "AI_VISION",
                                     f"AI vision ({ai_vision.model_label()}): {c['place']}, {c['city']}, {c['province']}, "
                                     f"{c['country']}; clues: " + "; ".join(res.get("clues", [])[:6]),
                                     radius_km=float(max(0.05, c["radius_km"]))))
    if out:
        notes.append(f"AI vision assist: {len(out)} candidate(s), best '{res['candidates'][0]['place']}'.")
    return out


def _geoclip_candidates(gc):
    """Confidence: sqrt of the cluster's probability mass (0.13 -> 0.36), damped only when GeoCLIP's world-gallery
    probability says the photo may not be from Pakistan at all."""
    damp = min(1.0, max(0.25, gc["pakistan_prob"] / 0.15))   # real Pakistani street photos score ~0.2-0.7, foreign ones < 0.1
    out = []
    for i, c in enumerate(gc["candidates"], 1):
        conf = min(0.9, c["prob"] ** 0.5) * damp
        out.append(LocationCandidate(c["lat"], c["lon"], conf, "VISUAL_GEOCLIP",
                                     f"GeoCLIP rank {i}: {100 * c['prob']:.1f}% of the Pakistan probability within 30 km "
                                     f"({c['province']}); photo is {100 * gc['pakistan_prob']:.0f}% likely to be in Pakistan",
                                     radius_km=c["radius_km"]))
    return out


def _evidence(c):
    text = f"Satellite tile {c['tile_id']}, fine score={c['fine_score']:.3f}"
    if c.get("style_province"):
        text += (f"; regional style looks {c['style_province']} with p={c['style_prob']:.2f} "
                 f"(x province reliability {c['style_reliability']:.2f})")
    return text


def run_visual_pipeline(image_bgr, index_path, meta_path, geographic_prior=None,
                        regional_style_model_dir=None, province_centroids=None,
                        coarse_top_k=10, fine_top_k=3, area=None):
    """Returns {point_candidates, locatability_score, locatability_method, ran, notes}.

    area: normalised search area (pakgeo.common.regions) -- the satellite search is widened to the top
    AREA_SEARCH_K tiles, then restricted to tiles inside the area."""
    notes, region_priors, gc, landmarks = [], [], None, []
    if GEOCLIP_ENABLED:
        try:
            from . import geoclip_locator
            gc = geoclip_locator.locate(image_bgr, area=area)
        except Exception as exc:                 # not installed / failed to load -> satellite path for everything
            notes.append(f"GeoCLIP unavailable ({exc}); using satellite matching only.")
    if gc:
        score, method = gc["locatability"], "clip_zero_shot"
        top = sorted(gc["province_probs"].items(), key=lambda kv: -kv[1])[:3]
        notes.append(f"Locatability {score:.2f} (CLIP zero-shot); ground-level {gc['ground_prob']:.2f}; "
                     f"P(photo in Pakistan) {gc['pakistan_prob']:.2f}; GeoCLIP provinces: "
                     + ", ".join(f"{p} {v:.2f}" for p, v in top))
        notes.extend(gc["notes"])
        if top and top[0][1] >= PROVINCE_PRIOR_MIN:
            region_priors.append(RegionPrior(top[0][0], float(top[0][1]), "VISUAL_GEOCLIP_PROVINCE",
                                             f"GeoCLIP puts {100 * top[0][1]:.0f}% of its probability in {top[0][0]}"))
        # GeoCLIP and street matching run for every photo, oblique drone shots included (GeoCLIP was trained on them;
        # on our test photos satellite matching put oblique city views 235-890 km off). Landmarks and AI vision first.
        geo = _geoclip_candidates(gc)
        exact = (_landmark_candidates(gc, area, notes) + _place_candidates(image_bgr, area, notes)
                 + _ai_vision_candidates(image_bgr, area, notes))
        landmarks = exact + _corroborate(exact, geo + _gate_street(_street_candidates(image_bgr, area, notes), geo))
        if gc["ground_prob"] >= GROUND_THRESHOLD:
            return {"point_candidates": landmarks, "region_priors": region_priors,
                    "locatability_score": score, "locatability_method": method, "ran": True, "notes": notes}
        notes.append("Near-vertical aerial view: Sentinel-2 satellite tile matching added.")
    else:
        score, method, breakdown = locatability.estimate_locatability(image_bgr)
        notes.append(f"Locatability {score:.2f} ({method}): {breakdown}" if breakdown else f"Locatability {score:.2f} ({method})")

    try:
        index, meta_df = coarse_matcher.load_satellite_index(index_path, meta_path)
    except coarse_matcher.SatelliteIndexUnavailableError as exc:
        return {"point_candidates": list(landmarks), "region_priors": region_priors, "locatability_score": score,
                "locatability_method": method, "ran": False, "notes": notes + [str(exc)]}

    try:
        query_embedding = siglip_embedder.embed_image(image_bgr)
    except siglip_embedder.SigLIPUnavailableError as exc:
        return {"point_candidates": list(landmarks), "region_priors": region_priors, "locatability_score": score,
                "locatability_method": method, "ran": False, "notes": notes + [str(exc)]}

    if area:
        from ..common.regions import describe_area, in_area
        wide = coarse_matcher.query_coarse(query_embedding, index, meta_df, top_k=AREA_SEARCH_K,
                                           geographic_prior=geographic_prior)
        coarse = [c for c in wide if in_area(c["lat"], c["lon"], area)][:coarse_top_k]
        notes.append(f"Satellite search restricted to {describe_area(area)}: {len(coarse)} of the top "
                     f"{AREA_SEARCH_K} tiles are inside it.")
    else:
        coarse = coarse_matcher.query_coarse(query_embedding, index, meta_df, top_k=coarse_top_k,
                                            geographic_prior=geographic_prior)
    if not coarse:
        notes.append("Coarse satellite match returned no candidates.")
        return {"point_candidates": list(landmarks), "region_priors": region_priors, "locatability_score": score,
                "locatability_method": method, "ran": True, "notes": notes}

    if score <= FINE_RERANK_THRESHOLD:
        notes.append(f"Locatability <= {FINE_RERANK_THRESHOLD}; skipping fine re-ranking (Section 6.3), "
                     "using coarse matches directly at reduced confidence.")
        final = [{**c, "fine_score": c["biased_score"] * score} for c in coarse[:fine_top_k]]
    else:
        final, rerank_notes = rerank_candidates(image_bgr, coarse, score,
                                                regional_style_model_dir=regional_style_model_dir,
                                                province_centroids=province_centroids, top_k=fine_top_k)
        notes.extend(rerank_notes)
        if not final:      # fine re-ranking itself failed (e.g. SigLIP unavailable there too) -- fall back
            final = [{**c, "fine_score": c["biased_score"] * score} for c in coarse[:fine_top_k]]

    point_candidates = [
        LocationCandidate(c["lat"], c["lon"], min(1.0, max(0.0, c["fine_score"])), "VISUAL_SATELLITE_MATCH",
                          _evidence(c), radius_km=2.24)
        for c in final
    ]
    point_candidates = landmarks + point_candidates
    return {"point_candidates": point_candidates, "region_priors": region_priors, "locatability_score": score,
            "locatability_method": method, "ran": True, "notes": notes}
