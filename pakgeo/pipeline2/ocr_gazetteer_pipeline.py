"""Pipeline 2 -- OCR + Gazetteer (GeolocEngine_Algorithm_v1.md, Section 5).

Orchestrates: mask -> multi-script OCR -> classify each text span -> weight and
resolve against the gazetteer -> phone-prefix region priors. See
ner_classifier.py's docstring for why classification and gazetteer lookup are
merged into one step instead of the two separate steps the spec describes.

Entity-weight hierarchy (Section 5, Step 4): the spec orders 7 of its 8 non-NONE
entity types ("LANDMARK > POSTAL_CODE > PHONE_PREFIX > CITY > DISTRICT >
PROVINCE > ROAD_NAME") but never places INSTITUTION. It is inserted here between
LANDMARK and POSTAL_CODE: a named institution (a specific hospital, university
campus) is about as location-specific as a landmark, and considerably more
specific than a city name.
"""
from __future__ import annotations

from ..common import LocationCandidate, RegionPrior
from ..common.pk_gazetteer_data import get_gazetteer
from ..common.telecom import LANDLINE_AREA_CODES
from .ner_classifier import classify_text_span
from .ocr_engine import OCRUnavailableError, run_multiscript_ocr

ENTITY_WEIGHTS = {
    "LANDMARK": 1.0,
    "INSTITUTION": 0.9,     # spec gap, see module docstring
    "POSTAL_CODE": 0.8,     # currently never resolves to a location (see telecom.py); kept for when it does
    "PHONE_PREFIX": 0.7,    # matches Section 5 Step 5's own phone-prior confidence
    "CITY": 0.6,
    "DISTRICT": 0.5,
    "PROVINCE": 0.35,
    "ROAD_NAME": 0.2,
}
PHONE_PRIOR_CONFIDENCE = 0.70   # Section 5, Step 5 (spec's literal value)
CITY_CONTAINS_KM = 35.0         # a venue this close to a city named on the sign is taken to be in it


def _combine(existing, new):
    """Noisy-OR: the same place mentioned in several text spans should end up
    MORE confident, not just keep whichever reading happened to come first --
    matches the spirit of the spec's `add_or_update`, capped naturally at 1.0."""
    return 1.0 - (1.0 - existing) * (1.0 - new)


def run_ocr_gazetteer_pipeline(image_bgr, tamper_mask=None, gazetteer=None, langs=("en", "ur"),
                               landmark_lookup=True, online_lookup=False, area=None, detections=None):
    """Returns: point_candidates, region_priors, notes, ocr_detections, ran.

    landmark_lookup: also resolve sign text against OpenStreetMap place names (landmark_search.py);
    online_lookup adds Photon on top of the offline table. area: normalised search area
    (pakgeo.common.regions) -- landmark matches outside it are dropped. detections: reuse an earlier
    OCR result instead of running OCR again (the desktop app runs with and without the ELA mask)."""
    gazetteer = gazetteer or get_gazetteer()
    notes = []

    if tamper_mask is None:
        notes.append("No tamper mask available; OCR ran on the full image (nothing excluded).")

    if detections is None:
        try:
            detections = run_multiscript_ocr(image_bgr, tamper_mask, langs=langs)
        except OCRUnavailableError as exc:
            return {"point_candidates": [], "region_priors": [], "notes": [str(exc)],
                    "ocr_detections": [], "ran": False}

    candidates_by_key = {}       # (entity_type, matched_name) -> LocationCandidate
    priors_by_key = {}           # city -> RegionPrior
    mobile_count, postal_count, unresolved_count = 0, 0, 0

    for det in detections:
        entities = classify_text_span(det["text"], gazetteer)
        for ent in entities:
            etype = ent["entity_type"]

            if etype == "PHONE_PREFIX_MOBILE_NONGEO":
                mobile_count += 1
                continue
            if etype == "POSTAL_CODE":
                postal_count += 1
                continue

            if etype == "PHONE_PREFIX":
                city = ent["phone"]["city"]
                if city in priors_by_key:
                    priors_by_key[city].confidence = _combine(priors_by_key[city].confidence, PHONE_PRIOR_CONFIDENCE)
                else:
                    priors_by_key[city] = RegionPrior(city, PHONE_PRIOR_CONFIDENCE, "PHONE_PREFIX",
                                                      f"Landline number {det['text']!r} (area code for {city})")
                continue

            if ent.get("lat") is None:      # ROAD_NAME / INSTITUTION with no gazetteer resolution
                unresolved_count += 1
                continue

            weight = ENTITY_WEIGHTS.get(etype, 0.3)
            raw_conf = det["confidence"] * ent.get("gazetteer_score", 1.0)
            confidence = min(1.0, raw_conf * weight)
            key = (etype, ent["matched_name"])
            if key in candidates_by_key:
                candidates_by_key[key].confidence = _combine(candidates_by_key[key].confidence, confidence)
            else:
                candidates_by_key[key] = LocationCandidate(
                    ent["lat"], ent["lon"], confidence, f"OCR_{etype}",
                    f"OCR text {det['text']!r} matched to {ent['matched_name']}", radius_km=ent.get("radius_km", 5.0))

    landmark_matches = []
    if landmark_lookup and detections:
        from .landmark_search import search
        context = [(k[1], c.lat, c.lon) for k, c in candidates_by_key.items() if k[0] == "CITY"]
        try:
            landmark_matches = search(detections, context_cities=context, area=area, online=online_lookup)
        except Exception as exc:              # a broken POI table must not take Pipeline 2 down
            notes.append(f"Landmark lookup failed ({type(exc).__name__}: {exc})")
        for m in landmark_matches:
            weight = ENTITY_WEIGHTS["LANDMARK"] if m["key"] != "highway" else ENTITY_WEIGHTS["ROAD_NAME"] * 2
            key = ("OSM", m["name"], round(m["lat"], 3), round(m["lon"], 3))
            if key not in candidates_by_key:
                where = " (same city as text on the sign)" if m["in_context"] else ""
                candidates_by_key[key] = LocationCandidate(
                    m["lat"], m["lon"], min(1.0, m["confidence"] * weight), "OCR_OSM_LANDMARK",
                    f"OCR text {m['phrase']!r} matched OpenStreetMap place '{m['name']}' "
                    f"({m['value'].replace('_', ' ')}){where} [{m['source']}]", radius_km=m["radius_km"])
        # a venue found *because* the sign also names its city: the city reading is supporting evidence
        # for the venue, not a rival 15 km-wide candidate -- fold it in
        from ..common.geo import haversine_km
        for ck in [k for k in candidates_by_key if k[0] == "CITY"]:
            city = candidates_by_key[ck]
            inside = [k for k, c in candidates_by_key.items() if k[0] == "OSM" and c.radius_km < 3
                      and haversine_km(c.lat, c.lon, city.lat, city.lon) <= CITY_CONTAINS_KM]
            if inside:
                for k in inside:
                    c = candidates_by_key[k]
                    c.confidence = _combine(c.confidence, city.confidence)
                    c.evidence += f"; inside {ck[1]}, also named on the sign"
                del candidates_by_key[ck]
        if landmark_matches:
            notes.append(f"{len(landmark_matches)} OpenStreetMap place match(es) for sign text; best: "
                         f"'{landmark_matches[0]['name']}'.")

    if mobile_count:
        notes.append(f"{mobile_count} mobile phone number(s) found in image text; not used for location "
                     "(Pakistani mobile prefixes indicate carrier, not city).")
    if postal_count:
        notes.append(f"{postal_count} Pakistani-postal-code-shaped number(s) found; not resolved to a location "
                     "(no verified postal code -> region table available -- see telecom.py).")
    if unresolved_count:
        notes.append(f"{unresolved_count} road name / institution mention(s) recognised but not found in the "
                     "gazetteer (only major places are in the built-in table).")
    if not detections:
        notes.append("No text detected in the image (or the entire image was masked as tampered).")

    return {
        "point_candidates": list(candidates_by_key.values()),
        "region_priors": list(priors_by_key.values()),
        "notes": notes,
        "ocr_detections": detections,
        "landmark_matches": landmark_matches,
        "ran": True,
    }
