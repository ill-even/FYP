"""Step 3 -- entity classification (Section 5, Step 3).

The spec assumes a trained "Pakistan geography NER model" exists to classify
OCR text into CITY / DISTRICT / PROVINCE / LANDMARK / ROAD_NAME / PHONE_PREFIX /
POSTAL_CODE / INSTITUTION / NONE before the gazetteer is even consulted. No such
model exists (there is no public, labeled Urdu+English Pakistani-signage NER
dataset to train one on) -- the same category of gap as PRNU's "camera market
database" earlier in this project.

The practical substitute used here: structurally-recognizable types (phone
numbers, postal codes, road/institution keywords) are classified by pattern
first; everything else is classified by asking the gazetteer itself what kind
of place it matched (a "Lahore" match tells you it's a CITY -- you don't need
a separate classifier to know that). This changes the ORDER in the spec's
pseudocode (classify-then-lookup becomes lookup-informs-classification) but
the end result -- an (entity_type, location) pair per OCR span -- is the same
shape the fusion layer needs. See pipeline2/README section on this file.
"""
from __future__ import annotations

import re

from ..common.telecom import find_phone_numbers, find_postal_codes

_ROAD_KEYWORDS = re.compile(
    r"\b(road|street|st\.?|avenue|ave\.?|boulevard|blvd|highway|link\s*road|bypass|chowk|"
    r"bazaar|bazar|gali|mohalla|colony|society|town|phase|sector)\b", re.IGNORECASE)
_INSTITUTION_KEYWORDS = re.compile(
    r"\b(university|college|hospital|school|academy|airport|railway\s*station|"
    r"police\s*station|thana|bank|mosque|masjid|stadium|museum|fort|park)\b",
    re.IGNORECASE)


def classify_text_span(text, gazetteer, fuzzy_threshold=0.85):
    """Returns a list of {entity_type, matched_name, lat, lon, radius_km,
    gazetteer_score, raw_confidence_multiplier} -- zero, one, or several
    (ambiguous OCR text can plausibly match more than one place)."""
    text = text.strip()
    if not text:
        return []

    results = []

    for phone in find_phone_numbers(text):
        if phone["kind"] == "LANDLINE":
            results.append({"entity_type": "PHONE_PREFIX", "matched_name": phone["raw"],
                            "phone": phone, "lat": None, "lon": None})
        elif phone["kind"] == "MOBILE":
            results.append({"entity_type": "PHONE_PREFIX_MOBILE_NONGEO", "matched_name": phone["raw"],
                            "phone": phone, "lat": None, "lon": None})
    if results:      # a phone number is unambiguous; don't also try to place-name-match its digits
        return results

    for pc in find_postal_codes(text):
        results.append({"entity_type": "POSTAL_CODE", "matched_name": pc["raw"], "lat": None, "lon": None})
    if results:
        return results

    place_matches = gazetteer.lookup(text, fuzzy_threshold=fuzzy_threshold)
    for entry, score in place_matches:
        results.append({"entity_type": entry.entity_type, "matched_name": entry.canonical_name,
                        "lat": entry.lat, "lon": entry.lon, "radius_km": entry.radius_km,
                        "gazetteer_score": score * entry.importance})

    if not results:
        if _ROAD_KEYWORDS.search(text):
            results.append({"entity_type": "ROAD_NAME", "matched_name": text, "lat": None, "lon": None})
        elif _INSTITUTION_KEYWORDS.search(text):
            results.append({"entity_type": "INSTITUTION", "matched_name": text, "lat": None, "lon": None})

    return results
