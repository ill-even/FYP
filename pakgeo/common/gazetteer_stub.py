"""A minimal, hand-written Pakistan place table.

This is NOT the real gazetteer described in the architecture (GeoNames Pakistan
dump + OSM Pakistan extract) -- that is Pipeline 2's job, and it will support
fuzzy matching over a far larger place set. This stub exists so Pipeline 1 can
resolve IPTC City/Province/Country fields to coordinates *today*, without
waiting on Pipeline 2. `resolve_place()` is written as a narrow interface so
swapping in the real gazetteer later is a one-line change in pipeline1_metadata.py.

Coordinates are city/region CENTROIDS, deliberately coarse -- IPTC City means
"somewhere in this city", not a point.
"""

# (lat, lon, approx_radius_km) -- radius is a rough built-up-area size, not
# an administrative boundary.
CITIES = {
    "karachi": (24.8607, 67.0011, 25.0),
    "lahore": (31.5497, 74.3436, 20.0),
    "islamabad": (33.6844, 73.0479, 15.0),
    "rawalpindi": (33.5651, 73.0169, 12.0),
    "faisalabad": (31.4180, 73.0790, 12.0),
    "multan": (30.1575, 71.5249, 10.0),
    "peshawar": (34.0151, 71.5249, 10.0),
    "quetta": (30.1798, 66.9750, 10.0),
    "hyderabad": (25.3960, 68.3578, 10.0),
    "gujranwala": (32.1877, 74.1945, 8.0),
    "sialkot": (32.4945, 74.5229, 6.0),
    "sukkur": (27.7052, 68.8574, 6.0),
    "bahawalpur": (29.4000, 71.6833, 6.0),
    "sargodha": (32.0836, 72.6711, 6.0),
    "abbottabad": (34.1688, 73.2215, 5.0),
    "mardan": (34.1989, 72.0404, 5.0),
    "gujrat": (32.5740, 74.0789, 5.0),
    "sheikhupura": (31.7130, 73.9783, 5.0),
    "larkana": (27.5590, 68.2120, 5.0),
    "gwadar": (25.1216, 62.3254, 5.0),
    "muzaffarabad": (34.3700, 73.4711, 5.0),
    "gilgit": (35.9182, 74.3082, 5.0),
    "skardu": (35.2971, 75.6333, 5.0),
}

PROVINCES = {
    "punjab": (31.0, 72.5, 150.0),
    "sindh": (26.0, 68.5, 130.0),
    "khyber pakhtunkhwa": (34.5, 72.0, 120.0),
    "kpk": (34.5, 72.0, 120.0),
    "balochistan": (28.5, 65.0, 200.0),
    "azad kashmir": (33.9, 73.7, 60.0),
    "ajk": (33.9, 73.7, 60.0),
    "gilgit-baltistan": (35.8, 74.8, 100.0),
    "gilgit baltistan": (35.8, 74.8, 100.0),
    "islamabad capital territory": (33.68, 73.05, 15.0),
}

COUNTRY_NAMES = {"pakistan"}


def resolve_place(name, entity_type=None):
    """name: free-text place string (e.g. from IPTC City, or later OCR).
    entity_type: 'CITY' | 'PROVINCE' | 'COUNTRY' | None (try all).
    Returns (lat, lon, radius_km, matched_name) or None. Exact match only
    (case/whitespace-insensitive) -- fuzzy matching is Pipeline 2's gazetteer."""
    if not name:
        return None
    key = " ".join(name.strip().lower().split())

    if entity_type in (None, "CITY") and key in CITIES:
        lat, lon, r = CITIES[key]
        return (lat, lon, r, key)
    if entity_type in (None, "PROVINCE") and key in PROVINCES:
        lat, lon, r = PROVINCES[key]
        return (lat, lon, r, key)
    if entity_type == "COUNTRY" and key in COUNTRY_NAMES:
        return None  # a whole country is a RegionPrior, not a point -- caller handles this case
    return None
