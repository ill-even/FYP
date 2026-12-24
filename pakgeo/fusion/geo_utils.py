"""Small geo helper used only by Fusion. haversine_km/PAKISTAN_BBOX/
in_pakistan_bbox already exist in pakgeo.common.geo -- this file doesn't
duplicate them, just adds the one thing that doesn't exist anywhere yet."""
from typing import Optional

# ---------------------------------------------------------------------------
# APPROXIMATE province lookup -- rectangular bounding boxes, NOT real polygons.
# ---------------------------------------------------------------------------
# pakgeo.common.gazetteer.py does forward lookup (place NAME -> lat/lon), not
# reverse (lat/lon -> province NAME) -- nothing in the existing codebase does
# this. This exists so Fusion can populate `admin_levels` and apply
# region-prior boosts without a new dependency. Deliberately crude (province
# borders are not rectangles -- these boxes overlap at the edges). If a real
# reverse-geocode becomes available (e.g. a province-polygon GeoJSON loaded
# into pakgeo.common.gazetteer), swap it in via run_fusion(region_lookup=...).

_PROVINCE_BBOXES = [
    # (name, south, north, west, east) -- rough, for approximation only
    ("Islamabad Capital Territory", 33.49, 33.84, 72.77, 73.25),
    ("Khyber Pakhtunkhwa", 31.0, 36.95, 69.3, 74.1),
    ("Gilgit-Baltistan", 34.4, 37.05, 72.5, 77.5),
    ("Azad Jammu and Kashmir", 33.0, 36.4, 73.0, 75.5),
    ("Punjab", 27.7, 34.05, 69.3, 75.4),
    ("Sindh", 23.5, 28.6, 66.6, 71.2),
    ("Balochistan", 24.9, 32.1, 60.5, 70.5),
]


def approximate_province(lat: float, lon: float) -> Optional[str]:
    for name, s, n, w, e in _PROVINCE_BBOXES:
        if s <= lat <= n and w <= lon <= e:
            return name
    return None
