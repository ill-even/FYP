"""Province polygons, city lookup and "search area" filtering.

Province boundaries: data/pak_adm1.geojson (geoBoundaries ADM1, CC BY 4.0 -- the same boundaries the
regional-style model was labelled with). Falls back to the rough bounding boxes in fusion/geo_utils.py
when the file isn't there.

A search area narrows a run to one province and/or one city:
    {"province": "Sindh" | None, "city": "Karachi" | None, "radius_km": 25}
"""
from __future__ import annotations

import json
import os

from .geo import haversine_km

PROVINCES = ["Azad Kashmir", "Balochistan", "Gilgit-Baltistan", "Islamabad Capital Territory",
             "Khyber Pakhtunkhwa", "Punjab", "Sindh"]
_ALIASES = {"Azad Jammu and Kashmir": "Azad Kashmir", "AJK": "Azad Kashmir", "ICT": "Islamabad Capital Territory",
            "Islamabad": "Islamabad Capital Territory", "KP": "Khyber Pakhtunkhwa", "KPK": "Khyber Pakhtunkhwa",
            "GB": "Gilgit-Baltistan"}
DEFAULT_CITY_RADIUS_KM = 25.0

_POLYS = None


def _geojson_path():
    from_env = os.environ.get("PAKGEO_DATA_DIR")
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    for d in filter(None, (from_env, os.path.join(here, "data"))):
        p = os.path.join(d, "pak_adm1.geojson")
        if os.path.isfile(p):
            return p
    return None


def _polygons():
    global _POLYS
    if _POLYS is None:
        _POLYS = {}
        path = _geojson_path()
        if path:
            try:
                from shapely.geometry import shape
                from shapely.prepared import prep
                with open(path, encoding="utf-8") as f:
                    for feat in json.load(f)["features"]:
                        geom = shape(feat["geometry"])
                        _POLYS[canonical_province(feat["properties"]["shapeName"])] = (geom.bounds, prep(geom))
            except Exception:
                _POLYS = {}
    return _POLYS


def canonical_province(name):
    if not name:
        return None
    return _ALIASES.get(name, name)


def province_of(lat, lon):
    """Province containing the point (real polygons when available)."""
    polys = _polygons()
    if polys:
        from shapely.geometry import Point
        pt = Point(lon, lat)
        for name, (b, poly) in polys.items():
            if b[0] <= lon <= b[2] and b[1] <= lat <= b[3] and poly.contains(pt):
                return name
        return None
    from ..fusion.geo_utils import approximate_province
    return canonical_province(approximate_province(lat, lon))


def cities_by_province():
    """{province: [city names sorted by importance]} from the bundled gazetteer."""
    from .pk_gazetteer_data import get_gazetteer
    out = {p: [] for p in PROVINCES}
    for e in sorted(get_gazetteer().entries, key=lambda e: -e.importance):
        if e.entity_type == "CITY":
            p = province_of(e.lat, e.lon)
            if p in out and e.canonical_name not in out[p]:
                out[p].append(e.canonical_name)
    return out


def city_location(name):
    from .pk_gazetteer_data import get_gazetteer
    for e in get_gazetteer().entries:
        if e.entity_type == "CITY" and e.canonical_name.lower() == (name or "").lower():
            return e.lat, e.lon
    return None


def normalize_area(area):
    """Fills in the city centre; returns None for "anywhere in Pakistan"."""
    if not area:
        return None
    prov = canonical_province(area.get("province")) or None
    city = area.get("city") or None
    if not prov and not city:
        return None
    out = {"province": prov, "city": city, "radius_km": float(area.get("radius_km") or DEFAULT_CITY_RADIUS_KM)}
    if city:
        loc = city_location(city)
        if loc:
            out["lat"], out["lon"] = loc
            out["province"] = out["province"] or province_of(*loc)
        else:
            out["city"] = None
    return out


def in_area(lat, lon, area):
    if not area:
        return True
    if area.get("lat") is not None:
        return haversine_km(lat, lon, area["lat"], area["lon"]) <= area["radius_km"]
    return province_of(lat, lon) == area["province"]


def describe_area(area):
    if not area:
        return "all of Pakistan"
    if area.get("lat") is not None:
        return f"{area['city']} (within {area['radius_km']:.0f} km)"
    return area["province"]
