"""Builds the built-in Pakistan gazetteer.

This is explicitly a STAND-IN for what the architecture doc actually specifies
(a GeoNames Pakistan dump + an OSM Pakistan extract). Neither is reachable from
this sandbox (geonames.org and OSM download mirrors are outside the network
allowlist), so this ships two things instead:

  1. `geonamescache` (a real PyPI package, MIT-licensed GeoNames excerpt) --
     370 real Pakistani populated places with verified coordinates.
  2. A small hand-curated set of provinces/territories and well-known named
     landmarks that geonamescache does not cover (it only has populated places).

Coverage gaps versus the real spec: no districts as a distinct administrative
layer (district names largely collide with city names and will still match
the CITY entries above), no roads, no postal-code-linked places. `load_geonames_tsv`
in gazetteer.py is ready to ingest the real dump the day it's downloaded on a
machine with network access -- nothing else in Pipeline 2 needs to change.
"""
from __future__ import annotations

import math

from .gazetteer import Gazetteer, GazetteerEntry

# Hand-verified (see chat: cross-checked against Wikipedia + government sources).
# Radius is a rough built-up-area size, not an administrative boundary.
_PROVINCES = [
    ("Punjab", 31.0, 72.5, 150.0),
    ("Sindh", 26.0, 68.5, 130.0),
    ("Khyber Pakhtunkhwa", 34.5, 72.0, 120.0),
    ("Balochistan", 28.5, 65.0, 200.0),
    ("Azad Kashmir", 33.9, 73.7, 60.0),
    ("Gilgit-Baltistan", 35.8, 74.8, 100.0),
    ("Islamabad Capital Territory", 33.68, 73.05, 15.0),
]

# Well-known named landmarks (real, verifiable coordinates), not in geonamescache
# because it only carries populated places, not monuments/buildings. alt_names
# include the Urdu-script-transliterated term actually used on local signage
# (e.g. "Masjid" not "Mosque") since that is what OCR will most often read.
_LANDMARKS = [
    ("Faisal Mosque", 33.7295, 73.0372, "Islamabad", ("Faisal Masjid",)),
    ("Minar-e-Pakistan", 31.5925, 74.3100, "Lahore", ("Minar e Pakistan",)),
    ("Badshahi Mosque", 31.5881, 74.3095, "Lahore", ("Badshahi Masjid",)),
    ("Lahore Fort", 31.5882, 74.3157, "Lahore", ("Shahi Qila",)),
    ("Shalimar Gardens", 31.5872, 74.3775, "Lahore", ("Shalamar Bagh",)),
    ("Data Darbar", 31.5852, 74.3103, "Lahore", ()),
    ("Mazar-e-Quaid", 24.8615, 67.0303, "Karachi", ("Quaid's Mausoleum", "Mazar e Quaid")),
    ("Clifton Beach", 24.8138, 67.0299, "Karachi", ()),
    ("Rohtas Fort", 32.9656, 73.5822, "Jhelum", ("Qila Rohtas",)),
    ("Khyber Pass", 34.0964, 71.0483, "near Peshawar", ()),
    ("Mohenjo-daro", 27.3294, 68.1381, "Larkana district", ("Mohenjodaro",)),
    ("Hiran Minar", 31.7906, 73.9536, "Sheikhupura", ()),
]


def _build():
    entries = list(_provinces()) + list(_landmarks()) + list(_geonamescache_cities())
    return Gazetteer(entries)


def _provinces():
    for name, lat, lon, radius in _PROVINCES:
        yield GazetteerEntry(name, "PROVINCE", lat, lon, radius, importance=0.9)


def _landmarks():
    for name, lat, lon, _near, alt in _LANDMARKS:
        yield GazetteerEntry(name, "LANDMARK", lat, lon, radius_km=1.0, importance=0.95, alt_names=alt)


def _geonamescache_cities():
    import geonamescache
    gc = geonamescache.GeonamesCache()
    for v in gc.get_cities().values():
        if v.get("countrycode") != "PK":
            continue
        pop = v.get("population", 0) or 0
        # log-scaled importance: a fuzzy match to "Karachi" should outrank one to an
        # obscure same-named hamlet. Range chosen so it never beats a curated entry.
        importance = min(0.85, 0.35 + 0.08 * math.log10(pop + 1))
        alt = tuple(v.get("alternatenames") or ())
        yield GazetteerEntry(v["name"], "CITY", float(v["latitude"]), float(v["longitude"]),
                             radius_km=15.0 if pop > 1_000_000 else 6.0, importance=importance, alt_names=alt)


_INSTANCE = None


def get_gazetteer():
    global _INSTANCE
    if _INSTANCE is None:
        _INSTANCE = _build()
    return _INSTANCE
