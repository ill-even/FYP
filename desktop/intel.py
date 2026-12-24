"""Location intel for a predicted point: address, zone and every named landmark
inside the predicted area.

Online (default), all OpenStreetMap data:
  * Nominatim reverse geocoding -> street / area / city / district / province
  * Photon (komoot) reverse search at the centre and 4 points around it -> named
    landmarks and roads inside the predicted circle (fast, ~1 s per point)
  * Overpass (land-use zone, and landmarks if Photon fails) -- short timeout,
    since the public Overpass servers are often overloaded or unreachable
Offline (or if OSM is unreachable): the bundled Pakistan gazetteer.
The services ask for a descriptive User-Agent and light use (Nominatim: max
1 request/second), so results are cached and Nominatim calls are serialised.
"""
from __future__ import annotations

import math
import threading
import time

from pakgeo.common import haversine_km
from pakgeo.common.pk_gazetteer_data import get_gazetteer
from pakgeo.fusion.geo_utils import approximate_province

USER_AGENT = "PAKGEO-GapX3/1.0 (final-year-project forensic geolocation desktop app)"
NOMINATIM = "https://nominatim.openstreetmap.org/reverse"
PHOTON = "https://photon.komoot.io/reverse"
OVERPASS = ["https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter"]
OVERPASS_TIMEOUT_S = 10
_MAJOR = {"Mosque", "Church", "Temple", "Gurdwara", "Place Of Worship", "Hospital", "Clinic", "School", "College",
          "University", "Police", "Fire Station", "Bank", "Marketplace", "Bus Station", "Townhall", "Courthouse",
          "Library", "Post Office", "Embassy", "Attraction", "Museum", "Monument", "Memorial", "Fort", "Castle",
          "Station", "Halt", "Aerodrome", "Park", "Stadium", "Garden", "Mall", "Government", "Hotel", "Suburb",
          "Neighbourhood", "Quarter", "Commercial", "Cinema", "Theatre", "Community Centre", "Fuel"}
_ROAD_RANK = {"motorway": 0, "trunk": 1, "primary": 2, "secondary": 3, "tertiary": 4}
MIN_RADIUS_KM = 0.5
MAX_LANDMARKS = 60

_cache = {}
_overpass_down = [False]
_lock = threading.Lock()
_last_nominatim = [0.0]

_TAGS = [  # (key, regex or None for "any value") -- named features worth reporting as landmarks
    ("amenity", "^(place_of_worship|hospital|clinic|school|college|university|police|fire_station|bank|"
                "marketplace|bus_station|townhall|courthouse|library|post_office|fuel|community_centre|"
                "cinema|theatre|embassy|prison)$"),
    ("tourism", None), ("historic", None), ("railway", "^(station|halt)$"), ("aeroway", "^(aerodrome|terminal)$"),
    ("leisure", "^(park|stadium|sports_centre|garden)$"), ("shop", "^(mall|department_store|supermarket)$"),
    ("office", "^(government|diplomatic)$"), ("building", "^(mosque|church|temple|government|hospital|university|"
                                                          "commercial|train_station)$"),
    ("place", "^(neighbourhood|suburb|quarter|village|hamlet)$"),
]


def _kind(tags):
    if tags.get("amenity") == "place_of_worship":
        rel = tags.get("religion", "")
        return {"muslim": "Mosque", "christian": "Church", "hindu": "Temple", "sikh": "Gurdwara"}.get(rel, "Place of worship")
    for key, val in [(k, tags[k]) for k, _ in _TAGS if k in tags] + [(k, v) for k, v in tags.items() if k != "religion"]:
        return (key if val in ("yes", "*") else val).replace("_", " ").title()
    return "Landmark"


def _http(method, url, **kw):
    import requests
    r = requests.request(method, url, headers={"User-Agent": USER_AGENT, "Referer": "https://localhost/pakgeo"},
                         timeout=kw.pop("timeout", 20), **kw)
    r.raise_for_status()
    return r.json()


def _nominatim(lat, lon):
    with _lock:                                        # Nominatim policy: at most 1 request per second
        wait = 1.05 - (time.time() - _last_nominatim[0])
        if wait > 0:
            time.sleep(wait)
        _last_nominatim[0] = time.time()
        return _http("GET", NOMINATIM, params={"lat": lat, "lon": lon, "format": "jsonv2", "zoom": 18,
                                               "addressdetails": 1, "accept-language": "en"}, timeout=12)


def _overpass(lat, lon, radius_m):
    sel = "".join(f'nwr(around:{radius_m:.0f},{lat},{lon})["name"]["{k}"' + (f'~"{rx}"]' if rx else "]") + ";"
                  for k, rx in _TAGS)
    query = (f"[out:json][timeout:{OVERPASS_TIMEOUT_S}];({sel});out center tags {MAX_LANDMARKS * 4};"
             f"is_in({lat},{lon})->.a;area.a[\"landuse\"];out tags;")
    last = None
    for url in OVERPASS:
        try:
            return _http("POST", url, data={"data": query}, timeout=OVERPASS_TIMEOUT_S + 2)
        except Exception as exc:                       # try the mirror before giving up
            last = exc
    raise last


def _probe_points(lat, lon, radius_km):
    """Centre + 4 points at 60% of the radius, so landmarks across the whole circle are found."""
    pts = [(lat, lon)]
    d = 0.6 * radius_km
    for bearing in (0, 90, 180, 270):
        b = math.radians(bearing)
        pts.append((lat + d / 111.0 * math.cos(b), lon + d / (111.0 * math.cos(math.radians(lat))) * math.sin(b)))
    return pts


def _photon(lat, lon, radius_km):
    """Returns (landmarks, roads) from Photon reverse queries across the circle."""
    landmarks, roads, seen = [], {}, set()
    probe_r = max(0.3, 0.6 * radius_km)
    ok = 0
    for plat, plon in _probe_points(lat, lon, radius_km):
        try:
            feats = _http("GET", PHOTON, params={"lat": plat, "lon": plon, "radius": probe_r, "limit": 50, "lang": "en"},
                          timeout=10).get("features", [])
            ok += 1
        except Exception:
            continue
        for f in feats:
            p, (flon, flat) = f.get("properties", {}), f["geometry"]["coordinates"]
            name, key, val = p.get("name"), p.get("osm_key"), p.get("osm_value", "")
            d = haversine_km(lat, lon, flat, flon)
            if not name or d > radius_km:
                continue
            if key == "highway":
                if name not in roads or _ROAD_RANK.get(val, 9) < _ROAD_RANK.get(roads[name]["kind"], 9):
                    roads[name] = {"name": name, "kind": val, "distance_km": min(d, roads.get(name, {}).get("distance_km", d))}
                continue
            if name.lower() in seen or (key == "building" and val == "yes") or key in ("boundary", "landuse"):
                continue
            seen.add(name.lower())
            kind = _kind({key: val, **({"religion": "muslim"} if "masjid" in name.lower() else {})})
            landmarks.append({"name": name, "kind": kind, "lat": flat, "lon": flon, "distance_km": d,
                              "street": p.get("street")})
    if not ok:
        raise ConnectionError("Photon unreachable")
    roads = sorted(roads.values(), key=lambda r: (_ROAD_RANK.get(r["kind"], 9), r["distance_km"]))
    return sorted(landmarks, key=lambda x: x["distance_km"])[:MAX_LANDMARKS], roads[:10]


def _offline(lat, lon, radius_km):
    out = []
    for e in get_gazetteer().entries:
        if e.entity_type == "PROVINCE":
            continue
        d = haversine_km(lat, lon, e.lat, e.lon)
        if d <= max(radius_km, 15.0 if e.entity_type == "CITY" else radius_km):
            out.append({"name": e.canonical_name, "kind": e.entity_type.title(), "distance_km": d, "lat": e.lat, "lon": e.lon})
    return sorted(out, key=lambda x: x["distance_km"])[:MAX_LANDMARKS]


def location_intel(lat, lon, radius_km, online=True, radius_cap_km=5.0):
    """Returns address fields + landmarks inside the predicted circle (clamped to
    [MIN_RADIUS_KM, radius_cap_km]); distances are formatted for display."""
    search_km = max(MIN_RADIUS_KM, min(float(radius_km), float(radius_cap_km)))
    key = (round(lat, 5), round(lon, 5), round(search_km, 2), bool(online))
    if key in _cache:
        return _cache[key]

    intel = {"lat": lat, "lon": lon, "search_radius_km": search_km,
             "search_radius_text": f"{search_km * 1000:.0f} m" if search_km < 1 else f"{search_km:.1f} km",
             "clamped": search_km < float(radius_km), "source": "offline gazetteer",
             "street": None, "area": None, "city": None, "district": None,
             "province": approximate_province(lat, lon), "postcode": None, "zone": None,
             "landmarks": [], "roads": [], "errors": []}

    landmarks = None
    if online:
        try:
            landmarks, intel["roads"] = _photon(lat, lon, search_km)
            intel["source"] = "OpenStreetMap"
        except Exception as exc:
            intel["errors"].append(f"Photon landmark search failed ({type(exc).__name__})")
        try:
            addr = _nominatim(lat, lon).get("address", {})
            intel.update({
                "street": addr.get("road") or addr.get("pedestrian") or addr.get("highway"),
                "area": addr.get("neighbourhood") or addr.get("suburb") or addr.get("quarter") or addr.get("village"),
                "city": addr.get("city") or addr.get("town") or addr.get("municipality") or addr.get("county"),
                "district": addr.get("state_district") or addr.get("county"),
                "province": addr.get("state") or intel["province"],
                "postcode": addr.get("postcode"),
            })
            intel["source"] = "OpenStreetMap"
        except Exception as exc:
            intel["errors"].append(f"Address lookup failed ({type(exc).__name__})")
        if not _overpass_down[0]:
            try:
                data = _overpass(lat, lon, search_km * 1000)
                seen, extra = {x["name"].lower() for x in landmarks or []}, []
                for el in data.get("elements", []):
                    tags = el.get("tags", {})
                    if el["type"] == "area":
                        intel["zone"] = intel["zone"] or tags.get("landuse", "").replace("_", " ").title() or None
                        continue
                    c = el.get("center") or {"lat": el.get("lat"), "lon": el.get("lon")}
                    name = tags.get("name:en") or tags.get("name")
                    if c.get("lat") is None or not name or name.lower() in seen:
                        continue
                    seen.add(name.lower())
                    extra.append({"name": name, "kind": _kind(tags), "lat": c["lat"], "lon": c["lon"],
                                  "distance_km": haversine_km(lat, lon, c["lat"], c["lon"])})
                landmarks = sorted((landmarks or []) + extra, key=lambda x: x["distance_km"])[:MAX_LANDMARKS]
                intel["source"] = "OpenStreetMap"
            except Exception:
                _overpass_down[0] = True          # don't make every later lookup wait on a dead server
        if landmarks is None:
            intel["errors"].append("Online landmark search unavailable; showing offline gazetteer")

    if landmarks is None:
        landmarks = _offline(lat, lon, search_km)
        if intel["city"] is None and landmarks:
            city = next((x for x in landmarks if x["kind"] == "City"), None)
            intel["city"] = city["name"] if city else None
    for x in landmarks:
        x["major"] = x["kind"] in _MAJOR or x["kind"].endswith(("Mosque", "Temple", "Church"))
    landmarks.sort(key=lambda x: (not x["major"], x["distance_km"]))
    for x in landmarks + intel["roads"]:
        d = x["distance_km"]
        x["distance_text"] = f"{d * 1000:.0f} m" if d < 1 else f"{d:.1f} km"
    for r in intel["roads"]:
        r["kind"] = r["kind"].replace("_", " ").title()
    intel["landmarks"] = landmarks
    if not intel["errors"]:
        _cache[key] = intel
    return intel
