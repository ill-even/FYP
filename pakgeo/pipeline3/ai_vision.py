"""Optional AI vision assist: asks a vision-language model where the photo was taken (a local model through Ollama, or
the Claude API with a key).

A large model recognises landmarks, shop names, road signs, architecture and terrain from world knowledge and reasons
over all of them at once, which is why it can often name the exact spot. This module is OFF unless an API key is set
(settings -> AI vision assist, or the ANTHROPIC_API_KEY environment variable) because it sends the evidence image to
an external service; the evidence chain marks every candidate from it as "AI vision (external)".
"""
from __future__ import annotations

import base64
import json
import os

import cv2

MODEL = "claude-opus-5-5"
MAX_SIDE = 1568               # long side sent to the API (larger images are downscaled server-side anyway)
TIMEOUT_S = 120

SCHEMA = {
    "type": "object",
    "properties": {
        "candidates": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "place": {"type": "string"},
                    "city": {"type": "string"},
                    "province": {"type": "string"},
                    "country": {"type": "string"},
                    "lat": {"type": "number"},
                    "lon": {"type": "number"},
                    "radius_km": {"type": "number"},
                    "confidence": {"type": "number"},
                },
                "required": ["place", "city", "province", "country", "lat", "lon", "radius_km", "confidence"],
                "additionalProperties": False,
            },
        },
        "clues": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["candidates", "clues"],
    "additionalProperties": False,
}

PROMPT = (
    "You are assisting a forensic image geolocation analyst. Work out where this photo was taken, as precisely as the "
    "evidence allows. Use every visible clue: landmarks and famous buildings, shop and street signs (English and Urdu), "
    "phone numbers, vehicle number plates, architecture, road furniture, vegetation, terrain and skyline. The photo is "
    "probably from Pakistan but it may not be; say so if it is not.\n\n"
    "Return up to 3 candidate locations, most likely first. For each give the place (the specific landmark, road, "
    "market or neighbourhood), city, province, country, the latitude and longitude of the spot the camera shows, a "
    "radius_km that honestly reflects how precise you are (0.1 for a recognised landmark, a few km for a "
    "neighbourhood, tens of km for a region), and a confidence between 0 and 1. List the clues you used in 'clues'. "
    "If there is nothing identifiable, return a single low-confidence candidate at the region level."
)


class AIVisionUnavailableError(RuntimeError):
    pass


# ---- local backend: a vision-language model running on this PC through Ollama (nothing leaves the machine) ----------
# A 7B model reads signs and recognises places well but its own coordinates are often wrong, so (as in G3 and Img2Loc,
# where the VLM names the place and a database supplies the coordinates) every place it names is looked up in our
# offline OpenStreetMap index and gazetteer; the model's own lat/lon is used only to pick between same-name places.
OLLAMA_URL = os.environ.get("PAKGEO_OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.environ.get("PAKGEO_OLLAMA_MODEL", "qwen2.5vl:7b")
OLLAMA_MAX_SIDE = 1024
OLLAMA_TIMEOUT_S = 600          # first call loads the model (about a minute); one answer takes 60-90 s on a 6 GB card
LOCAL_CONF_CAP = {"place": 0.75, "city": 0.4, "province": 0.15}   # a grounded landmark > a city centre > a province
LOCAL_RADIUS_KM = {"city": 8.0, "province": 150.0}
ALT_FACTOR = 0.5                 # the model's 2nd and 3rd guesses
ALT_CITY_CAP = 0.2               # a 2nd/3rd guess that is only a city

LOCAL_SCHEMA = {
    "type": "object",
    "properties": {
        "signs": {"type": "array", "items": {"type": "string"}},
        "candidates": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "place": {"type": "string"}, "city": {"type": "string"}, "province": {"type": "string"},
                    "country": {"type": "string"}, "lat": {"type": "number"}, "lon": {"type": "number"},
                    "confidence": {"type": "number"},
                },
                "required": ["place", "city", "province", "country", "lat", "lon", "confidence"],
            },
        },
        "clues": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["signs", "candidates", "clues"],
}

LOCAL_PROMPT = (
    "You are helping a forensic analyst find where this photo was taken. It is probably in Pakistan.\n"
    "1. In 'signs', copy every readable piece of text in the photo exactly as written (shop boards, building names, "
    "road signs, banners, English and Urdu).\n"
    "2. Then give up to 3 candidate locations, most likely first. 'place' is the specific building, landmark, "
    "university, market, road or neighbourhood, written as its full official name (expand abbreviations on signs: "
    "for example a sign 'UIT' at a Karachi campus is 'Usman Institute of Technology'). Use an empty string for "
    "'place' if you only know the city. Give the city, the province (Punjab, Sindh, Khyber Pakhtunkhwa, Balochistan, "
    "Islamabad Capital Territory, Gilgit-Baltistan or Azad Kashmir), the country, your best latitude and longitude, "
    "and a confidence between 0 and 1. Do not guess a famous landmark unless you can actually see it.\n"
    "3. In 'clues', list the evidence you used. Answer in JSON only."
)


def backend():
    b = os.environ.get("PAKGEO_AI_VISION_BACKEND", "").lower()
    if b in ("ollama", "claude"):
        return b
    return "claude" if os.environ.get("ANTHROPIC_API_KEY") else "ollama"


def model_label():
    return f"local, {OLLAMA_MODEL}" if backend() == "ollama" else f"external, {MODEL}"


def ollama_ready(timeout=2.0):
    """True when the Ollama server is running and has the model."""
    try:
        import requests
        tags = requests.get(f"{OLLAMA_URL}/api/tags", timeout=timeout).json().get("models", [])
    except Exception:
        return False
    want = OLLAMA_MODEL if ":" in OLLAMA_MODEL else OLLAMA_MODEL + ":latest"
    return any(m.get("name") == want or m.get("model") == want for m in tags)


def ollama_exe():
    import shutil
    cands = [shutil.which("ollama"), os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Ollama", "ollama.exe")]
    return next((c for c in cands if c and os.path.isfile(c)), None)


def ensure_ollama(wait_s=15):
    """Starts the Ollama server in the background if it is installed but not running (the tray app normally does this
    at login). Returns True when the server answers with the model available."""
    if ollama_ready():
        return True
    exe = ollama_exe()
    if not exe:
        return False
    import subprocess
    import time
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)
    try:
        subprocess.Popen([exe, "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags)
    except OSError:
        return False
    t0 = time.time()
    while time.time() - t0 < wait_s:
        if ollama_ready():
            return True
        time.sleep(1)
    return False


def enabled():
    if os.environ.get("PAKGEO_AI_VISION") != "1":
        return False
    if backend() == "ollama":
        return ollama_ready()
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def locate(image_bgr):
    """Returns {"candidates": [{place, city, province, country, lat, lon, radius_km, confidence}], "clues": [...]}."""
    if backend() == "ollama":
        return locate_local(image_bgr)
    return locate_claude(image_bgr)


def ask_local(image_bgr):
    """The model's raw answer (signs, candidates with its own coordinates, clues)."""
    import requests
    h, w = image_bgr.shape[:2]
    s = min(1.0, OLLAMA_MAX_SIDE / max(h, w))
    img = cv2.resize(image_bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else image_bgr
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    body = {"model": OLLAMA_MODEL, "stream": False, "format": LOCAL_SCHEMA, "keep_alive": "10m",
            "options": {"temperature": 0, "num_ctx": 4096},
            "messages": [{"role": "user", "content": LOCAL_PROMPT,
                          "images": [base64.standard_b64encode(buf.tobytes()).decode("ascii")]}]}
    try:
        r = requests.post(f"{OLLAMA_URL}/api/chat", json=body, timeout=OLLAMA_TIMEOUT_S)
        r.raise_for_status()
    except Exception as exc:
        raise AIVisionUnavailableError(f"local model not reachable ({exc})") from exc
    try:
        return json.loads(r.json()["message"]["content"])
    except Exception as exc:
        raise AIVisionUnavailableError("the local model did not return valid JSON") from exc


def _city_point(city):
    from ..common.regions import city_location
    if not city:
        return None
    loc = city_location(city.split(",")[0].strip())
    if loc:
        return loc
    from ..common.pk_gazetteer_data import get_gazetteer
    hit = get_gazetteer().lookup(city, entity_type="CITY", top_k=1)
    if hit:
        e = hit[0][0] if isinstance(hit[0], tuple) else hit[0]
        return getattr(e, "lat", None), getattr(e, "lon", None)
    return None


def _province_point(prov):
    from ..common.pk_gazetteer_data import _PROVINCES
    from ..common.regions import canonical_province
    p = (canonical_province(prov) or "").lower()
    for name, lat, lon, _r in _PROVINCES:
        if name.lower() == p or (p and (p in name.lower() or name.lower() in p)):
            return lat, lon
    return None


def _is_area_name(place):
    from ..common.pk_gazetteer_data import get_gazetteer
    words = [w for w in place.replace(",", " ").split() if w.lower() not in ("city", "district", "capital", "territory")]
    for q in {place, " ".join(words)}:
        for e, s in get_gazetteer().lookup(q, top_k=1, fuzzy_threshold=0.92):
            if e.entity_type in ("CITY", "PROVINCE") and s >= 0.92:
                return True
    return False


def _famous_landmark(place):
    """The gazetteer's hand-checked landmarks (Faisal Mosque, Minar-e-Pakistan, Mazar-e-Quaid ...), matched on the whole
    name."""
    from rapidfuzz import fuzz
    from ..common.pk_gazetteer_data import get_gazetteer
    for e, _s in get_gazetteer().lookup(place, entity_type="LANDMARK", top_k=1, fuzzy_threshold=0.9):
        names = (e.canonical_name,) + tuple(getattr(e, "alt_names", ()) or ())
        if max(fuzz.ratio(place.lower(), n.lower()) for n in names) >= 90:
            return {"name": e.canonical_name, "lat": e.lat, "lon": e.lon, "radius_km": 0.3, "confidence": 0.95}
    return None


def ground(raw):
    """Turns the model's answer into located candidates. Each named place is searched in the offline OSM index with the
    same guards as a sign read by OCR (landmark_search.search), near the city the model named; the model's own
    coordinates only break ties. Without a match the candidate falls back to the city centre, then the province."""
    from ..common.geo import haversine_km
    from ..pipeline2 import landmark_search
    out = []
    for rank, c in enumerate((raw.get("candidates") or [])[:3]):
        country = (c.get("country") or "Pakistan").lower()
        if "pakistan" not in country and country not in ("pk", ""):
            continue
        # the model fills the 2nd and 3rd slots with bare city guesses ("Islamabad", "Lahore") even when it is sure
        # of the first; they count for less, and a bare-city alternative is dropped once a named place was found
        if rank and not (c.get("place") or "").strip() and any(o["level"] == "place" for o in out):
            continue
        conf = float(min(1.0, max(0.0, c.get("confidence") or 0.0))) * (1.0 if rank == 0 else ALT_FACTOR)
        city_pt = _city_point(c.get("city"))
        place = (c.get("place") or "").strip()
        hit = None
        if place and _is_area_name(place):
            place = ""                    # "Multan" / "Islamabad Capital Territory" is a city or province, not a building
        famous = _famous_landmark(place) if place else None
        if famous:
            hit = famous                  # "Faisal Mosque" is the curated landmark, not OSM's "Faisal Colony Mosque"
        elif place:
            ctx = [(c.get("city"), *city_pt)] if city_pt else []
            det = [{"text": place, "confidence": 0.95, "bbox": [0, 0, 100, 10]}]
            try:
                ms = landmark_search.search(det, context_cities=ctx)
            except Exception:
                ms = []
            if ms:
                # keep the search's own ranking (name match x place type x city context); distance to the named city
                # only chooses between places with the same name
                same = [m for m in ms if m["name"].lower() == ms[0]["name"].lower()]
                ref = city_pt or ((c["lat"], c["lon"]) if c.get("lat") is not None else None)
                if ref and len(same) > 1:
                    same.sort(key=lambda m: haversine_km(m["lat"], m["lon"], *ref))
                hit = same[0]
        if hit:
            out.append({"place": hit["name"], "city": c.get("city", ""), "province": c.get("province", ""),
                        "country": "Pakistan", "lat": hit["lat"], "lon": hit["lon"],
                        "radius_km": max(0.15, hit["radius_km"]), "level": "place",
                        "confidence": min(LOCAL_CONF_CAP["place"], conf * hit["confidence"]),
                        "model_place": place})
        elif city_pt:
            out.append({"place": place or c.get("city", ""), "city": c.get("city", ""),
                        "province": c.get("province", ""), "country": "Pakistan", "lat": city_pt[0],
                        "lon": city_pt[1], "radius_km": LOCAL_RADIUS_KM["city"], "level": "city",
                        "confidence": min(LOCAL_CONF_CAP["city"] if rank == 0 else ALT_CITY_CAP, conf),
                        "model_place": place})
        else:
            pp = _province_point(c.get("province"))
            if pp:
                out.append({"place": c.get("province", ""), "city": c.get("city", ""),
                            "province": c.get("province", ""), "country": "Pakistan", "lat": pp[0], "lon": pp[1],
                            "radius_km": LOCAL_RADIUS_KM["province"], "level": "province",
                            "confidence": min(LOCAL_CONF_CAP["province"], conf), "model_place": place})
    kept = []                     # the same spot named twice ("Attock City", then "Attock") counts once
    for c in out:
        if not any(haversine_km(c["lat"], c["lon"], k["lat"], k["lon"]) < 2.0 for k in kept):
            kept.append(c)
    return kept


def locate_local(image_bgr):
    # PAKGEO_AI_VISION_CACHE=<folder> keeps each raw answer (keyed by image and model) so tests can re-run the lookup
    # step without asking the model again
    cache_dir, raw = os.environ.get("PAKGEO_AI_VISION_CACHE"), None
    if cache_dir:
        import hashlib
        key = hashlib.sha1(image_bgr.tobytes() + OLLAMA_MODEL.encode()).hexdigest()[:20]
        cpath = os.path.join(cache_dir, key + ".json")
        if os.path.isfile(cpath):
            raw = json.load(open(cpath, encoding="utf-8"))
    if raw is None:
        raw = ask_local(image_bgr)
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            json.dump(raw, open(cpath, "w", encoding="utf-8"), ensure_ascii=False)
    clues = list(raw.get("clues") or [])
    if raw.get("signs"):
        clues.insert(0, "text read: " + " | ".join(str(s) for s in raw["signs"][:8]))
    return {"candidates": ground(raw), "clues": clues, "raw": raw}


def locate_claude(image_bgr):
    try:
        import anthropic
    except ImportError as exc:
        raise AIVisionUnavailableError("the anthropic package is not installed") from exc
    h, w = image_bgr.shape[:2]
    s = min(1.0, MAX_SIDE / max(h, w))
    img = cv2.resize(image_bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else image_bgr
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    data = base64.standard_b64encode(buf.tobytes()).decode("ascii")

    client = anthropic.Anthropic(timeout=TIMEOUT_S, max_retries=1)
    try:
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",                        # a policy decline is re-run on a fallback model in the same call
            output_config={"effort": "high", "format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}},
                {"type": "text", "text": PROMPT},
            ]}],
        )
    except anthropic.AuthenticationError as exc:
        raise AIVisionUnavailableError("the API key was rejected") from exc
    except anthropic.RateLimitError as exc:
        raise AIVisionUnavailableError("rate limited by the API, try again later") from exc
    except anthropic.APIConnectionError as exc:
        raise AIVisionUnavailableError("no connection to the Anthropic API") from exc
    except anthropic.APIStatusError as exc:
        raise AIVisionUnavailableError(f"API error {exc.status_code}: {exc.message}") from exc
    if response.stop_reason == "refusal":
        raise AIVisionUnavailableError("the model declined to analyse this image")
    text = next((b.text for b in response.content if b.type == "text"), None)
    if not text:
        raise AIVisionUnavailableError(f"no answer (stop reason {response.stop_reason})")
    return json.loads(text)
