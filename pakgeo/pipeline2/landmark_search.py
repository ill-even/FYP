"""Resolves OCR'd sign text to named places from OpenStreetMap ("KARACHI EXPO CENTER" -> the venue,
not just "Karachi").

Sources:
  * offline: data/pk_osm_pois.parquet (173k named venues/shops/mosques/schools/roads/neighbourhoods,
    built by tools/build_osm_poi_index.py)
  * online (optional): Photon (photon.komoot.io), same OSM data, fresher, restricted to Pakistan

Matching rules, to keep "EXPO" from matching every "Expo Store":
  * a phrase needs at least one distinctive word (not a city name, not a generic word like "center",
    "road", "store");
  * names are compared with the city words removed, so "EXPO CENTER" matches "Lahore Expo Centre"
    and "Karachi Expo Center" equally -- and the city read elsewhere on the sign (or the chosen search
    area) breaks the tie;
  * shops/offices count less than venues and landmarks, and a phrase that matches many places gets
    proportionally less confidence each.
"""
from __future__ import annotations

import os
import re
import threading
from collections import defaultdict

from ..common.geo import haversine_km

PAKISTAN_BBOX = "60.5,23.5,77.5,37.2"
PHOTON_URL = "https://photon.komoot.io/api/"
USER_AGENT = "PAKGEO-GapX3/1.0 (final-year-project forensic geolocation)"
MIN_SCORE = 0.86
MINOR_KEYS = {"shop", "office", "craft"}   # place types a single-word sign may not match
NAME_COVERAGE_MIN = 0.5       # at least half of the place's own name words must be on the sign
CONTEXT_RADIUS_KM = 35.0
OUTSIDE_CONTEXT_FACTOR = 0.3
MAX_MATCHES_PER_PHRASE = 6
SINGLE_WORD_MIN_CONF = 0.9
SAME_PLACE_KM = 2.0

_SYNONYMS = {"centre": "center", "masjid": "mosque", "bazar": "bazaar", "rd": "road", "st": "street",
             "hosp": "hospital", "univ": "university", "intl": "international", "int'l": "international"}
GENERIC = {
    "center", "road", "street", "avenue", "chowk", "mosque", "school", "college", "hospital", "clinic", "market",
    "bazaar", "plaza", "mall", "hotel", "restaurant", "cafe", "store", "shop", "office", "house", "building",
    "tower", "park", "city", "town", "block", "phase", "sector", "colony", "society", "new", "old", "main",
    "the", "of", "and", "pvt", "ltd", "limited", "company", "co", "international", "national", "pakistan",
    "government", "govt", "public", "private", "station", "general", "traders", "trading", "enterprises",
    "events", "event", "booking", "visitor", "guide", "information", "welcome", "entry", "exit", "gate",
    "open", "closed", "sale", "offer", "no", "parking", "toilet", "way", "here", "kiosk", "kisk", "&",
    "boulevard", "lane", "drive", "highway", "expressway", "bypass", "link", "service", "east", "west", "north", "south",
    "police", "traffic", "stop", "danger", "caution", "slow", "speed", "limit", "school", "zone", "keep", "left", "right",
    "sports", "mobile", "photo", "studio", "medical", "store", "general", "electronics", "tailor", "bakery", "sweets",
    "getty", "images", "shutterstock", "alamy", "stock", "credit",
    "property", "properties", "estate", "real", "website", "web", "online", "www", "com", "pk", "net", "call",
    "contact", "best", "top", "your", "our", "for", "all", "free", "deal", "deals", "number", "one",
    "xinhua", "reuters", "afp", "epa", "anadolu", "istock", "dreamstime", "depositphotos", "123rf", "pixabay",
    "unsplash", "wikimedia", "commons", "flickr", "watermark", "copyright",
    # province names and their old spellings say which province, not which place ("SIND" matched a club)
    "sindh", "sind", "punjab", "panjab", "balochistan", "baluchistan", "khyber", "pakhtunkhwa", "kpk", "nwfp",
    "kashmir", "azad", "ajk", "gilgit", "baltistan", "islamabad", "capital", "territory",
}
SIGN_NOISE = {"campus", "branch", "pharmacy", "road", "near", "opposite", "opp"}   # say what a sign is, not where
PERSON_WORDS = {"khan", "shah", "ali", "muhammad", "mohammad", "mohd", "ahmed", "ahmad", "hussain", "husain", "hassan",
                "malik", "sheikh", "shaikh", "syed", "mirza", "chaudhry", "chaudhary", "butt", "baig", "qureshi", "siddiqui",
                "abbasi", "khattak", "jan", "din", "ullah", "rehman", "rahman"}
COMMON_WORD_PLACES = 20       # a word in this many place names does not identify one place unless the whole name matches
PHOTO_CREDIT = re.compile(r"^[^\d]*\(?\b(19|20)\d\d\b\)?\s*$|©")      # 'IMRAN SHAH (2016)': a watermark, not a sign
_MAJOR = {"amenity", "tourism", "historic", "leisure", "railway", "aeroway", "public_transport", "landuse",
          "natural", "place", "waterway", "healthcare"}
_MINOR_AMENITY = {"restaurant", "cafe", "fast_food", "fuel", "atm", "pharmacy", "bank", "parking", "toilets"}

# Institutions known by their initials. A sign that says only "UIT" can never match "Usman Institute of Technology" word
# by word (online it went to Amritsar, offline to nothing), so an upper-case acronym on a sign adds the institution's
# campuses directly. Only acronyms that name one institution are listed ("FAST" alone is 310 fast-food places; "KU", "PU",
# "UET" are too short or have too many campuses). Names and coordinates are copied from the offline OSM index; with
# several campuses, the usual city-context rule below decides between them.
ACRONYMS = {
    "UIT": [("Usman Institute of Technology", 24.927797, 67.108741)],
    "NED": [("NED University of Engineering and Technology", 24.932759, 67.110210),
            ("NED University (City Campus)", 24.853527, 67.014823)],
    "NUST": [("National University of Sciences and Technology (NUST)", 33.644396, 72.990574)],
    "LUMS": [("Lahore University of Management Sciences", 31.470110, 74.411361)],
    "IBA": [("Institute of Business Administration Karachi Main Campus", 24.940637, 67.114355),
            ("Institute of Business Administration, City Campus", 24.867047, 67.025660),
            ("Institute of Business Administration Sukkur", 26.843737, 68.108471)],
    "NUCES": [("FAST National University of Computer and Emerging Sciences, Karachi", 24.856945, 67.264764),
              ("FAST National University of Computer and Emerging Sciences, Islamabad", 33.656531, 73.016397)],
    "SSUET": [("Sir Syed University of Engineering and Technology", 24.915408, 67.092451)],
    "DUHS": [("Dow University of Health Sciences", 24.857933, 67.011132)],
    "KEMU": [("King Edward Medical University", 31.570638, 74.313997)],
    "LUMHS": [("Liaquat University of Medical & Health Sciences", 25.432775, 68.269815)],
    "GCU": [("Government College University, Lahore", 31.573097, 74.307796),
            ("Government College University Faisalabad", 31.415187, 73.068350)],
}
ACRONYM_SCORE = 0.95          # the sign shows only the initials: slightly less certain than the whole name


def _acronym_matches(phrase):
    out = []
    for word in dict.fromkeys(re.findall(r"\b[A-Z]{3,6}\b", phrase)):
        for name, lat, lon in ACRONYMS.get(word, ()):
            out.append({"name": name, "key": "amenity", "value": "university", "lat": lat, "lon": lon,
                        "score": ACRONYM_SCORE, "source": f"OpenStreetMap (offline, acronym '{word}')"})
    return out


_index = None
_index_lock = threading.Lock()


def _norm_tokens(text):
    text = re.sub(r"[^\w\s&']", " ", (text or "").lower())
    return [_SYNONYMS.get(t, t) for t in text.split() if t]


def _city_words():
    from ..common.pk_gazetteer_data import get_gazetteer
    words = set()
    for e in get_gazetteer().entries:
        if e.entity_type in ("CITY", "PROVINCE"):
            words.update(_norm_tokens(e.canonical_name))
    return words - {"city", "town", "center", "new", "old", "the", "of"}   # place-type words stay in the name


# Offline place tables searched together: OpenStreetMap, plus Overture Maps Places when built
# (tools/build_overture_places.py: Meta, Microsoft and other sources, many shops, schools and clinics OSM lacks)
PLACE_TABLES = (("pk_osm_pois.parquet", "OpenStreetMap (offline)"),
                ("pk_overture_places.parquet", "Overture Maps (offline)"))
_COLS = ["name", "name_local", "name_ur", "key", "value", "lat", "lon"]


class _Index:
    def __init__(self, paths):
        import pandas as pd
        frames = []
        for path, label in paths:
            df = pd.read_parquet(path)
            df = df[[c for c in _COLS if c in df.columns]].copy()
            df["source"] = label
            frames.append(df)
        self.rows = pd.concat(frames, ignore_index=True).to_dict("records")
        self.city_words = _city_words()
        self.by_token = defaultdict(list)
        self.core, self.distinct = [], []
        for i, r in enumerate(self.rows):
            names = {n for n in (r["name"], r.get("name_local")) if isinstance(n, str)}
            cores, distinct = set(), []
            for n in names:
                toks = [t for t in _norm_tokens(n) if t not in self.city_words]
                cores.add(" ".join(toks))
                d = frozenset(_distinctive(toks, self.city_words))
                distinct.append(d)
                for t in d:
                    self.by_token[t].append(i)
            self.core.append(cores)
            self.distinct.append(distinct)
        # one-word names of towns, villages, neighbourhoods and stations (OSM place, railway, public_transport, aeroway):
        # a sign showing only such a name is valid
        self.place_words = {c for r, cs in zip(self.rows, self.core)
                            if r["key"] in ("place", "railway", "public_transport", "aeroway") for c in cs if " " not in c}


def _get_index(data_dir=None):
    global _index
    with _index_lock:
        if _index is None:
            here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            for d in filter(None, (data_dir, os.environ.get("PAKGEO_DATA_DIR"), os.path.join(here, "data"))):
                paths = [(os.path.join(d, f), label) for f, label in PLACE_TABLES if os.path.isfile(os.path.join(d, f))]
                if paths and paths[0][0].endswith("pk_osm_pois.parquet"):
                    _index = _Index(paths)
                    break
            else:
                _index = False
    return _index or None


def build_phrases(detections):
    """Each OCR detection, plus detections on the same text line joined left-to-right (signs often come
    back as fragments). Returns [(phrase, confidence)]."""
    out = {}
    for d in detections:
        out.setdefault(d["text"].strip(), d["confidence"])
    lines = []
    for d in sorted(detections, key=lambda d: (d["bbox"][1] + d["bbox"][3]) / 2):
        cy, hgt = (d["bbox"][1] + d["bbox"][3]) / 2, max(1.0, d["bbox"][3] - d["bbox"][1])
        for line in lines:
            if abs(line["cy"] - cy) < 0.5 * max(hgt, line["h"]):
                line["dets"].append(d)
                break
        else:
            lines.append({"cy": cy, "h": hgt, "dets": [d]})
    for line in lines:
        if len(line["dets"]) > 1:
            dets = sorted(line["dets"], key=lambda d: d["bbox"][0])
            phrase = " ".join(d["text"].strip() for d in dets)
            out.setdefault(phrase, min(d["confidence"] for d in dets))
    # a sign set on two lines ("USMAN INSTITUTE OF" over "TECHNOLOGY"): a detection directly below another, overlapping it
    # horizontally and close underneath, is also read as one phrase with it
    for a in detections:
        for b in detections:
            if a is b:
                continue
            ha, hb = a["bbox"][3] - a["bbox"][1], b["bbox"][3] - b["bbox"][1]
            gap = b["bbox"][1] - a["bbox"][3]
            overlap = min(a["bbox"][2], b["bbox"][2]) - max(a["bbox"][0], b["bbox"][0])
            narrow = min(a["bbox"][2] - a["bbox"][0], b["bbox"][2] - b["bbox"][0])
            if -0.3 * ha <= gap <= 1.2 * max(ha, hb) and narrow > 0 and overlap >= 0.3 * narrow \
                    and 0.4 <= hb / max(1.0, ha) <= 2.5:
                out.setdefault(f"{a['text'].strip()} {b['text'].strip()}", min(a["confidence"], b["confidence"]))
            # side by side on rows that overlap but are not level ("USMANINSTITUTEOF" then "TECHNOLOGY", lower and right)
            xgap = b["bbox"][0] - a["bbox"][2]
            vover = min(a["bbox"][3], b["bbox"][3]) - max(a["bbox"][1], b["bbox"][1])
            if -0.5 * max(ha, hb) <= xgap <= 1.5 * max(ha, hb) and vover >= 0.4 * min(ha, hb) \
                    and a["bbox"][0] < b["bbox"][0]:
                out.setdefault(f"{a['text'].strip()} {b['text'].strip()}", min(a["confidence"], b["confidence"]))
    return [(p, c) for p, c in out.items() if p and not AFFILIATION.match(p)]


# 'Affiliated with NED University ...' on the UIT sign names another institution, not the place in the photo
AFFILIATION = re.compile(r"^\s*(affiliated\s+(with|to)|a\s+project\s+of|powered\s+by|sponsored\s+by|in\s+collaboration\s+with|"
                         r"recogni[sz]ed\s+by|approved\s+by|managed\s+by|member\s+of|an?\s+initiative\s+of)\b", re.I)


def _segment(word, vocab, max_parts=6):
    """'USMANINSTITUTEOF' (OCR dropped the spaces) -> 'USMAN INSTITUTE OF', using the place-name vocabulary; None when
    the word cannot be split into known words."""
    w = word.lower()
    n = len(w)
    best = [None] * (n + 1)
    best[0] = []
    for i in range(1, n + 1):
        for j in range(max(0, i - 20), i):
            if best[j] is not None and w[j:i] in vocab and (len(w[j:i]) >= 3 or w[j:i] in ("of", "&")):
                cand = best[j] + [word[j:i]]
                if best[i] is None or len(cand) < len(best[i]):
                    best[i] = cand
    parts = best[n]
    return " ".join(parts) if parts and 2 <= len(parts) <= max_parts else None


def _split_runs(detections, idx):
    """Detections whose text is one long run of letters get their spaces back (see _segment)."""
    if not idx:
        return detections
    if getattr(idx, "vocab", None) is None:
        idx.vocab = set(idx.by_token) | GENERIC | idx.city_words | {"of", "and", "the"}
    out = []
    for d in detections:
        t = d["text"].strip()
        if len(t) >= 10 and t.isalpha() and " " not in t:
            seg = _segment(t, idx.vocab)
            if seg:
                d = {**d, "text": seg}
        out.append(d)
    return out


def _distinctive(tokens, city_words):
    # tokens with digits ("2012", OCR junk like "stan2012") never identify a place
    return [t for t in tokens if t not in GENERIC and t not in city_words and len(t) >= 3
            and not any(ch.isdigit() for ch in t)]


TYPE_WORDS = {"center", "mosque", "school", "college", "university", "hospital", "clinic", "market", "bazaar", "plaza",
              "mall", "hotel", "restaurant", "cafe", "store", "shop", "office", "park", "stadium", "station", "tower",
              "city", "town", "museum", "road", "street", "chowk", "colony", "society", "bank", "church", "temple"}


def _type_clash(phrase_tokens, name_tokens):
    """'EXPO CENTER' on a sign is not the clothes shop 'Expo City'."""
    a, b = TYPE_WORDS.intersection(phrase_tokens), TYPE_WORDS.intersection(name_tokens)
    return bool(a and b and not a & b)


def _covered(name_distinct, phrase_tokens):
    """Every distinctive word of the place name must appear (fuzzily) in the sign text: 'The Skin Expo'
    needs 'skin' on the sign, 'Karachi Expo Center' only needs 'expo'."""
    from rapidfuzz import fuzz
    return all(any(t == p or fuzz.ratio(t, p) >= 85 for p in phrase_tokens) for t in name_distinct)


def _name_coverage(name, phrase_tokens):
    """Share of the place's own (non-generic) name words that appear on the sign. token_set_ratio scores 100 when
    the sign and the name share a single word, so 'ATTA SPORTS' on a shop sign matched the village 'Goth Atta
    Muhammad Khan Jamali' (its core was only 'atta' once the town names were removed)."""
    from rapidfuzz import fuzz
    words = [t for t in _norm_tokens(name) if len(t) >= 3 and t not in GENERIC]
    if not words:
        return 1.0
    return sum(any(t == p or fuzz.ratio(t, p) >= 85 for p in phrase_tokens) for t in words) / len(words)


def _sign_supports(name, phrase_tokens, city_words):
    """Guards added after testing on independent photos, where most wrong answers were one word of a longer text landing
    on a place. Most of the words on the sign must belong to the place's name ('GIDAN COMPOSER CENTER' is not the hamlet
    Gidan), garbled words count against it ('JOOBL156U-GUG' is not the village Gug), and a place named after a person
    needs that person's whole name ('IMRAN SHAH' is not the 'Imran Khan' stand)."""
    from rapidfuzz import fuzz
    name_tokens = _norm_tokens(name)
    on_name = lambda t: any(t == n or fuzz.ratio(t, n) >= 85 for n in name_tokens)
    # a person word that is also a small town's name ('Shah') still counts as part of the sign: 'IMRAN SHAH' is a name,
    # not a shop called 'Imran' (Overture lists many such one-word shop names)
    words = [t for t in phrase_tokens if len(t) >= 3 and not t.isdigit() and t not in GENERIC and t not in SIGN_NOISE
             and (t not in city_words or t in PERSON_WORDS)]
    if words and sum(on_name(t) for t in words) / len(words) <= 0.5:
        return False
    on_sign = lambda t: any(t == p or fuzz.ratio(t, p) >= 85 for p in phrase_tokens)
    person = [t for t in name_tokens if t in PERSON_WORDS]
    others = [t for t in name_tokens if t not in PERSON_WORDS and t not in GENERIC and len(t) >= 3]
    return not (person and len(others) <= 1 and not all(on_sign(t) for t in person))


_REGION_WORDS = {"sindh", "sind", "punjab", "balochistan", "baluchistan", "kashmir", "gilgit", "baltistan", "islamabad",
                 "khyber", "pakhtunkhwa", "kpk"}


def _names_other_city(name, phrase_tokens, city_words):
    """True when the place's name contains a city or province the sign does not show."""
    places = [t for t in _norm_tokens(name) if (t in city_words or t in _REGION_WORDS) and len(t) >= 4]
    return bool(places) and not any(t in phrase_tokens for t in places)


def _cities_in(tokens):
    from ..common.regions import city_location
    out = []
    for t in dict.fromkeys(tokens):
        if len(t) >= 4 and t not in _REGION_WORDS and t not in PERSON_WORDS:
            loc = city_location(t)
            if loc:
                out.append((t.title(), *loc))
    return out


def _score(phrase_core, cores):
    from rapidfuzz import fuzz
    return max((fuzz.token_set_ratio(phrase_core, c) / 100.0 for c in cores if c), default=0.0)


def _kind_weight(key, value):
    if key == "amenity" and value in _MINOR_AMENITY:
        return 0.5
    if key == "building" and value in ("yes", "house", "residential", "apartments"):
        return 0.5                                # a named but otherwise untyped building
    if key in _MAJOR or key == "building":
        return 1.0
    if key == "highway":
        return 0.6
    return 0.45                                   # shop / office / craft


def _radius(key, value):
    if key == "place":
        return 2.0 if value in ("suburb", "neighbourhood", "quarter", "locality") else 6.0
    if key in ("highway", "waterway"):
        return 1.5
    if key in ("landuse", "natural"):
        return 1.0
    return 0.3


def _photon(phrase, context_city):
    import requests
    q = phrase if not context_city or context_city.lower() in phrase.lower() else f"{phrase} {context_city}"
    r = requests.get(PHOTON_URL, params={"q": q, "bbox": PAKISTAN_BBOX, "limit": 8, "lang": "en"},
                     headers={"User-Agent": USER_AGENT}, timeout=10)
    r.raise_for_status()
    out = []
    for f in r.json().get("features", []):
        p = f.get("properties", {})
        lon, lat = f["geometry"]["coordinates"]
        # the bbox is a rectangle that also covers parts of India, Afghanistan and Iran ("UIT" -> Amritsar)
        if p.get("countrycode", "PK").upper() != "PK":
            continue
        if p.get("name"):
            out.append({"name": p["name"], "key": p.get("osm_key", ""), "value": p.get("osm_value", ""),
                        "lat": lat, "lon": lon, "source": "OpenStreetMap (online)"})
    return out



# ---------------------------------------------------------------- store chains seen together
# One chain sign ('Carrefour', 'Khaadi') never says where a photo is: the chain has many branches, so the lookup above
# rejects it. Two or three chains on the same photo do: few places have a branch of each within a few hundred metres
# (a mall, a market street). Branches come from the same offline tables (OSM + Overture). The place is then named after
# the mall or market the branches are in, when the tables know it.
CHAIN_MIN_BRANCHES = 3        # a name with this many entries is treated as a chain
CHAIN_RADIUS_KM = 0.35        # branches of different chains this close count as one place
CHAIN_FUZZ = 85               # OCR misreads of a chain name ('wghaadi' for the Khaadi logo)
CHAIN_SCORE = {2: 0.6, 3: 0.8}    # 2 chains, 3 or more chains, before ambiguity
CHAIN_MAX_PLACES = 6
CHAIN_MAX_TIES = 6           # more places than this with the same chains: no answer
_CHAIN_TAIL = {"pakistan", "market", "store", "stores", "outlet", "official", "pvt", "ltd", "branch", "express",
               "super", "hyper", "supermarket", "hypermarket", "mart", "flagship", "the"}
_VENUE_WORDS = ("mall", "centre", "center", "plaza", "market", "bazaar", "arcade", "galleria", "emporium")


def _chain_key(name, city_words):
    head = re.split(r"\s[-|–]\s|,|\(", name, 1)[0]
    toks = [t for t in _norm_tokens(head) if t not in city_words]
    while toks and toks[-1] in _CHAIN_TAIL:
        toks.pop()
    while toks and toks[0] in ("maf", "the"):
        toks.pop(0)
    if not toks or all(t in GENERIC or t in SIGN_NOISE or t in PERSON_WORDS for t in toks):
        return None
    key = " ".join(toks)
    return key if len(key.replace(" ", "")) >= 4 else None


def _chains(idx):
    if getattr(idx, "chains", None) is None:
        by = defaultdict(list)
        for i, r in enumerate(idx.rows):
            if r["key"] in ("place", "highway", "railway", "waterway", "natural", "landuse", "boundary"):
                continue
            k = _chain_key(r["name"], idx.city_words) if isinstance(r["name"], str) else None
            if k:
                by[k].append(i)
        chains = {k: list(v) for k, v in by.items() if len(v) >= CHAIN_MIN_BRANCHES}
        for k, rows in by.items():                # 'Sapphire DMC' (Dolmen Mall Clifton) is a Sapphire branch
            toks = k.split()
            if len(toks) == 2 and toks[0] in chains and k not in chains:
                chains[toks[0]].extend(rows)
        idx.chains = chains
    return idx.chains


def _match_chain(text, chains, city_words):
    from rapidfuzz import fuzz, process
    toks = [t for t in _norm_tokens(text) if t not in city_words]
    while toks and toks[-1] in _CHAIN_TAIL:
        toks.pop()
    t = " ".join(toks)
    if len(t.replace(" ", "")) < 4:
        return None
    if t in chains:
        return t
    tries = [t] + ([t[1:], t[2:]] if " " not in t and len(t) >= 7 else [])   # a logo letter read as junk
    for q in tries:
        hit = process.extractOne(q, chains.keys(), scorer=fuzz.ratio, score_cutoff=CHAIN_FUZZ)
        if hit and abs(len(hit[0]) - len(q)) <= 2:
            return hit[0]
    return None


def _venue_name(lat, lon, idx):
    """The mall or market around a point: an OSM/Overture mall entry, or the venue most shops name ('Khaadi - Dolmen
    Mall Clifton')."""
    best, counts = None, defaultdict(int)
    for r in idx.rows:
        if abs(r["lat"] - lat) > 0.005 or abs(r["lon"] - lon) > 0.005 or not isinstance(r["name"], str):
            continue
        d = haversine_km(lat, lon, r["lat"], r["lon"])
        if d > CHAIN_RADIUS_KM:
            continue
        if r.get("value") == "mall" and (best is None or d < best[0]):
            best = (d, r["name"])
        parts = re.split(r"\s[-|–]\s|,", r["name"])
        for part in parts[1:]:
            part = part.strip()
            if any(w in part.lower() for w in _VENUE_WORDS):
                counts[part] += 1
    if counts:
        top, n = max(counts.items(), key=lambda kv: kv[1])
        if n >= 2:
            return top
    return best[1] if best else None


def chain_colocation(detections, idx, area=None):
    """Places where branches of two or more of the chains on the signs stand together."""
    if not idx:
        return []
    chains = _chains(idx)
    seen = {}
    for phrase, conf in build_phrases(detections):
        k = _match_chain(phrase, chains, idx.city_words)
        if k and conf > seen.get(k, 0):
            seen[k] = conf
    if len(seen) < 2:
        return []
    pts = {k: [(idx.rows[i]["lat"], idx.rows[i]["lon"]) for i in chains[k]] for k in seen}
    clusters = []
    for k0 in sorted(pts, key=lambda k: len(pts[k])):          # start from the rarest chain's branches
        for p in pts[k0]:
            members = {k0: p}
            for k, ps in pts.items():
                if k == k0:
                    continue
                near = min(ps, key=lambda q: haversine_km(p[0], p[1], q[0], q[1]))
                if haversine_km(p[0], p[1], near[0], near[1]) <= CHAIN_RADIUS_KM:
                    members[k] = near
            if len(members) >= 2:
                lat = sum(q[0] for q in members.values()) / len(members)
                lon = sum(q[1] for q in members.values()) / len(members)
                clusters.append((len(members), lat, lon, tuple(sorted(members))))
    if not clusters:
        return []
    top = max(c[0] for c in clusters)
    places = []
    for c in sorted(clusters, key=lambda c: -c[0]):
        if c[0] < top:
            break
        if not any(haversine_km(c[1], c[2], q[1], q[2]) < 1.0 for q in places):
            places.append(c)
    if area:
        from ..common.regions import in_area
        places = [c for c in places if in_area(c[1], c[2], area)]
    if len(places) > CHAIN_MAX_TIES:
        return []                                 # 'BANK' + 'PETROL PUMP' stand together everywhere: says nothing
    det_conf = sum(seen[k] for k in places[0][3]) / len(places[0][3]) if places else 0
    out = []
    for n_brands, lat, lon, brands in places[:CHAIN_MAX_PLACES]:
        venue = _venue_name(lat, lon, idx)
        label = " + ".join(b.title() for b in brands)
        conf = det_conf * CHAIN_SCORE[min(n_brands, 3)] / (len(places) ** 0.5)
        out.append({"name": venue or f"{label} branches", "key": "shop", "value": "mall", "lat": lat, "lon": lon,
                    "score": 1.0, "source": "store chains seen together (OSM + Overture, offline)",
                    "radius_km": 0.3, "confidence": min(1.0, conf), "phrase": label, "in_context": False})
    return out


PROMINENCE_KM = 0.3


def _prominence_shares(found, idx):
    """Several places share the sign's name and nothing on the photo says which: weight each by how many map rows
    within PROMINENCE_KM carry that name too (shops listed as '... - Millennium Mall', the cinema inside it). A big,
    well-known venue has many; a namesake elsewhere has one. Equal counts give the old even split (1/n each).
    User's night photo of Millennium Mall, Karachi: OSM + Overture hold 'Millennium Mall' in Karachi (11 rows nearby),
    Murree and Quetta (1 each)."""
    import numpy as np
    from rapidfuzz import fuzz
    if not hasattr(idx, "_lat_arr"):
        idx._lat_arr = np.array([r["lat"] for r in idx.rows], dtype=np.float64)
        idx._lon_arr = np.array([r["lon"] for r in idx.rows], dtype=np.float64)
    counts = []
    for m in found:
        dlat = (idx._lat_arr - m["lat"]) * 111.0
        dlon = (idx._lon_arr - m["lon"]) * 111.0 * np.cos(np.radians(m["lat"]))
        near = np.nonzero(dlat * dlat + dlon * dlon <= PROMINENCE_KM ** 2)[0]
        key = m["name"].lower()
        counts.append(sum(1 for i in near if fuzz.partial_ratio(key, str(idx.rows[i]["name"]).lower()) >= 85) or 1)
    tot = float(sum(counts))
    return [c / tot for c in counts]


def search(detections, context_cities=(), area=None, online=False, data_dir=None):
    """detections: OCR output [{text, confidence, bbox}]. context_cities: [(name, lat, lon)] read elsewhere
    in the image. area: normalised search area (pakgeo.common.regions). Returns matches, best first:
    [{name, key, value, lat, lon, radius_km, score, confidence, phrase, source, in_context}]."""
    idx = _get_index(data_dir)
    city_words = idx.city_words if idx else _city_words()
    contexts = list(context_cities)
    if area and area.get("lat") is not None:
        contexts.append((area["city"], area["lat"], area["lon"]))
    matches = {}
    detections = _split_runs(detections, idx)
    for phrase, det_conf in build_phrases(detections):
        toks = _norm_tokens(phrase)
        dist = _distinctive(toks, city_words)
        acro = _acronym_matches(phrase)
        if not acro:
            if not dist:
                continue
            if len(toks) == 1 and (det_conf < SINGLE_WORD_MIN_CONF or len(toks[0]) < 4):
                continue                          # a lone low-confidence word is usually an OCR misread
            if PHOTO_CREDIT.search(phrase):
                continue
        core = " ".join(t for t in toks if t not in city_words)
        rarest = min((len(idx.by_token.get(t, ())) for t in dist if idx.by_token.get(t)), default=0) if idx else 0
        found = list(acro)
        if idx and len(toks) == 1 and rarest >= COMMON_WORD_PLACES and toks[0] not in idx.place_words:
            dist = []                     # one common word ('EDUCATION', 'ACADEMY') never names a single place; a
                                          # town's own name ('SIHALA') still does
        if idx and dist:
            cand = set()
            for t in dist:
                cand.update(idx.by_token.get(t, ()))
            for i in cand:
                if not any(d and _covered(d, toks) for d in idx.distinct[i]):
                    continue
                if all(_type_clash(toks, c.split()) for c in idx.core[i]):
                    continue
                if _name_coverage(idx.rows[i]["name"], toks) < NAME_COVERAGE_MIN:
                    continue
                if len(toks) == 1 and idx.rows[i]["key"] in MINOR_KEYS:
                    continue              # one word ("AMMAD", "XINHUA") is too common to identify a shop or office
                if not _sign_supports(idx.rows[i]["name"], toks, city_words):
                    continue
                if rarest >= COMMON_WORD_PLACES and not contexts and core not in idx.core[i]:
                    continue              # 'TUITION' or 'Cambridge' alone: only the whole name, or a city on the sign, identifies it
                if rarest >= COMMON_WORD_PLACES and _names_other_city(idx.rows[i]["name"], toks, city_words):
                    continue              # 'SCHOOL SYSTEM' is not 'Sialkot School System' (the city is dropped from the
                                          # name before comparing, so the rest matched exactly; Overture has many such names)
                s = _score(core, idx.core[i])
                if s >= MIN_SCORE:
                    r = idx.rows[i]
                    found.append({**{k: r[k] for k in ("name", "key", "value", "lat", "lon")}, "score": s,
                                  "source": r.get("source", "OpenStreetMap (offline)")})
        if online:
            try:
                for r in _photon(phrase, contexts[0][0] if contexts else None):
                    rtoks = [t for t in _norm_tokens(r["name"]) if t not in city_words]
                    rd = _distinctive(rtoks, city_words)
                    if not rd or not _covered(rd, toks) or _type_clash(toks, rtoks):
                        continue
                    if _name_coverage(r["name"], toks) < NAME_COVERAGE_MIN or not _sign_supports(r["name"], toks, city_words):
                        continue
                    s = _score(core, {" ".join(rtoks)})
                    if s >= MIN_SCORE:
                        found.append({**r, "score": s})
            except Exception:
                pass
        # same place from both sources / several OSM objects -> one match
        uniq = {}
        for m in found:
            k = (m["name"].lower(), round(m["lat"], 2), round(m["lon"], 2))
            if k not in uniq or m["score"] > uniq[k]["score"]:
                uniq[k] = m
        found = sorted(uniq.values(), key=lambda m: -(m["score"] * _kind_weight(m["key"], m["value"])))
        if area:
            from ..common.regions import in_area
            found = [m for m in found if in_area(m["lat"], m["lon"], area)]
        places = []                               # one venue mapped as several OSM objects counts once
        for m in found:
            if not any(haversine_km(m["lat"], m["lon"], p["lat"], p["lon"]) < SAME_PLACE_KM for p in places):
                places.append(m)
        found = places[:MAX_MATCHES_PER_PHRASE]
        # a city named on the same sign ('KARACHI EXPO CENTER') is context for that sign, like a city read elsewhere
        ctx_here = contexts + _cities_in(toks)
        for m in found:
            m["_near"] = [c for c in ctx_here if haversine_km(m["lat"], m["lon"], c[1], c[2]) <= CONTEXT_RADIUS_KM]
        # ambiguity: if the sign names a city, only same-name places in that city compete
        n = max(1, sum(bool(m["_near"]) for m in found)) if any(m["_near"] for m in found) else len(found)
        share = _prominence_shares(found, idx) if (idx and n > 1 and not any(m["_near"] for m in found)) else None
        for j, m in enumerate(found):
            near = m.pop("_near")
            ctx = 1.0 if near or not ctx_here else OUTSIDE_CONTEXT_FACTOR
            split = share[j] ** 0.5 if share else 1 / (n ** 0.5)
            conf = det_conf * m["score"] * _kind_weight(m["key"], m["value"]) * ctx * split
            key = (m["name"].lower(), round(m["lat"], 3), round(m["lon"], 3))
            if key not in matches or conf > matches[key]["confidence"]:
                matches[key] = {**m, "radius_km": _radius(m["key"], m["value"]), "confidence": min(1.0, conf),
                                "phrase": phrase, "in_context": bool(near)}
    for m in chain_colocation(detections, idx, area):
        key = (m["name"].lower(), round(m["lat"], 3), round(m["lon"], 3))
        if key not in matches or m["confidence"] > matches[key]["confidence"]:
            matches[key] = m
    return sorted(matches.values(), key=lambda m: -m["confidence"])
