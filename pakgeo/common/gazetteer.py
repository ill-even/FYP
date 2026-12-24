"""Generic fuzzy-matching gazetteer engine (Section 5, Step 4).

Loads a list of GazetteerEntry and answers lookup(text, entity_type, threshold).
Deliberately generic and data-agnostic: today it is loaded from a small built-in
Pakistan place table (pk_gazetteer_data.py); once the real GeoNames Pakistan dump
+ OSM Pakistan extract are available (see that module's docstring for why they
are NOT loaded here), load_geonames_tsv() below reads them without touching this file.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from rapidfuzz import fuzz, process

# Minimum length-ratio (shorter/longer) required between query and candidate name
# UNLESS the candidate appears as a whole word in the query. Without this, a
# short alt-name can score deceptively high just by being a letter-run embedded
# inside an unrelated longer word (e.g. rapidfuzz.WRatio scores "tal" very high
# against "hospital" purely because "hospital" ends in "...tal" -- not a real
# place-name match). Verified against real gazetteer data during development.
_MIN_LENGTH_RATIO = 0.6
MIN_TOKEN_SET = 80                 # rapidfuzz token_set_ratio between query and name (shared words must carry the match)
SHORT_QUERY = 5                    # queries shorter than this must match a name exactly


@dataclass
class GazetteerEntry:
    canonical_name: str
    entity_type: str          # 'CITY' | 'PROVINCE' | 'LANDMARK' | 'DISTRICT'
    lat: float
    lon: float
    radius_km: float
    importance: float          # 0-1, this entry's own reliability/prominence (the spec's "gazetteer_score")
    alt_names: tuple = field(default_factory=tuple)


def _normalize(text):
    text = unicodedata.normalize("NFKC", text)
    return " ".join(text.strip().lower().split())


_NON_LOCATING = {"pakistan", "pak", "islamic", "republic", "of", "the", "i", "e", "city", "new", "old"}


def _plausible_match(query_norm, name_norm):
    """Guards against short names matching only because they're an accidental
    letter-run inside a longer, unrelated word (see _MIN_LENGTH_RATIO above)."""
    if not [t for t in query_norm.split() if t not in _NON_LOCATING and not t.isdigit()]:
        return False  # "pakistan 2012" must not match the GeoNames alt name "Hyderabad i Pakistan"
    if query_norm == name_norm:
        return True
    if re.search(r"(?<!\w)" + re.escape(name_norm) + r"(?!\w)", query_norm):
        return True   # candidate appears as its own word/phrase within the query
    if re.search(r"(?<!\w)" + re.escape(query_norm) + r"(?!\w)", name_norm):
        return True   # query is a whole word/phrase within a longer candidate name
    shorter, longer = sorted([len(query_norm), len(name_norm)])
    return longer > 0 and shorter / longer >= _MIN_LENGTH_RATIO


class Gazetteer:
    def __init__(self, entries):
        self.entries = list(entries)
        self._by_type = {}
        self._search_names = []       # (normalized_name, entry_index)
        for i, e in enumerate(self.entries):
            self._by_type.setdefault(e.entity_type, []).append(i)
            for name in (e.canonical_name,) + tuple(e.alt_names):
                self._search_names.append((_normalize(name), i))

    def __len__(self):
        return len(self.entries)

    def lookup(self, text, entity_type=None, fuzzy_threshold=0.85, top_k=3):
        """Returns up to top_k (entry, score 0-1) pairs, best first, above threshold.
        entity_type=None searches every type; a string restricts to just that type."""
        query = _normalize(text)
        if not query:
            return []
        candidates = self._search_names
        if entity_type is not None:
            allowed = set(self._by_type.get(entity_type, []))
            candidates = [(n, i) for (n, i) in candidates if i in allowed]
        if not candidates:
            return []

        names = [n for n, _ in candidates]
        # WRatio handles partial/substring/word-order differences well, which matters
        # for noisy OCR output (e.g. "KARACHI CITY" vs gazetteer "Karachi").
        results = process.extract(query, names, scorer=fuzz.WRatio, limit=top_k * 4)

        seen_entries, out = set(), []
        for matched_name, score, idx in results:
            if score / 100.0 < fuzzy_threshold:
                continue
            if not _plausible_match(query, matched_name):
                continue
            if fuzz.token_set_ratio(query, matched_name) < MIN_TOKEN_SET:
                continue              # "Gulan Khan" must not match "Dera Ismail Khan" through the shared "khan"
            if len(query.replace(" ", "")) < SHORT_QUERY and query != _normalize(matched_name):
                continue              # a 3-letter OCR scrap like "ata" must not fuzzy-match "Tata" (Thatta)
            entry_idx = candidates[idx][1]
            if entry_idx in seen_entries:      # an entry can match via >1 alt name; keep the best only
                continue
            seen_entries.add(entry_idx)
            out.append((self.entries[entry_idx], score / 100.0))
            if len(out) >= top_k:
                break
        return out


def load_geonames_tsv(path, feature_classes=("P",), country_code="PK", min_population=0):
    """Reads the REAL GeoNames country-dump format (tab-separated, no header):
    geonameid, name, asciiname, alternatenames, latitude, longitude, feature class,
    feature code, country code, cc2, admin1 code, admin2 code, admin3 code,
    admin4 code, population, elevation, dem, timezone, modification date.
    Not runnable in this environment (geonames.org is outside the sandbox's network
    allowlist) -- ready for whoever downloads PK.zip from geonames.org/export/dump/."""
    entries = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 15:
                continue
            name, alt, lat, lon, fclass, fcode, cc, pop = (
                cols[1], cols[3], cols[4], cols[5], cols[6], cols[7], cols[8], cols[14])
            if cc != country_code or fclass not in feature_classes:
                continue
            population = int(pop) if pop.isdigit() else 0
            if population < min_population:
                continue
            entity_type = "PROVINCE" if fcode in ("ADM1",) else "CITY"
            importance = min(0.9, 0.4 + 0.1 * (population > 0) + (0.3 if population > 500000 else 0.0))
            entries.append(GazetteerEntry(
                canonical_name=name, entity_type=entity_type,
                lat=float(lat), lon=float(lon), radius_km=5.0 if entity_type == "CITY" else 100.0,
                importance=importance, alt_names=tuple(alt.split(",")) if alt else ()))
    return entries
