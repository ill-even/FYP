"""Pakistan phone/postal number handling (Section 5, Step 5).

Sourced and cross-checked against Wikipedia's "Telephone numbers in Pakistan" /
"List of dialling codes in Pakistan" plus two independent city-code listings
(agreement across all three was required before a code was included here).

IMPORTANT CORRECTION TO THE ARCHITECTURE DOC: the spec's example
("PTL phone prefix map: 021 -> Karachi, 042 -> Lahore, 051 -> Islamabad") is
only true for LANDLINE numbers. Pakistani MOBILE numbers (03XX-XXXXXXX) are
allocated by CARRIER nationwide, not by city -- e.g. every Jazz/Mobilink
subscriber in the country can have a 0300 number regardless of where they
live. Geo-inferring a location from a mobile prefix would be actively wrong,
so this module only resolves LANDLINE numbers and explicitly tags mobile
numbers as non-geographic.

POSTAL CODES: Pakistan's postal codes are a real 5-digit system, but the
web sources found for the digit-range-to-region mapping were low-quality and
contradicted each other (no single Pakistan Post authoritative table was
found that matches this project's network access). Rather than ship a guess
that could misattribute a location with false confidence, postal codes are
DETECTED (for entity classification) but NOT geo-resolved here. Wire in a
verified Pakistan Post code table if one is sourced later.
"""
from __future__ import annotations

import re

# (area_code_without_leading_zero, city) -- confirmed by >=2 independent sources.
LANDLINE_AREA_CODES = {
    "21": "Karachi", "22": "Hyderabad", "40": "Sahiwal", "41": "Faisalabad",
    "42": "Lahore", "44": "Okara", "46": "Toba Tek Singh", "47": "Jhang",
    "48": "Sargodha", "49": "Kasur", "51": "Islamabad/Rawalpindi", "52": "Sialkot",
    "53": "Gujrat", "55": "Gujranwala", "56": "Sheikhupura", "61": "Multan",
    "62": "Bahawalpur", "64": "Dera Ghazi Khan", "66": "Muzaffargarh",
    "68": "Rahim Yar Khan", "71": "Sukkur", "74": "Larkana", "81": "Quetta",
    "91": "Peshawar", "937": "Mardan", "943": "Chitral", "233": "Mirpur Khas",
    "244": "Nawabshah", "457": "Pakpattan",
}
# Longest codes first, so a 3-digit code isn't shadowed by a false 2-digit prefix match.
_SORTED_CODES = sorted(LANDLINE_AREA_CODES, key=len, reverse=True)

_MOBILE_RE = re.compile(r"(?:\+?92[\s-]?|0)3\d{2}[\s-]?\d{7}\b")
_DIGIT_RUN_RE = re.compile(r"(?:\+?92[\s-]?|0)?\d[\d\s-]{6,12}\d")
_POSTAL_CODE_RE = re.compile(r"(?<!\d)\d{5}(?!\d)")


def _clean_digits(raw):
    d = re.sub(r"[\s-]", "", raw)
    if d.startswith("0092"):
        d = d[4:]
    elif d.startswith("+92"):
        d = d[3:]
    elif d.startswith("92") and len(d) > 10:
        d = d[2:]
    if d.startswith("0"):
        d = d[1:]
    return d


def find_phone_numbers(text):
    """Returns a list of {raw, digits, kind: 'MOBILE'|'LANDLINE'|'UNRECOGNIZED',
    area_code, city} for every phone-number-shaped substring in `text`."""
    out = []
    for m in _MOBILE_RE.finditer(text):
        out.append({"raw": m.group(0), "digits": _clean_digits(m.group(0)), "kind": "MOBILE",
                    "area_code": None, "city": None})

    consumed = [m.span() for m in _MOBILE_RE.finditer(text)]

    def overlaps_mobile(span):
        return any(a <= span[0] < b or a < span[1] <= b for a, b in consumed)

    for m in _DIGIT_RUN_RE.finditer(text):
        if overlaps_mobile(m.span()):
            continue
        digits = _clean_digits(m.group(0))
        if not (7 <= len(digits) <= 11):
            continue
        matched_code = next((c for c in _SORTED_CODES if digits.startswith(c)), None)
        if matched_code and 6 <= len(digits) - len(matched_code) <= 8:
            out.append({"raw": m.group(0), "digits": digits, "kind": "LANDLINE",
                        "area_code": matched_code, "city": LANDLINE_AREA_CODES[matched_code]})
    return out


def find_postal_codes(text):
    """Detects Pakistani-postal-code-shaped 5-digit strings. Does NOT resolve
    them to a location (see module docstring) -- classification only."""
    return [{"raw": m.group(0), "resolved": False} for m in _POSTAL_CODE_RE.finditer(text)]
