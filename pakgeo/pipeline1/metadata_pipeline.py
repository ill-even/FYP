"""Pipeline 1 -- Metadata (GeolocEngine_Algorithm_v1.md, Section 4).

Input: the `metadata_report` dict from the Forensics Engine's handoff
(forensics_engine.pipeline.build_handoff), i.e. exactly the Section-4 schema:
    gps_coords, gps_altitude, timezone_offset, device_make, device_model,
    software, iptc_city, iptc_province, iptc_country, xmp_gps,
    anomaly_flags, anomaly_severity

Differences from the spec pseudocode, and why:

  * Step 2 (timezone) as literally written needs BOTH DateTimeOriginal and
    OffsetTimeOriginal, but only checks the OFFSET value ("+05:00" -> PSK
    prior). DateTimeOriginal isn't in the Section-4 handoff schema at all
    (it stayed in the Forensics Report as forensic-only), so this checks
    timezone_offset alone -- the date was never used for anything besides
    a presence gate.

  * Step 4 (locale-in-Software-string) is implemented as specified, but in
    real EXIF data the Software tag is almost never locale-tagged (it's
    normally a firmware/app version string like "HDR+ 1.0.213813148"). It
    is included for spec fidelity; expect it to fire rarely. If real test
    photos confirm it never fires, it's a candidate for removal later.

  * Step 3 (device market region) needs a device -> market database that
    does not exist in this project. Rather than fabricate one, the lookup
    table here has exactly ONE well-documented, verifiable pattern (dual-SIM
    model variants, common across South Asia generally, not Pakistan
    specifically) and is clearly marked as minimal-coverage. Treat this
    step as a placeholder until/unless a real device-market dataset is
    sourced.

  * NEW, not in the spec: IPTC City/Province/Country. MEXA already extracts
    these fields and the Section-4 handoff carries them, but Section 4's own
    pseudocode never uses them. An IPTC place name is a much stronger signal
    than a device-region guess, so it is resolved here against a small
    built-in place table (common/gazetteer_stub.py) -- swapped for the real
    GeoNames+OSM gazetteer once Pipeline 2 exists.

  * NEW, not in the spec: EXIF-vs-XMP GPS cross-check. If both are present
    and disagree by a large distance, that is itself forensically useful
    (one of the two may be stale or fabricated) and is surfaced as a note.

  * Section 4's trust-penalty note only gives the exact number for
    GPS_TIMEZONE_MISMATCH (0.95 -> 0.55). For anomaly_severity == "HIGH" or
    "TIMESTAMP_IMPOSSIBLE" (no number given), the same 0.55 is applied for
    consistency -- flagged in the output as an assumption, not a spec value.
"""
from __future__ import annotations

import re

from ..common import LocationCandidate, RegionPrior, haversine_km, in_pakistan_bbox
from ..common.gazetteer_stub import resolve_place

GPS_BASE_CONFIDENCE = 0.95
GPS_PENALIZED_CONFIDENCE = 0.55           # spec value, for GPS_TIMEZONE_MISMATCH
XMP_GPS_BASE_CONFIDENCE = 0.85            # lower than EXIF: can be written/edited by software after the fact
XMP_EXIF_DISAGREEMENT_KM = 50.0           # distance beyond which EXIF vs XMP GPS is treated as a real conflict

TIMEZONE_PRIOR_CONFIDENCE = 0.60
DEVICE_REGION_PRIOR_CONFIDENCE = 0.40
LOCALE_PRIOR_CONFIDENCE = 0.45
IPTC_COUNTRY_PRIOR_CONFIDENCE = 0.50
IPTC_CITY_CONFIDENCE = 0.65
IPTC_PROVINCE_CONFIDENCE = 0.55

PAKISTAN_TZ_OFFSETS = {"+05:00"}

# Minimal, verifiable-only device-region heuristic (see module docstring).
# Dual-SIM handsets are the norm across South Asia (incl. Pakistan) and rare
# in single-SIM markets (e.g. US carrier variants) -- weak evidence, not proof.
_DUAL_SIM_PATTERN = re.compile(r"/DS\b|dual\s*sim", re.IGNORECASE)

_LOCALE_PATTERN = re.compile(r"\b(ur-PK|en-PK|ur_PK|en_PK)\b", re.IGNORECASE)


def _gps_trust_penalty_applies(anomaly_flags, anomaly_severity):
    flags = anomaly_flags or []
    return (anomaly_severity == "HIGH"
            or "TIMESTAMP_IMPOSSIBLE" in " ".join(flags)
            or any(f.startswith("GPS_TIMEZONE_MISMATCH") for f in flags))


def _step1_gps(metadata_report, notes):
    candidates = []
    flags = metadata_report.get("anomaly_flags") or []
    severity = metadata_report.get("anomaly_severity")
    penalized = _gps_trust_penalty_applies(flags, severity)

    exif = metadata_report.get("gps_coords")
    xmp = metadata_report.get("xmp_gps")

    if exif:
        lat, lon = exif
        if in_pakistan_bbox(lat, lon):
            conf = GPS_PENALIZED_CONFIDENCE if penalized else GPS_BASE_CONFIDENCE
            ev = "EXIF GPS coordinates"
            if penalized:
                ev += " (confidence reduced: metadata anomaly flagged -- coordinates may be unreliable)"
            candidates.append(LocationCandidate(lat, lon, conf, "EXIF_GPS", ev, radius_km=0.1))
        else:
            notes.append(f"EXIF GPS ({lat:.4f}, {lon:.4f}) is outside the Pakistan bounding box; discarded (Section 11 scope).")

    if xmp:
        lat, lon = xmp
        if in_pakistan_bbox(lat, lon):
            conf = GPS_PENALIZED_CONFIDENCE if penalized else XMP_GPS_BASE_CONFIDENCE
            candidates.append(LocationCandidate(lat, lon, conf, "XMP_GPS", "XMP GPS coordinates (editing-software record)", radius_km=0.1))
        else:
            notes.append(f"XMP GPS ({lat:.4f}, {lon:.4f}) is outside the Pakistan bounding box; discarded.")

    if exif and xmp:
        dist = haversine_km(exif[0], exif[1], xmp[0], xmp[1])
        if dist > XMP_EXIF_DISAGREEMENT_KM:
            notes.append(f"EXIF GPS and XMP GPS disagree by {dist:.0f} km -- one of the two may be stale or fabricated.")

    return candidates


def _step2_timezone(metadata_report):
    tz = metadata_report.get("timezone_offset")
    if tz in PAKISTAN_TZ_OFFSETS:
        return [RegionPrior("Pakistan", TIMEZONE_PRIOR_CONFIDENCE, "TIMEZONE", f"Capture timezone offset {tz} matches Pakistan Standard Time")]
    return []


def _step3_device_region(metadata_report):
    make, model, software = (metadata_report.get(k) or "" for k in ("device_make", "device_model", "software"))
    combined = f"{make} {model} {software}"
    if _DUAL_SIM_PATTERN.search(combined):
        return [RegionPrior("South Asia", DEVICE_REGION_PRIOR_CONFIDENCE, "DEVICE_REGION",
                            f"Device string suggests a dual-SIM variant ('{combined.strip()}'), common in South Asia "
                            "(weak signal: not Pakistan-specific, and many dual-SIM phones are sold worldwide)")]
    return []


def _step4_locale(metadata_report):
    software = metadata_report.get("software") or ""
    m = _LOCALE_PATTERN.search(software)
    if m:
        return [RegionPrior("Pakistan", LOCALE_PRIOR_CONFIDENCE, "LOCALE", f"Software string contains locale tag '{m.group(0)}'")]
    return []


def _step5_iptc_places(metadata_report, notes):
    """Not in the spec (see module docstring) -- IPTC fields the handoff
    already carries but Section 4's pseudocode never reads."""
    candidates, priors = [], []

    city = metadata_report.get("iptc_city")
    if city:
        match = resolve_place(city, "CITY")
        if match:
            lat, lon, r, matched = match
            candidates.append(LocationCandidate(lat, lon, IPTC_CITY_CONFIDENCE, "IPTC_CITY", f"IPTC City field: '{city}'", radius_km=r))
        else:
            notes.append(f"IPTC City '{city}' not found in the built-in place table (stub; Pipeline 2's gazetteer will cover more places).")

    province = metadata_report.get("iptc_province")
    if province:
        match = resolve_place(province, "PROVINCE")
        if match:
            lat, lon, r, matched = match
            candidates.append(LocationCandidate(lat, lon, IPTC_PROVINCE_CONFIDENCE, "IPTC_PROVINCE", f"IPTC Province field: '{province}'", radius_km=r))
        else:
            notes.append(f"IPTC Province '{province}' not found in the built-in place table.")

    country = metadata_report.get("iptc_country")
    if country and country.strip().lower() == "pakistan":
        priors.append(RegionPrior("Pakistan", IPTC_COUNTRY_PRIOR_CONFIDENCE, "IPTC_COUNTRY", "IPTC Country field: 'Pakistan'"))
    elif country:
        notes.append(f"IPTC Country is '{country}', not Pakistan -- image may be out of scope for this engine.")

    return candidates, priors


def run_metadata_pipeline(metadata_report):
    """metadata_report: the Section-4 handoff dict, or None if MEXA didn't run.

    Returns:
        point_candidates : list[LocationCandidate]  -- things with real coordinates
        region_priors     : list[RegionPrior]         -- "probably region X", no coordinate
        notes             : list[str]                 -- caveats for the analyst / Fusion module
        ran               : bool
    """
    if metadata_report is None:
        return {"point_candidates": [], "region_priors": [], "notes": ["No metadata available (MEXA did not run)."], "ran": False}

    notes = []
    point_candidates = _step1_gps(metadata_report, notes)
    region_priors = _step2_timezone(metadata_report) + _step3_device_region(metadata_report) + _step4_locale(metadata_report)
    iptc_points, iptc_priors = _step5_iptc_places(metadata_report, notes)
    point_candidates += iptc_points
    region_priors += iptc_priors

    if not point_candidates and not region_priors:
        notes.append("No geographic signal found in metadata (no GPS, no recognisable place names, no timezone/locale match).")

    return {"point_candidates": point_candidates, "region_priors": region_priors, "notes": notes, "ran": True}
