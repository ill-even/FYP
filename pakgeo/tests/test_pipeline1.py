"""python tests/test_pipeline1.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pakgeo.pipeline1 import run_metadata_pipeline  # noqa: E402

results = []


def check(name, condition):
    print(("PASS " if condition else "FAIL ") + name)
    results.append(condition)


BASE = {"gps_coords": None, "gps_altitude": None, "timezone_offset": None, "device_make": None,
        "device_model": None, "software": None, "iptc_city": None, "iptc_province": None,
        "iptc_country": None, "xmp_gps": None, "anomaly_flags": [], "anomaly_severity": "LOW"}


def m(**kw):
    d = dict(BASE); d.update(kw); return d


# 1) Clean GPS inside Pakistan -> full-confidence candidate
r = run_metadata_pipeline(m(gps_coords=(24.86, 67.0)))
check("clean EXIF GPS -> 1 candidate at 0.95", len(r["point_candidates"]) == 1 and r["point_candidates"][0].confidence == 0.95)

# 2) GPS outside Pakistan -> rejected, noted
r = run_metadata_pipeline(m(gps_coords=(40.7, -74.0)))
check("out-of-bbox GPS rejected", len(r["point_candidates"]) == 0 and any("bounding box" in n for n in r["notes"]))

# 3) GPS_TIMEZONE_MISMATCH -> trust penalty applied
r = run_metadata_pipeline(m(gps_coords=(24.86, 67.0), anomaly_flags=["GPS_TIMEZONE_MISMATCH: foo"], anomaly_severity="HIGH"))
check("penalized GPS -> confidence 0.55", r["point_candidates"][0].confidence == 0.55)

# 4) Timezone-only prior
r = run_metadata_pipeline(m(timezone_offset="+05:00"))
check("timezone prior fires", any(p.source == "TIMEZONE" for p in r["region_priors"]))

# 5) IPTC city resolved to coordinates
r = run_metadata_pipeline(m(iptc_city="Lahore"))
check("IPTC city resolves", len(r["point_candidates"]) == 1 and abs(r["point_candidates"][0].lat - 31.55) < 0.1)

# 6) IPTC city NOT in stub table -> note, no crash
r = run_metadata_pipeline(m(iptc_city="Chiniot"))
check("unknown IPTC city -> note, no candidate", len(r["point_candidates"]) == 0 and any("Chiniot" in n for n in r["notes"]))

# 7) IPTC country Pakistan -> region prior
r = run_metadata_pipeline(m(iptc_country="Pakistan"))
check("IPTC country prior fires", any(p.source == "IPTC_COUNTRY" for p in r["region_priors"]))

# 8) EXIF vs XMP GPS disagreement flagged
r = run_metadata_pipeline(m(gps_coords=(24.86, 67.0), xmp_gps=(31.55, 74.34)))
check("EXIF/XMP disagreement noted", any("disagree" in n for n in r["notes"]) and len(r["point_candidates"]) == 2)

# 9) Dual-SIM device string -> weak region prior
r = run_metadata_pipeline(m(device_model="SM-A125F/DS"))
check("dual-SIM heuristic fires", any(p.source == "DEVICE_REGION" for p in r["region_priors"]))

# 10) Locale tag in software string
r = run_metadata_pipeline(m(software="CameraApp v2 (ur-PK)"))
check("locale heuristic fires", any(p.source == "LOCALE" for p in r["region_priors"]))

# 11) No metadata at all -> ran=False, no crash
r = run_metadata_pipeline(None)
check("None metadata handled gracefully", r["ran"] is False and r["point_candidates"] == [])

# 12) Nothing present -> explicit "no signal" note, no crash
r = run_metadata_pipeline(m())
check("empty metadata -> no-signal note", any("No geographic signal" in n for n in r["notes"]))

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
