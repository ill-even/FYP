"""python desktop/tests/test_desktop.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from desktop import cases  # noqa: E402
from desktop.engine import humanize, km, pct  # noqa: E402
from desktop.intel import location_intel  # noqa: E402

results = []


def check(name, condition):
    print(("PASS " if condition else "FAIL ") + name)
    results.append(condition)


# 1) metrics are shown in their own format, never as raw fractions
check("pct: 0.55 -> 55%", pct(0.55) == "55%")
check("pct: small values keep one decimal (0.058 -> 5.8%)", pct(0.058) == "5.8%")
check("pct: None -> dash", pct(None) == "—")
check("km: sub-km in metres, else km", km(0.1) == "100 m" and km(15) == "15.0 km")

# 2) fractions inside pipeline / fusion prose become percentages; distances are left alone
check("evidence confidence rewritten", humanize("EXIF GPS coordinates (confidence 0.95)") == "EXIF GPS coordinates (confidence 95%)")
check("style probability + reliability rewritten",
      humanize("looks Punjab with p=0.05 (x province reliability 0.58)") == "looks Punjab with probability 5.0% (x province reliability 58%)")
check("locatability note made readable",
      humanize("Locatability 1.00 (classical_heuristic): {'sky_fraction': 0.58, 'color_variance': 88.1}")
      == "Locatability 100% (classical heuristic): sky fraction 58%, color variance 88")
check("distances untouched", humanize("radius 0.5 km") == "radius 0.5 km")

# 3) case files round-trip; ids are validated (no path traversal through case_id)
d = tempfile.mkdtemp(prefix="pakgeo_cases_")
case = {"case_id": "PKG-20261022-101010", "created": "2026-10-22T10:10:10", "image": {"filename": "x.jpg"},
        "threat_count": 2, "forensics": {"score_text": "77%"},
        "geolocation": {"candidates": [{"lat": 31.5, "lon": 74.3, "province": "Punjab", "score_text": "63%"}]}}
cases.save_case(d, case)
listed = cases.list_cases(d)
check("saved case is listed with its top location", len(listed) == 1 and listed[0]["top_location"]["province"] == "Punjab")
check("saved case loads back", cases.load_case(d, case["case_id"])["threat_count"] == 2)
try:
    cases.load_case(d, "..\\..\\Windows")
    check("invalid case id rejected", False)
except ValueError:
    check("invalid case id rejected", True)
cases.delete_case(d, case["case_id"])
check("deleted case is gone", cases.list_cases(d) == [])

# 4) offline location intel works without any network
it = location_intel(24.8627, 67.0050, 0.8, online=False)
check("offline intel resolves Karachi / Sindh", it["city"] == "Karachi" and it["province"] == "Sindh")
check("offline intel distances are formatted", all(x["distance_text"].endswith(("m", "km")) for x in it["landmarks"]))

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
