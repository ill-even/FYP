"""python desktop/tests/test_desktop.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from desktop import cases  # noqa: E402
from desktop.engine import _package, ai_answer, km  # noqa: E402
from desktop.intel import location_intel  # noqa: E402
from desktop.plain import city_sure, exact_sure, overall, plain, plain_list, upgrade  # noqa: E402

results = []


def check(name, condition):
    print(("PASS " if condition else "FAIL ") + name)
    results.append(condition)


# 1) results are answers, never percentages
check("km: sub-km in metres, else km", km(0.1) == "100 m" and km(15) == "15.0 km")
check("AI answer: 0.9 YES, 0.6 NOT SURE, 0.2 NO", [ai_answer(p) for p in (0.9, 0.6, 0.2)] == ["YES", "NOT SURE", "NO"])
check("overall: one YES wins, then NOT SURE, then NO",
      [overall(a) for a in (["NO", "YES", "NOT SURE"], ["NO", "NOT SURE"], ["NO"])] == ["YES", "NOT SURE", "NO"])
place = "visual/VISUAL_PLACE_MATCH: Same place as a street photo in Karachi (confidence {})"
check("city sure from 0.25", city_sure(0.25) == "YES" and city_sure(0.24) == "NO")
def ranked(*places):
    from pakgeo.fusion.fusion_engine import RankedCandidate
    from types import SimpleNamespace
    return SimpleNamespace(ranked_candidates=[RankedCandidate(rank=i, coords=(la, lo), estimated_radius_km=1.0, composite_score=sc,
                           admin_levels={}, evidence_chain=["ocr/OCR_OSM_LANDMARK: x (confidence 0.80)"], pipeline_contributions={})
                           for i, (la, lo, sc) in enumerate(places, 1)])


check("city sure: NO when a far place scores nearly the same", [c["city_sure"] for c in _package(ranked((27.85, 69.39, 0.28), (24.87, 66.98, 0.25)))] == ["NO", "NO"]
      and _package(ranked((24.87, 66.98, 0.40), (27.85, 69.39, 0.25)))[0]["city_sure"] == "YES")
check("exact spot: strong street match only", exact_sure([place.format("0.95")]) == "YES" and exact_sure([place.format("0.53")]) == "NO")
check("exact spot: clean GPS yes, penalised GPS no", exact_sure(["metadata/EXIF_GPS: EXIF GPS coordinates (confidence 0.95)"]) == "YES"
      and exact_sure(["metadata/EXIF_GPS: EXIF GPS coordinates (confidence 0.55)"]) == "NO")
check("exact spot: a street match that only supports a weaker pin does not count",
      exact_sure(["ocr/OCR_OSM_LANDMARK: sign (confidence 0.97)", place.format("0.95")]) == "NO")

# 2) evidence and notes keep their meaning and lose the percentages; distances are left alone
check("confidence dropped from evidence", plain("EXIF GPS coordinates (confidence 0.95)") == "EXIF GPS coordinates")
check("GeoCLIP line readable", plain("visual/VISUAL_GEOCLIP: GeoCLIP rank 1: 12.3% of the Pakistan probability within 30 km (Sindh); "
      "photo is 62% likely to be in Pakistan (confidence 0.35)")
      == "visual/VISUAL_GEOCLIP: GeoCLIP guess 1: an area within 30 km (Sindh); looks like Pakistan: YES")
check("locatability note readable", plain("Locatability 0.91 (CLIP zero-shot); ground-level 0.99; P(photo in Pakistan) 0.05; "
      "GeoCLIP provinces: Sindh 0.61, Punjab 0.20")
      == "Easy to locate: YES; taken from the ground: YES; looks like Pakistan: NO; most likely provinces: Sindh, Punjab")
check("the notes after a locatability note survive", plain("Locatability 0.40 (classical_heuristic): {'sky_fraction': 0.58, 'color_variance': 88.1}; "
      "No landmark recognised (closest: Clock Tower, 1.2 points ahead).; JPEG at 0.5 km") == "Easy to locate: NO; No landmark recognised (closest: Clock Tower).; JPEG at 0.5 km")
check("street match keeps its source", plain("9 of the 50 most similar geotagged street photos were taken within 1.2 km of here "
      "(mean similarity 72%; mapillary)") == "9 of the 50 most similar geotagged street photos were taken within 1.2 km of here (mapillary)")
check("edit message keeps the region count", plain("EDIT-LOC localised 2 manipulated region(s) covering 4.1% of the image (edit score "
      "97%); ELA corroborates 1 of them.") == "EDIT-LOC localised 2 manipulated region(s); ELA corroborates 1 of them.")
check("notes made only of percentages disappear", plain_list(["Combined score 80%.", None, "JPEG file."]) == ["JPEG file."])
check("distances untouched", plain("radius 0.5 km") == "radius 0.5 km")

# 3) case files round-trip; ids are validated (no path traversal through case_id)
d = tempfile.mkdtemp(prefix="pakgeo_cases_")
case = {"case_id": "PKG-20261022-101010", "created": "2026-10-22T10:10:10", "image": {"filename": "x.jpg"},
        "threat_count": 2, "forensics": {"available": True, "score_text": "77%", "headline": {"label": "ANOMALY"},
        "cards": [{"key": "ccmad", "status": "ANOMALY", "metric": "93%", "summary": "Verdict: AI GENERATED (likelihood 93%).", "bar": 0.93,
                   "details": [{"label": "Decision threshold", "value": "50%"}], "notes": []}]},
        "geolocation": {"candidates": [{"lat": 31.5, "lon": 74.3, "province": "Punjab", "score": 0.63,
        "score_text": "63%", "evidence": ["ocr/OCR_CITY: Lahore (confidence 95%)"]}]}}
cases.save_case(d, case)
listed = cases.list_cases(d)
check("saved case is listed with its top location", len(listed) == 1 and listed[0]["top_location"]["province"] == "Punjab")
check("saved case loads back", cases.load_case(d, case["case_id"])["threat_count"] == 2)
old = cases.load_case(d, case["case_id"])
card, cand = old["forensics"]["cards"][0], old["geolocation"]["candidates"][0]
check("old case file opens with answers", old["forensics"]["answer"] == "YES" and card["metric"] == "YES" and not card["details"]
      and card["summary"] == "Verdict: AI GENERATED." and cand["city_sure"] == "YES" and listed[0]["answer"] == "YES")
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
