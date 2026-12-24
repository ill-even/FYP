"""python tests/test_pipeline2.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pakgeo.common.gazetteer import Gazetteer, GazetteerEntry  # noqa: E402
from pakgeo.common.pk_gazetteer_data import get_gazetteer  # noqa: E402
from pakgeo.pipeline2 import ocr_engine  # noqa: E402
from pakgeo.pipeline2.ocr_gazetteer_pipeline import run_ocr_gazetteer_pipeline  # noqa: E402
ocr_engine.UPSCALE_BELOW_PX = 0   # fake engines return fixed boxes at any scale; the 2x pass is tested with real OCR below

results = []


def check(name, condition):
    print(("PASS " if condition else "FAIL ") + name)
    results.append(condition)


class FakeOCR:
    """Mimics PaddleOCR: .predict(img) -> [ {'rec_texts', 'rec_scores', 'rec_boxes'} ]"""
    def __init__(self, texts, scores, boxes):
        self.texts, self.scores, self.boxes = texts, scores, boxes

    def predict(self, img):
        return [{"rec_texts": self.texts, "rec_scores": self.scores, "rec_boxes": np.array(self.boxes)}]


IMG = np.zeros((200, 300, 3), dtype=np.uint8)


def inject(en_texts=(), en_scores=(), en_boxes=(), ur_texts=(), ur_scores=(), ur_boxes=()):
    ocr_engine.set_engine("en", FakeOCR(list(en_texts), list(en_scores), list(en_boxes) or np.zeros((0, 4))))
    ocr_engine.set_engine("ur", FakeOCR(list(ur_texts), list(ur_scores), list(ur_boxes) or np.zeros((0, 4))))


# 1) A single clear city mention -> one point candidate
inject(en_texts=["Karachi"], en_scores=[0.95], en_boxes=[[10, 10, 80, 30]])
r = run_ocr_gazetteer_pipeline(IMG)
check("city text -> 1 point candidate", len(r["point_candidates"]) == 1 and r["point_candidates"][0].source == "OCR_CITY")

# 2) Landline phone number -> region prior at spec's 0.70 confidence
inject(en_texts=["Call 021-34567890"], en_scores=[0.9], en_boxes=[[10, 10, 100, 30]])
r = run_ocr_gazetteer_pipeline(IMG)
check("landline -> region prior 'Karachi' at 0.70", any(p.region_name == "Karachi" and abs(p.confidence - 0.70) < 1e-6 for p in r["region_priors"]))

# 3) Mobile number -> no candidate, but noted (and NOT geo-inferred)
inject(en_texts=["0300-1234567"], en_scores=[0.9], en_boxes=[[10, 10, 100, 30]])
r = run_ocr_gazetteer_pipeline(IMG)
check("mobile number -> no candidates, noted", len(r["point_candidates"]) == 0 and len(r["region_priors"]) == 0 and any("mobile" in n for n in r["notes"]))

# 4) Postal-code-shaped number -> noted, unresolved
inject(en_texts=["54000"], en_scores=[0.9], en_boxes=[[10, 10, 60, 30]])
r = run_ocr_gazetteer_pipeline(IMG)
check("postal code -> noted, unresolved", len(r["point_candidates"]) == 0 and any("postal" in n.lower() for n in r["notes"]))

# 5) Road name with no gazetteer entry -> noted, unresolved
inject(en_texts=["Main Boulevard"], en_scores=[0.9], en_boxes=[[10, 10, 100, 30]])
r = run_ocr_gazetteer_pipeline(IMG)
check("unmatched road name -> noted", len(r["point_candidates"]) == 0 and any("road name" in n.lower() for n in r["notes"]))

# 6) Same place mentioned twice -> confidence combines (noisy-OR), not duplicated
inject(en_texts=["Karachi", "KARACHI"], en_scores=[0.6, 0.6], en_boxes=[[10, 10, 80, 30], [10, 100, 80, 120]])
r = run_ocr_gazetteer_pipeline(IMG)
check("repeated mention -> 1 candidate, confidence combined above a single mention",
      len(r["point_candidates"]) == 1 and r["point_candidates"][0].confidence > 0.36 * 0.6)

# 7) Cross-language overlap: 'en' and 'ur' both detect the same box; higher-confidence one wins
inject(en_texts=["Lahore"], en_scores=[0.5], en_boxes=[[10, 10, 80, 30]],
       ur_texts=["garbage"], ur_scores=[0.9], ur_boxes=[[12, 10, 82, 30]])
dets = ocr_engine.run_multiscript_ocr(IMG)
check("overlapping cross-pass detections merged to the higher-confidence one", len(dets) == 1 and dets[0]["text"] == "garbage")

# 8) apply_mask actually blacks out the tampered region
mask = np.zeros((200, 300), dtype=np.uint8)
mask[:, 150:] = 1
img = np.full((200, 300, 3), 255, dtype=np.uint8)
masked = ocr_engine.apply_mask(img, mask)
check("apply_mask blacks out only the masked region", masked[:, 150:].sum() == 0 and masked[:, :150].sum() == 255 * 200 * 150 * 3)

# 9) A gazetteer with a short alt-name doesn't spuriously match unrelated long text
g = Gazetteer([GazetteerEntry("Thal", "CITY", 35.0, 72.0, 6.0, importance=0.7, alt_names=("Tal",))])
matches = g.lookup("City Hospital", fuzzy_threshold=0.7)
check("short alt-name does not spuriously match inside an unrelated word", len(matches) == 0)

# 10) Real gazetteer sanity: major cities resolve, gibberish doesn't
g = get_gazetteer()
check("real gazetteer resolves Lahore", any(e.canonical_name == "Lahore" for e, s in g.lookup("Lahore")))
check("real gazetteer rejects gibberish", g.lookup("xqzplonk123") == [])

# 11) an engine that crashes inside predict() degrades like a missing one, it doesn't crash the pipeline
class CrashingEngine:
    def predict(self, img):
        raise NotImplementedError("simulated paddle inference failure")


ocr_engine.set_engine("en", CrashingEngine())
ocr_engine.set_engine("ur", CrashingEngine())
r = run_ocr_gazetteer_pipeline(IMG)
check("OCR inference failure -> ran=False, graceful, no crash", r["ran"] is False and len(r["notes"]) == 1)

# 12) the REAL PaddleOCR path (no fake engine): reads a rendered sign end-to-end if PaddleOCR is
#     installed and its models are reachable; otherwise must fail gracefully, not crash.
import cv2  # noqa: E402

ocr_engine._ENGINE_CACHE.clear()
ocr_engine.UPSCALE_BELOW_PX = 1600
sign = np.full((240, 900, 3), 255, dtype=np.uint8)
cv2.putText(sign, "LAHORE", (60, 160), cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 0, 0), 10)
r = run_ocr_gazetteer_pipeline(sign)
if r["ran"]:
    check("real OCR reads a 'LAHORE' sign and resolves it near Lahore",
          any(abs(c.lat - 31.55) < 0.5 and abs(c.lon - 74.34) < 0.5 for c in r["point_candidates"]))
else:
    check("real OCR unavailable -> ran=False, graceful, no crash", len(r["notes"]) == 1)

# 13) OpenStreetMap landmark lookup (needs data/pk_osm_pois.parquet from tools/build_osm_poi_index.py)
from pakgeo.common import haversine_km  # noqa: E402
from pakgeo.common.regions import in_area, normalize_area, province_of  # noqa: E402
from pakgeo.pipeline2 import landmark_search  # noqa: E402

KARACHI_EXPO, LAHORE_EXPO = (24.9011, 67.0768), (31.4649, 74.2601)


def det(text, conf=0.98, y=10):
    return {"text": text, "confidence": conf, "bbox": (10, y, 300, y + 40)}


if landmark_search._get_index() is None:
    print("SKIP landmark lookup tests (no data/pk_osm_pois.parquet)")
else:
    m = landmark_search.search([det("KARACHI EXPO CENTER")], context_cities=[("Karachi", 24.8607, 67.0011)])
    check("'KARACHI EXPO CENTER' resolves to the Karachi venue, not the city centre",
          bool(m) and haversine_km(m[0]["lat"], m[0]["lon"], *KARACHI_EXPO) < 0.5)
    m = landmark_search.search([det("EXPO CENTER")], context_cities=[("Lahore", 31.5497, 74.3436)])
    check("same text + 'Lahore' elsewhere on the sign -> the Lahore venue",
          bool(m) and haversine_km(m[0]["lat"], m[0]["lon"], *LAHORE_EXPO) < 1.5)
    m = landmark_search.search([det("EXPO CENTER")], area=normalize_area({"city": "Karachi", "radius_km": 25}))
    check("search area Karachi keeps only Karachi matches",
          bool(m) and all(haversine_km(x["lat"], x["lon"], 24.8607, 67.0011) < 25 for x in m))
    m = landmark_search.search([det("expo", 1.0)])
    check("a lone word only matches places whose whole distinctive name is that word ('The Skin Expo' rejected)",
          all("skin" not in x["name"].lower() and "pizza" not in x["name"].lower() for x in m))
    check("a lone low-confidence OCR word is ignored", landmark_search.search([det("POPO", 0.7)]) == [])
    check("words split across one sign line are joined into one phrase",
          "KARACHI EXPO CENTER" in [p for p, _ in landmark_search.build_phrases(
              [{"text": "EXPO CENTER", "confidence": 0.9, "bbox": (120, 10, 300, 50)},
               {"text": "KARACHI", "confidence": 0.9, "bbox": (0, 12, 110, 48)}])])
    r = run_ocr_gazetteer_pipeline(IMG, detections=[det("KARACHI EXPO CENTER")])
    check("pipeline 2 turns the landmark match into an OCR_OSM_LANDMARK candidate",
          any(c.source == "OCR_OSM_LANDMARK" and haversine_km(c.lat, c.lon, *KARACHI_EXPO) < 0.5 for c in r["point_candidates"]))

# 14) province polygons + search areas
check("province polygons: Karachi Sindh, Quetta Balochistan, Muzaffarabad Azad Kashmir, Gilgit GB",
      [province_of(24.86, 67.01), province_of(30.18, 67.0), province_of(34.37, 73.47), province_of(35.92, 74.31)]
      == ["Sindh", "Balochistan", "Azad Kashmir", "Gilgit-Baltistan"])
a = normalize_area({"city": "Lahore", "radius_km": 25})
check("city area gets its centre and province", a and a["province"] == "Punjab" and a.get("lat") is not None)
check("in_area: Lahore Expo inside, Karachi Expo outside", in_area(*LAHORE_EXPO, a) and not in_area(*KARACHI_EXPO, a))
check("province-only area uses the polygon", in_area(24.86, 67.01, normalize_area({"province": "Sindh"})))
check("no province/city -> no area", normalize_area({"province": "", "city": ""}) is None)

# 15) ELA gating drops text boxes that are mostly inside the tamper mask (backend.run_pipeline2_dual)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import backend  # noqa: E402

mask = np.zeros((100, 200), np.uint8)
mask[:, :100] = 1
check("text box inside the mask counts as masked, box outside does not",
      backend._masked_fraction((10, 10, 90, 40), mask) == 1.0 and backend._masked_fraction((110, 10, 190, 40), mask) == 0.0)

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
