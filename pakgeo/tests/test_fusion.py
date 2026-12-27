"""Synthetic-data tests for pakgeo.fusion.fusion_engine. No network, no GPU,
no heavy deps (torch/paddleocr/faiss) required -- run this anywhere with
just Python 3 and the pakgeo package on the path."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from pakgeo.common import LocationCandidate, RegionPrior, PipelineOutput, in_pakistan_bbox
from pakgeo.fusion.fusion_engine import run_fusion, PIPELINE_WEIGHTS

LAHORE = (31.5497, 74.3436)       # Punjab
KARACHI = (24.8607, 67.0011)      # Sindh
DELHI = (28.6139, 77.2090)        # outside Pakistan, but INSIDE the rectangular bbox (see t4b)
TEHRAN = (35.6892, 51.3890)       # genuinely outside the rectangular bbox (west of it)


def mk_metadata(lat, lon, conf=0.9, evidence="EXIF GPS tag"):
    return PipelineOutput("metadata", ran=True, candidates=[
        LocationCandidate(lat, lon, conf, "metadata_gps", evidence, radius_km=0.1)
    ])


def mk_ocr(lat, lon, conf=0.8, evidence="matched landmark 'Faisal Mosque'"):
    return PipelineOutput("ocr", ran=True, candidates=[
        LocationCandidate(lat, lon, conf, "ocr_landmark", evidence, radius_km=1.0)
    ])


def mk_visual(lat, lon, conf=0.6, evidence="Sentinel-2 tile coarse+fine match"):
    return PipelineOutput("visual", ran=True, candidates=[
        LocationCandidate(lat, lon, conf, "visual_satellite", evidence, radius_km=5.0)
    ])


passed = 0
failed = 0


def check(name, cond, detail=""):
    global passed, failed
    if cond:
        passed += 1
        print(f"PASS  {name}")
    else:
        failed += 1
        print(f"FAIL  {name}  {detail}")


# --- Test 1: all three pipelines agree closely -----------------------------
r = run_fusion([mk_metadata(*LAHORE), mk_ocr(LAHORE[0] + 0.001, LAHORE[1] + 0.001), mk_visual(*LAHORE)],
               locatability_score=1.0)
check("t1_one_cluster", len(r.ranked_candidates) == 1, f"got {len(r.ranked_candidates)}")
top = r.ranked_candidates[0]
check("t1_all_three_contribute", all(v > 0 for v in top.pipeline_contributions.values()), top.pipeline_contributions)
check("t1_score_near_max", top.composite_score > 0.75, top.composite_score)
check("t1_evidence_chain_len", len(top.evidence_chain) == 3, top.evidence_chain)

# --- Test 2: pipelines disagree (>1km apart) -> multiple clusters ----------
r2 = run_fusion([mk_metadata(*LAHORE), mk_ocr(*KARACHI)])
check("t2_two_clusters", len(r2.ranked_candidates) == 2, len(r2.ranked_candidates))
check("t2_ranked_by_score", r2.ranked_candidates[0].composite_score >= r2.ranked_candidates[1].composite_score)

# --- Test 3: visual pipeline unavailable -> graceful, no renormalization ---
r3 = run_fusion([mk_metadata(*LAHORE, conf=1.0), mk_ocr(*LAHORE, conf=1.0),
                  PipelineOutput.unavailable("visual", notes="regional-style model not ready yet")])
check("t3_visual_not_ran", r3.pipeline_status["visual_ran"] is False)
check("t3_score_capped_at_070", r3.ranked_candidates[0].composite_score <= 0.70 + 1e-6,
      r3.ranked_candidates[0].composite_score)
check("t3_no_crash_empty_visual_contribution", r3.ranked_candidates[0].pipeline_contributions["visual"] == 0.0)

# --- Test 4: candidate outside the rectangular Pakistan bbox is dropped ----
r4 = run_fusion([mk_metadata(*TEHRAN, conf=0.99)])
check("t4_outside_pk_dropped", len(r4.ranked_candidates) == 0, r4.ranked_candidates)
check("t4_tehran_actually_outside_bbox_sanity", not in_pakistan_bbox(*TEHRAN))

# --- Test 4b: KNOWN LIMITATION, documented not hidden -----------------------
# A rectangular bbox can't exclude a nearby cross-border city whose lat/lon
# both happen to fall inside the rectangle. Delhi is west of Pakistan's
# border but still inside the lat/lon rectangle MASTER_SYSTEM_ARCHITECTURE.md
# Section 5.2 literally specifies ("Pakistan bounding-box filter") AND the
# same pakgeo.common.geo.PAKISTAN_BBOX Pipeline 1 already uses (Section 11),
# so it is NOT dropped here -- same known limitation Pipeline 1 already has.
r4b = run_fusion([mk_metadata(*DELHI, conf=0.99)])
check("t4b_bbox_is_coarse_known_limitation", len(r4b.ranked_candidates) == 1, r4b.ranked_candidates)

# --- Test 5: low locatability heavily discounts visual-only evidence -------
r5_low = run_fusion([mk_visual(*KARACHI, conf=1.0)], locatability_score=0.1)
r5_high = run_fusion([mk_visual(*KARACHI, conf=1.0)], locatability_score=1.0)
check("t5_locatability_discounts_visual",
      r5_low.ranked_candidates[0].composite_score < r5_high.ranked_candidates[0].composite_score,
      (r5_low.ranked_candidates[0].composite_score, r5_high.ranked_candidates[0].composite_score))

# --- Test 6: region-prior boost is a soft multiplier, not a filter ---------
base = run_fusion([mk_metadata(*LAHORE, conf=0.5)])
boosted = run_fusion([
    mk_metadata(*LAHORE, conf=0.5),
    PipelineOutput("ocr", ran=True, candidates=[], region_priors=[
        RegionPrior("Punjab", confidence=1.0, source="visual_region_prior", evidence="generic Punjabi urban style")
    ]),
])
check("t6_prior_boosts_score",
      boosted.ranked_candidates[0].composite_score > base.ranked_candidates[0].composite_score,
      (base.ranked_candidates[0].composite_score, boosted.ranked_candidates[0].composite_score))
# a candidate with NO matching prior (Sindh) must not be boosted by a Punjab prior
unrelated = run_fusion([
    mk_metadata(*KARACHI, conf=0.5),
    PipelineOutput("ocr", ran=True, candidates=[], region_priors=[
        RegionPrior("Punjab", confidence=1.0, source="x", evidence="x")
    ]),
])
check("t6_prior_is_not_a_filter_on_unrelated_region",
      abs(unrelated.ranked_candidates[0].composite_score - base.ranked_candidates[0].composite_score) < 1e-6)

# --- Test 7: top-5 cap enforced with more than 5 distinct locations --------
spread_out = []
coords7 = [(31.5, 74.3), (24.8, 67.0), (33.6, 73.0), (34.0, 71.5), (29.4, 71.7), (25.4, 68.4), (30.2, 71.4)]
for i, (lat, lon) in enumerate(coords7):
    spread_out.append(mk_metadata(lat, lon, conf=0.5 + i * 0.01))
r7 = run_fusion(spread_out)
check("t7_top5_cap", len(r7.ranked_candidates) == 5, len(r7.ranked_candidates))
check("t7_ranks_1_to_5", [c.rank for c in r7.ranked_candidates] == [1, 2, 3, 4, 5])

# --- Test 8: completely empty input doesn't crash ---------------------------
r8 = run_fusion([])
check("t8_empty_no_crash", r8.ranked_candidates == [])
check("t8_pipeline_status_all_false", not any(r8.pipeline_status.values()), r8.pipeline_status)

r8b = run_fusion([PipelineOutput.unavailable("metadata"), PipelineOutput.unavailable("ocr"),
                   PipelineOutput.unavailable("visual")])
check("t8b_all_unavailable_no_crash", r8b.ranked_candidates == [])

# --- Test 9: approximate_province sanity -----------------------------------
from pakgeo.fusion.geo_utils import approximate_province
check("t9_lahore_is_punjab", approximate_province(*LAHORE) == "Punjab")
check("t9_karachi_is_sindh", approximate_province(*KARACHI) == "Sindh")
check("t9_delhi_is_none", approximate_province(*DELHI) is None)

# --- Test 10: tampered_region_ocr_exclusion passes through from Pipeline 2 -
r10 = run_fusion([PipelineOutput("ocr", ran=True, candidates=[], regions_excluded=True)])
check("t10_exclusion_flag_passthrough", r10.tampered_region_ocr_exclusion is True)

# --- Test 11: calibrated exact-spot street match (design note 6) ------------
ocr_word = PipelineOutput("ocr", ran=True, candidates=[LocationCandidate(24.86, 67.01, 1.0, "OCR_OSM_LANDMARK", "word")])
strong = PipelineOutput("visual", ran=True, candidates=[LocationCandidate(24.8616, 67.0289, 0.96, "VISUAL_PLACE_MATCH", "m", radius_km=0.1)])
weak = PipelineOutput("visual", ran=True, candidates=[LocationCandidate(24.8616, 67.0289, 0.52, "VISUAL_PLACE_MATCH", "m", radius_km=0.25)])
r11 = run_fusion([ocr_word, strong])
check("t11_strong_place_match_ranks_first", round(r11.ranked_candidates[0].coords[0], 4) == 24.8616, r11.ranked_candidates[0].coords)
check("t11_floor_value", abs(r11.ranked_candidates[0].composite_score - 0.576) < 1e-3, r11.ranked_candidates[0].composite_score)
r11b = run_fusion([ocr_word, weak])
check("t11b_weak_place_match_unchanged", abs(r11b.ranked_candidates[1].composite_score - 0.30 * 0.52) < 1e-3,
      [c.composite_score for c in r11b.ranked_candidates])
geoclip = PipelineOutput("visual", ran=True, candidates=[LocationCandidate(24.8616, 67.0289, 0.96, "VISUAL_GEOCLIP", "g")])
check("t11c_other_visual_sources_unchanged", run_fusion([geoclip]).ranked_candidates[0].composite_score <= 0.30)

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
