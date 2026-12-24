# Pipeline 2 -- OCR + Gazetteer

    from pakgeo.pipeline2 import run_ocr_gazetteer_pipeline
    result = run_ocr_gazetteer_pipeline(image_bgr, tamper_mask)   # tamper_mask from the Forensics Engine handoff
    result["point_candidates"]   # list[LocationCandidate] -- CITY/DISTRICT/PROVINCE/LANDMARK matches
    result["region_priors"]      # list[RegionPrior] -- landline-phone-derived city priors (Section 5, Step 5)
    result["notes"]              # mobile numbers seen, unresolved postal codes, unmatched road names, etc.
    result["ocr_detections"]     # raw OCR output, for an analyst UI to draw boxes with

## Setup

    pip install paddleocr paddlepaddle rapidfuzz geonamescache

Model weights download on first use from HuggingFace / ModelScope / AIStudio / PaddleOCR's
own BOS bucket. If none of those are reachable, `run_ocr_gazetteer_pipeline` returns
`ran: False` with an explanatory note instead of crashing -- verified against the real
(network-blocked) library in this sandbox, not simulated.

## Where this deviates from the architecture doc, and why

1. **"PaddleOCR-VL" is the wrong tool.** Reading the installed library's source: PaddleOCR-VL
   is Baidu's document-layout-parsing pipeline (headers/footers/tables/figures), built for
   scanned document pages -- not scene text in a photograph. The standard PaddleOCR
   detect+recognise pipeline is used instead; it's the correct general-purpose OCR for a
   street sign or shopfront.
2. **Multi-script OCR is two passes, not one.** PaddleOCR's `lang="ur"` and `lang="ar"`
   load the *same* underlying recognition model (confirmed in `paddleocr/_utils/langs.py`:
   both fall in the Arabic-script bucket, along with Persian/Pashto/Sindhi/Balochi). Getting
   Urdu + English + Arabic per the spec needs `lang="en"` and `lang="ur"` run separately,
   with detections merged by IoU (higher-confidence pass wins on overlapping boxes).
3. **Step 3 (NER) is merged with Step 4 (gazetteer lookup).** The spec assumes a trained
   "Pakistan geography NER model" classifies text before the gazetteer is consulted. No such
   model exists publicly. Structurally-recognisable types (phone numbers, postal codes, road/
   institution keywords) are classified by pattern; everything else is classified by asking
   the gazetteer what it matched (a match against "Lahore" tells you it's a CITY -- you don't
   need a separate model to know that). See `ner_classifier.py`.
4. **INSTITUTION has no place in the spec's weight hierarchy.** Section 5 orders
   `LANDMARK > POSTAL_CODE > PHONE_PREFIX > CITY > DISTRICT > PROVINCE > ROAD_NAME` but never
   mentions where INSTITUTION sits. Placed between LANDMARK and POSTAL_CODE in
   `ocr_gazetteer_pipeline.py: ENTITY_WEIGHTS`.
5. **Phone-prefix geo-inference only applies to landlines.** Pakistani mobile numbers
   (03XX-XXXXXXX) are allocated by carrier nationwide, not by city -- using a mobile prefix
   for geolocation would be actively wrong. See `common/telecom.py`.
6. **Postal codes are detected but not resolved.** The web sources found for Pakistan's
   digit-range-to-region mapping were low-quality and contradicted each other. Rather than
   ship a guess, postal codes are recognised (for entity classification) but not geo-resolved.
7. **The gazetteer is a stand-in.** `common/pk_gazetteer_data.py` uses `geonamescache` (370
   real Pakistani populated places) plus a small hand-curated set of provinces and named
   landmarks -- not the real GeoNames Pakistan dump + OSM Pakistan extract the spec calls for
   (geonames.org and OSM mirrors are outside this sandbox's network allowlist).
   `common/gazetteer.py: load_geonames_tsv()` is ready to ingest the real dump once downloaded.

## A real fuzzy-matching bug found and fixed during testing

`rapidfuzz.fuzz.WRatio` initially matched the text "City Hospital" to the town "Thal" at a
0.90 score, purely because "Thal"'s alt-name "tal" is a literal letter-run inside "hospi**tal**".
Short place names are systematically vulnerable to this. Fixed with a plausibility guard
(`gazetteer.py: _plausible_match`): a match is only accepted if the candidate name appears as
a whole word in the query, or the two strings are close in length (ratio >= 0.6). Covered by
`tests/test_pipeline2.py` (test 9) so it can't silently regress.
