# PAKGEO: Geolocation Engine — Formal Algorithm Specification
### FYP Milestone 2 — Digital Forensics Desktop Application

---

## 1. Overview

**PAKGEO** is a multi-pipeline geolocation engine designed for forensic image analysis, scoped to the geographic extent of Pakistan. It receives an input image (and associated forensic metadata) from the upstream Forensics Engine and produces a ranked set of candidate geographic locations with confidence scores and supporting evidence chains.

The engine is architected around three parallel, independently-scored pipelines that are fused at a final reasoning stage. This design is grounded in the principle of **abductive constraint satisfaction**: each pipeline contributes geographic constraints that, in combination, narrow the candidate location space progressively.

---

## 2. Input Interface

The Geolocation Engine receives the following from the Forensics Engine:

| Input | Description |
|---|---|
| `I` | The raw input image |
| `I_mask` | Binary mask of regions flagged as potentially tampered (from ELA, PRNU, etc.) |
| `M` | Extracted metadata dictionary (EXIF, XMP, IPTC fields) |

---

## 3. System Architecture: Three Parallel Pipelines

```
                         ┌─────────────────────────────────┐
                         │        INPUT IMAGE (I)          │
                         └──────────────┬──────────────────┘
                                        │
              ┌─────────────────────────┼─────────────────────────┐
              │                         │                         │
              ▼                         ▼                         ▼
   ┌──────────────────┐     ┌───────────────────────┐  ┌─────────────────────┐
   │  PIPELINE 1:     │     │  PIPELINE 2:          │  │  PIPELINE 3:        │
   │  Metadata        │     │  OCR + Gazetteer      │  │  Visual Embedding   │
   │  Extraction      │     │  Lookup               │  │  + Satellite Match  │
   └────────┬─────────┘     └───────────┬───────────┘  └──────────┬──────────┘
            │                           │                          │
            ▼                           ▼                          ▼
   ┌──────────────────┐     ┌───────────────────────┐  ┌─────────────────────┐
   │  Location Set    │     │  Location Set L2      │  │  Location Set L3    │
   │  L1 + Scores     │     │  + Scores             │  │  + Scores           │
   └────────┬─────────┘     └───────────┬───────────┘  └──────────┬──────────┘
            │                           │                          │
            └─────────────────┬─────────────────────┘             │
                              └──────────────────────┬────────────┘
                                                     ▼
                                        ┌─────────────────────────┐
                                        │   FUSION & HIERARCHICAL │
                                        │   REASONING MODULE      │
                                        └────────────┬────────────┘
                                                     │
                                                     ▼
                                        ┌─────────────────────────┐
                                        │  RANKED CANDIDATE LIST  │
                                        │  with Evidence Chains   │
                                        └─────────────────────────┘
```

---

## 4. Pipeline 1: Metadata Extraction

### 4.1 Purpose
Extract any geographic signals embedded in the image's metadata.

### 4.2 Algorithm

```
FUNCTION MetadataPipeline(M):

  L1 = {}   // location candidate set with confidence scores

  // Step 1: Direct GPS extraction
  IF M contains {GPS_Latitude, GPS_Longitude}:
    coords = parse_dms_to_decimal(M.GPS_Latitude, M.GPS_Longitude)
    IF coords within Pakistan bounding box [23.5°N–37°N, 60.5°E–77.5°E]:
      L1.add(coords, confidence=0.95, source="EXIF_GPS")

  // Step 2: Timezone inference
  IF M contains {DateTimeOriginal, OffsetTimeOriginal}:
    tz_offset = M.OffsetTimeOriginal  // e.g., "+05:00" → Pakistan Standard Time
    IF tz_offset == "+05:00":
      L1.add_prior("Pakistan", confidence=0.60, source="TIMEZONE")

  // Step 3: Device / Camera model lookup
  IF M contains {Make, Model, Software}:
    device_region = lookup_device_market_region(M.Make, M.Model)
    // e.g., certain firmware strings are region-specific
    IF device_region overlaps Pakistan:
      L1.add_prior(device_region, confidence=0.40, source="DEVICE_REGION")

  // Step 4: Image editing software locale
  IF M contains {Software}:
    locale = extract_locale_from_software_string(M.Software)
    IF locale in {"ur", "ur-PK", "en-PK"}:
      L1.add_prior("Pakistan", confidence=0.45, source="LOCALE")

  RETURN L1
```

### 4.3 Design Notes
- GPS coordinates, when present and unmodified, are treated as high-confidence anchors.
- Metadata signals are weighted inversely to how easily they can be fabricated or stripped. GPS receives the highest weight; software strings the lowest.
- The Pakistan bounding box filter ensures the engine stays within scope.

---

## 5. Pipeline 2: OCR + Anti-Counterintelligence Gazetteer Lookup

### 5.1 Purpose
Extract visible text from the image and map it to known Pakistani geographic entities. Text in tampered regions is excluded to prevent deliberate misdirection.

### 5.2 Algorithm

```
FUNCTION OCRGazetteerPipeline(I, I_mask):

  // Step 1: Mask tampered regions before OCR
  I_safe = apply_mask(I, I_mask, fill="black")
  // Masked-out pixels will not be read by the OCR engine

  // Step 2: Multi-script OCR
  text_regions = OCR_engine.detect_and_extract(I_safe, scripts=["Urdu", "English", "Arabic"])
  // Returns list of (bounding_box, text_string, script, confidence)

  // Step 3: Hierarchical entity classification
  ALL_ENTITIES = []
  FOR EACH (bbox, text, script, ocr_conf) IN text_regions:

    entity = NER_classify(text, context="Pakistan_geography")
    // Classifies into: CITY, DISTRICT, PROVINCE, LANDMARK, ROAD_NAME,
    //                  PHONE_PREFIX, POSTAL_CODE, INSTITUTION, NONE

    IF entity.type != NONE:
      ALL_ENTITIES.append({
        text: text,
        entity_type: entity.type,
        raw_confidence: ocr_conf * entity.classification_confidence
      })

  // Step 4: Gazetteer lookup with fuzzy matching
  L2 = {}
  FOR EACH entity IN ALL_ENTITIES:

    matches = gazetteer.lookup(entity.text, fuzzy_threshold=0.85,
                               scope="Pakistan",
                               entity_type=entity.entity_type)
    // Gazetteer sources: GeoNames Pakistan dump + OSM Pakistan extract

    FOR EACH match IN matches:
      weight = compute_entity_weight(entity.entity_type)
      // Weights (descending): LANDMARK > POSTAL_CODE > PHONE_PREFIX >
      //                        CITY > DISTRICT > PROVINCE > ROAD_NAME

      L2.add_or_update(
        location = match.coords,
        confidence = entity.raw_confidence * weight * match.gazetteer_score,
        source = f"OCR_{entity.entity_type}",
        evidence = entity.text
      )

  // Step 5: Phone number and postal code geo-inference
  phone_numbers = extract_phone_numbers(text_regions)
  FOR EACH phone IN phone_numbers:
    region = pakistan_telecom_prefix_map.lookup(phone.prefix)
    // e.g., 042 → Lahore, 021 → Karachi, 051 → Islamabad
    IF region:
      L2.add_prior(region, confidence=0.70, source="PHONE_PREFIX",
                   evidence=phone.full_number)

  RETURN L2
```

### 5.3 Design Notes
- Masking tampered regions before OCR is a forensically important step: evidence extracted from an edited region (e.g., a planted street sign) constitutes deliberate counterintelligence and must be excluded.
- Multi-script support is essential for Pakistan, where signage commonly mixes Urdu (Nastaliq), English, and occasionally Arabic.
- The entity weight hierarchy reflects how location-specific each entity type typically is. A postal code or phone prefix is far more geographically discriminating than a province name.

---

## 6. Pipeline 3: Visual Embedding and Satellite Matching

### 6.1 Purpose
Match the visual content of the image against a pre-indexed database of Pakistan satellite imagery (Sentinel-2) and street-level reference imagery using a CLIP-based embedding model.

### 6.2 Sub-stage A: Coarse Satellite Matching

```
FUNCTION VisualEmbeddingPipeline_CoarseStage(I, I_mask):

  // Step 1: Locatability estimation
  // Before expensive retrieval, estimate how geo-discriminative the image is.
  // Inspired by GeoReasoner / GAEA; low-locatability images (featureless interiors,
  // close-up textures) are flagged with reduced confidence multiplier.
  locatability_score = locatability_estimator.predict(I)
  // Returns float in [0, 1]; low scores warn the analyst

  // Step 2: Terrain and environment feature extraction (macro-level)
  // Inspired by LocationAgent's Environmental Module
  env_features = extract_environment_features(I):
    - vegetation_type      // sparse scrub, irrigated fields, forested hills, etc.
    - terrain_type         // mountainous (north Pakistan), plains (Punjab/Sindh),
                           // semi-arid (Balochistan), coastal (Makran)
    - climate_zone         // using Koppen-Geiger zone inference
    - sky_light_conditions // time-of-day estimate; corroborates metadata

  geographic_prior = map_env_features_to_region(env_features, scope="Pakistan")
  // Returns rough region prior: e.g., P(Punjab)=0.45, P(KPK)=0.30, etc.

  // Step 3: CLIP embedding extraction
  image_embedding = CLIP_encoder.encode(I)
  // Encoder: GeoCLIP-compatible or SigLIP (SigLIP preferred per RAG-based
  // geolocation literature for superior visual similarity retrieval)

  // Step 4: Retrieve top-N candidates from satellite index
  // The satellite index is built offline from Sentinel-2 tiles over Pakistan,
  // encoded with the same CLIP encoder.
  TOP_N = 10
  satellite_candidates = satellite_index.query(
    embedding = image_embedding,
    top_k = TOP_N,
    geographic_filter = geographic_prior  // bias retrieval toward likely regions
  )
  // Returns list of (tile_id, lat, lon, similarity_score)

  RETURN satellite_candidates, locatability_score
```

### 6.3 Sub-stage B: Fine-Grained Re-ranking

```
FUNCTION VisualEmbeddingPipeline_FineStage(I, satellite_candidates):

  // Triggered for the top-K candidates (default K=3) when locatability_score > 0.5

  L3 = {}
  FOR EACH candidate IN satellite_candidates[:K]:

    // Step 1: Fetch reference imagery for the candidate location
    // Uses OSM-derived street-level thumbnails and aerial reference tiles
    reference_images = reference_db.fetch_nearby(
      lat = candidate.lat,
      lon = candidate.lon,
      radius_m = 500,
      max_images = 20
    )

    // Step 2: Fine-grained visual comparison
    ref_embeddings = [CLIP_encoder.encode(img) for img in reference_images]
    similarity_scores = cosine_similarity(image_embedding, ref_embeddings)
    best_fine_score = max(similarity_scores)

    // Step 3: Infrastructure feature matching (meso-level)
    // Inspired by LocationAgent's Infrastructure Module
    infra_match_score = match_infrastructure_features(
      query_image = I,
      reference_images = reference_images,
      features = ["architectural_style", "road_type", "signage_style",
                  "utility_infrastructure"]
    )

    combined_score = 0.6 * best_fine_score + 0.4 * infra_match_score

    L3.add(
      location = (candidate.lat, candidate.lon),
      confidence = combined_score * locatability_score,
      source = "VISUAL_SATELLITE_MATCH",
      evidence = f"Satellite tile {candidate.tile_id}, fine score={combined_score:.3f}"
    )

  RETURN L3
```

### 6.4 Design Notes
- The two-stage coarse-then-fine approach is computationally efficient: the full satellite index is searched at coarse resolution, and expensive fine-grained comparison is reserved for the top candidates only. This is consistent with hierarchical retrieval patterns found across the literature (PIGEON, GeoCLIP, LocationAgent).
- The **locatability estimator** is a lightweight classifier that assesses whether an image contains discriminating visual geography at all. This prevents the system from producing false high-confidence results on, e.g., indoor forensic images.
- **Geographic prior from environment features** is used to bias the satellite retrieval, not hard-filter it. This guards against missing edge cases where environmental signals are misleading.

---

## 7. Fusion and Hierarchical Reasoning Module

### 7.1 Purpose
Combine evidence from all three pipelines into a unified candidate ranking, producing interpretable, evidence-backed location estimates.

### 7.2 Fusion Algorithm

```
FUNCTION FusionAndReasoning(L1, L2, L3, locatability_score):

  // Step 1: Normalize all candidate sets to a common coordinate space
  // Cluster nearby coordinates within 1 km radius into single candidates
  ALL_CANDIDATES = cluster_and_merge(L1 ∪ L2 ∪ L3, radius_km=1.0)

  // Step 2: Evidence-weighted scoring
  // Each candidate receives a composite score based on which pipelines
  // contributed evidence and the quality of that evidence.
  FOR EACH candidate c IN ALL_CANDIDATES:

    w_meta   = 0.35 if c.has_source("EXIF_GPS")         else
               0.20 if c.has_source("TIMEZONE/LOCALE")  else 0.0
    w_ocr    = 0.35 if c.has_source("OCR_*")            else 0.0
    w_visual = 0.30 if c.has_source("VISUAL_*")         else 0.0
    // Weights sum to 1.0 when all three pipelines contribute.
    // If a pipeline is absent, remaining weights are redistributed.

    c.composite_score = (
      w_meta   * c.meta_confidence   +
      w_ocr    * c.ocr_confidence    +
      w_visual * c.visual_confidence
    ) * locatability_score

  // Step 3: Hierarchical constraint tightening
  // Sort candidates by composite score; apply Pakistan-region consistency check
  SORTED = sort_descending(ALL_CANDIDATES, key="composite_score")

  FOR EACH candidate c IN SORTED:
    // Remove candidates that fail basic geographic consistency
    IF NOT in_pakistan_bounds(c.coords):
      discard(c)
    IF c.composite_score < MINIMUM_CONFIDENCE_THRESHOLD (e.g., 0.15):
      discard(c)

  // Step 4: Build evidence chain for top candidates
  TOP_RESULTS = SORTED[:5]
  FOR EACH c IN TOP_RESULTS:
    c.evidence_chain = build_evidence_chain(c)
    // Human-readable summary of what each pipeline contributed,
    // e.g., "OCR detected 'Lahore' on street sign (conf 0.87);
    //        Phone prefix 042 → Lahore (conf 0.70);
    //        Satellite match: Gulberg tile PK_LHR_023 (conf 0.64)"

  RETURN TOP_RESULTS
```

### 7.3 Design Notes
- The weight structure prioritises metadata GPS (highest) and OCR evidence alongside visual matching. This reflects the forensic principle that hard evidence (a GPS coordinate or named place from text) is more reliable than soft evidence (visual similarity), unless the hard evidence has been tampered with.
- Evidence chains are a critical output for an intelligence-use case — analysts must be able to understand *why* the system suggested a location, not just receive coordinates.
- The locatability multiplier is applied globally, which has the effect of reducing overall confidence when the image is inherently ambiguous. This ensures analysts are not misled by artificially confident outputs.

---

## 8. Output Specification

```
OUTPUT: GeolocationResult {

  ranked_candidates: [
    {
      rank:             1,
      coordinates:      {lat: float, lon: float},
      estimated_radius: float (km),  // uncertainty bubble
      composite_score:  float [0,1],
      admin_levels: {
        province:  string,
        district:  string,
        city:      string (if determinable)
      },
      evidence_chain:   [string],   // human-readable evidence list
      pipeline_contributions: {
        metadata: float,
        ocr:      float,
        visual:   float
      }
    },
    ... (up to 5 candidates)
  ],

  locatability_score:   float [0,1],
  tampered_region_flag: bool,         // from I_mask; warns if OCR exclusions occurred
  pipeline_status: {
    metadata_ran:  bool,
    ocr_ran:       bool,
    visual_ran:    bool
  }
}
```

---

## 9. Design Decisions Grounded in Literature

| Design Choice | Justification from Research |
|---|---|
| **Three parallel pipelines, not one** | Reduces single-point failure; each modality contributes independent evidence. Consistent with LocationAgent's multi-module design (Li et al., 2026) |
| **Masking tampered regions before OCR** | Forensic counterintelligence protection. Unique contribution of this system vs. standard geolocalization |
| **Locatability estimation prior to retrieval** | Inspired by GeoReasoner / GAEA; prevents false-high-confidence outputs on non-geolocalizable images |
| **Environment features → geographic prior** | Consistent with LocationAgent's Environmental Module; narrows satellite retrieval to likely regions before embedding search |
| **Coarse-then-fine satellite retrieval** | Computationally tractable; mirrors PIGEON and RAG-based geolocation approaches (Bıçakçı et al., 2025) |
| **SigLIP as CLIP variant** | RAG-based geolocation benchmarks (Bıçakçı et al., 2025) show SigLIP outperforms OpenAI CLIP and StreetCLIP on image retrieval tasks |
| **Phone prefix / postal code lookup** | Pakistan-specific; PTL prefix map is a highly discriminating, low-ambiguity signal for urban location |
| **Multi-script OCR (Urdu + English)** | Pakistan signage is bilingual; Urdu-only or English-only OCR misses significant evidence |
| **Evidence chains in output** | Required for forensic/intelligence use; analysts need justification, not just coordinates (inspired by LocationAgent, GAEA) |
| **OSM + GeoNames as gazetteer** | Free, offline-capable, comprehensive Pakistan coverage; OSM Pakistan extract contains named roads, landmarks, districts |

---

## 10. Offline vs. Online Operation Modes

The engine supports two operation modes relevant to intelligence environments:

**Online mode**: Gazetteer lookups may query live GeoNames/Nominatim APIs; satellite reference imagery fetched on-demand.

**Offline mode** (air-gapped deployment): All indices pre-built and stored locally:
- Sentinel-2 Pakistan CLIP index (pre-built, ~tens of GB depending on resolution)
- GeoNames Pakistan dump + OSM Pakistan extract (offline gazetteer)
- PTL phone prefix map (static table)
- Reference imagery database (pre-fetched for major Pakistani cities)

---

## 11. Pakistan-Specific Scope Notes

- **Bounding box filter**: All candidates outside [23.5°N–37°N, 60.5°E–77.5°E] are rejected.
- **Regional priors from environment features**: Satellite imagery character differs significantly between Punjab plains, Sindh delta, Balochistan plateau, KPK mountains, and GB/AJK terrain — this is leveraged in environmental feature mapping.
- **Script handling**: Urdu text in Nastaliq script is primary; English transliterations of Pakistani place names are common and handled with fuzzy matching.
- **Dataset**: Sentinel-2 (10m resolution, freely available) is used for the satellite index. Higher-resolution commercial imagery may be substituted if available to the agency.

---

*Document prepared for FYP Milestone 2 — Algorithm Formalization*
*PAKGEO Geolocation Engine v1.0*
