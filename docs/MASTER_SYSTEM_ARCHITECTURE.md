# MASTER SYSTEM ARCHITECTURE
## Digital Forensics & Geolocation Desktop Application
### FYP Milestone 2 — Full System Specification

---

## SECTION 0: SYSTEM-LEVEL OVERVIEW

The application consists of two sequentially connected engines:

```
                    ┌──────────────────────────────────────────────────────┐
                    │              INPUT IMAGE                             │
                    │   (Upload / Video Frame Extract)                    │
                    └──────────────────────┬───────────────────────────────┘
                                           │
                                           ▼
                    ┌──────────────────────────────────────────────────────┐
                    │              PRE-PROCESSING LAYER                    │
                    │  Format normalise → decode to RGB pixel array        │
                    │  Cache decompressed image for all modules            │
                    └──────────────────────┬───────────────────────────────┘
                                           │
                    ╔══════════════════════╧══════════════════════════════╗
                    ║              ENGINE 1: FORENSICS ENGINE             ║
                    ║                                                     ║
                    ║  ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐ ║
                    ║  │  ELA    │ │  PRNU   │ │ AI-GEN  │ │  META   │ ║
                    ║  │(AECH)   │ │(CASTLE*)│ │(CC-MAD) │ │ (MEXA)  │ ║
                    ║  └────┬────┘ └────┬────┘ └────┬────┘ └────┬────┘ ║
                    ║       │           │            │            │      ║
                    ║  ┌────▼───────────▼────────────▼────────────▼───┐ ║
                    ║  │      STEGO: CASTLE (Steganalysis Module)      │ ║
                    ║  └─────────────────────────┬─────────────────────┘ ║
                    ║                            │                       ║
                    ║  ┌─────────────────────────▼─────────────────────┐ ║
                    ║  │   CONSOLIDATED RESULTS ENGINE (Gap X3 Fusion) │ ║
                    ║  │   Merge signals, score confidence per module   │ ║
                    ║  └─────────────────────────┬─────────────────────┘ ║
                    ╚════════════════════════════╪════════════════════════╝
                                                 │
                         TWO HANDOFFS TO ENGINE 2:
                         (A) tamper_mask  ──────────────────────────────────┐
                         (B) metadata_report ──────────────────────────────┐│
                                                 │                         ││
                    ╔════════════════════════════╪═════════════════════════╪╪╗
                    ║          ENGINE 2: GEOLOCATION ENGINE               ││║
                    ║                                                      ││║
                    ║  ┌──────────────┐ ┌──────────────┐ ┌─────────────┐ ││║
                    ║  │  METADATA    │◄┘ │  OCR +      │◄┘│  VISUAL    │ ││║
                    ║  │  PIPELINE    │   │  GAZETTEER  │  │  EMBEDDING │ ││║
                    ║  │  (from Meta  │   │  PIPELINE   │  │  PIPELINE  │ ││║
                    ║  │   handoff)   │   │(mask-gated) │  │ (Satellite)│ ││║
                    ║  └──────┬───────┘   └──────┬──────┘  └─────┬──────┘ ║
                    ║         │                  │                │        ║
                    ║  ┌──────▼──────────────────▼────────────────▼──────┐ ║
                    ║  │        FUSION & HIERARCHICAL REASONING MODULE   │ ║
                    ║  └─────────────────────────┬───────────────────────┘ ║
                    ╚════════════════════════════╪════════════════════════╝
                                                 │
                    ┌────────────────────────────▼──────────────────────────┐
                    │                  FORENSIC REPORT                      │
                    │  Per-module findings + Geolocation + Confidence        │
                    └───────────────────────────────────────────────────────┘
```

*Note: "CASTLE" in the diagram refers to the steganalysis module. "PRNU" refers to the sensor fingerprinting module. The label mapping from old concept diagram → final algorithm names is provided in Section 1.*

---

## SECTION 1: MODULE NAME REGISTRY

| Old Diagram Label | Final Algorithm Name | Acronym |
|---|---|---|
| ELA — Error Level Analysis | Adaptive ELA with Compression History Estimation | **AECH-ELA** |
| Sensor FP — Camera Fingerprinting | PRNU-based PAD + Camera Attribution | **PRNU-PAD** |
| AI-gen — Synthetic Image Detection | Compression-Conditioned Multi-Cue AIGI Detector | **CC-MAD** |
| Metadata — EXIF/IPTC/XMP | Metadata Extraction & Cross-Anomaly Analysis | **MEXA** *(new)* |
| Stego — Steganography Detection | Cross-domain Adaptive Steganalysis with Texture-conditioned Localization and Cryptanalytic triagE | **CASTLE** |
| Consolidated Results Engine | Gap X3 Fused Verdict Layer | **Gap X3** |
| Crypto — Decrypt payload | Included within CASTLE Stage 6 (Cryptanalytic Triage) | *(part of CASTLE)* |
| Geolocation Pipeline | PAKGEO Geolocation Engine | **PAKGEO** |

---

## SECTION 2: PRE-PROCESSING LAYER

Runs once on input. All modules receive cached outputs — no module decompresses or re-reads the file independently.

```
FUNCTION preprocess(raw_input):

    // Step 1: Format detection & normalisation
    file_format = detect_format(raw_input)   // JPEG, PNG, WEBP, TIFF, RAW, video frame
    rgb_array   = decode_to_rgb(raw_input)   // canonical decompressed RGB pixel array
    
    // Step 2: Metadata extraction (before any pixel modification)
    // Full metadata extraction happens HERE for fidelity, then is also run
    // as a deeper MEXA analysis in the forensics engine.
    raw_metadata = extract_all_metadata(raw_input)
                   // EXIF, IPTC, XMP, container metadata, JFIF headers
    
    // Step 3: Cache
    cache = {
        "rgb_array"      : rgb_array,
        "raw_metadata"   : raw_metadata,
        "file_format"    : file_format,
        "original_bytes" : raw_input      // retained for CASTLE's byte-level analysis
    }
    
    RETURN cache
```

---

## SECTION 3: ENGINE 1 — FORENSICS ENGINE

The five modules (AECH-ELA, PRNU-PAD, CC-MAD, MEXA, CASTLE) run in the order shown below, with specific data dependencies between them. AECH-ELA must run first because it produces the `compression_history_report` that CC-MAD, CASTLE, and PRNU-PAD all consume.

### Execution Order & Dependencies

```
Step 1:  AECH-ELA runs first (no dependencies)
             ↓ produces: tamper_mask, compression_history_report
             
Step 2:  MEXA runs on raw_metadata (no pixel dependencies; can run in parallel with AECH-ELA)
             ↓ produces: metadata_report, metadata_anomaly_flags
             
Step 3a: PRNU-PAD runs (takes rgb_array, compression_history_report)
             ↓ produces: PAD_verdict, PCE_score, matched_camera
             
Step 3b: CC-MAD runs (takes rgb_array, compression_history_report, PAD_verdict)
             ↓ produces: aigi_verdict, aigi_confidence, branch_breakdown
             
Step 3c: CASTLE runs (takes rgb_array, compression_history_report)
             ↓ produces: stego_verdict, payload_map, extracted_payload, payload_classification
             
Step 4:  Gap X3 Fusion runs (takes all above outputs)
             ↓ produces: consolidated_forensic_report
             
Step 5:  HANDOFF to Geolocation Engine:
             → tamper_mask (from AECH-ELA)
             → metadata_report (from MEXA)
             → consolidated_forensic_report (for display in final report)
```

Steps 3a, 3b, 3c can run in parallel since they share the same inputs.

---

### 3.1 MODULE: AECH-ELA (Adaptive ELA with Compression History Estimation)

**Purpose:** Detect spatially localised image tampering (splicing, copy-paste, object removal) and estimate the JPEG compression history.

**Algorithm:** *[Provided in ELA.txt — reproduced here for completeness]*

The algorithm has 5 stages:
1. **Block Alignment Recovery** — finds the true 8×8 JPEG grid offset via DCT comb-strength maximisation.
2. **Compression History Fingerprinting** — detects up to 5 sequential JPEG compressions, estimating quality factor and confidence per hop by analysing DCT coefficient histogram periodicity.
3. **Multi-Reference Adaptive ELA** — instead of a single fixed recompression quality, re-saves at multiple quality factors informed by Stage 2, producing a weighted-average ELA map.
4. **Hop-Normalized Error Map** — converts raw ELA brightness into z-scores (standard deviations above baseline), where baseline is calibrated from clean images at matching compression histories.
5. **Mask Generation** — thresholds the z-map and applies morphological clean-up (open+close) to produce a binary `tamper_mask`.

**Outputs:**
- `tamper_mask`: Binary spatial map. Pixel = 1 means suspected edited region.
- `compression_history_report`: `{block_alignment_shift, estimated_hop_count, estimated_qf_sequence, z_map_max, z_map_mean}`

**Why this design:**
Standard single-QF ELA produces false positives on multiply-compressed images (the entire image "lights up" due to compression artefacts, not edits). The compression history estimation step is what allows the z-normalisation in Stage 4 to distinguish genuine edits from normal compression noise. This is the module's primary innovation over baseline ELA.

**Critical note on scope:** ELA is most effective on JPEG images. For PNG/WEBP inputs, compression history is absent and Stages 1–2 are skipped; Stage 3 defaults to a fixed QF set. The tamper_mask is still produced but with lower confidence.

---

### 3.2 MODULE: MEXA (Metadata Extraction & Cross-Anomaly Analysis) *(NEW — designed here)*

**Purpose:** Parse all embedded metadata fields, flag internal inconsistencies, and produce structured metadata for both the Forensic Report and the Geolocation Engine.

**Algorithm:**

```
FUNCTION run_mexa(raw_metadata, rgb_array):

    ----------------------------------------------------------------
    STAGE 1 — FULL METADATA EXTRACTION
    ----------------------------------------------------------------
    // Parse all available metadata namespaces
    exif_data  = parse_exif(raw_metadata)
        // Fields: Make, Model, Software, DateTime, DateTimeOriginal,
        //         DateTimeDigitized, OffsetTimeOriginal, GPS_Latitude,
        //         GPS_Longitude, GPS_Altitude, GPS_DateStamp,
        //         ExposureTime, FNumber, ISOSpeedRatings, FocalLength,
        //         Flash, Orientation, ImageWidth, ImageLength,
        //         ColorSpace, PixelXDimension, PixelYDimension,
        //         MakerNote, ThumbnailOffset, ThumbnailLength
    iptc_data  = parse_iptc(raw_metadata)
        // Fields: Caption, Keywords, City, Province-State,
        //         Country-PrimaryLocationName, Country-PrimaryLocationCode,
        //         DateCreated, TimeCreated, Writer-Editor, By-line
    xmp_data   = parse_xmp(raw_metadata)
        // Fields: CreateDate, ModifyDate, MetadataDate, CreatorTool,
        //         Rating, Label, Latitude, Longitude (from xmp:GPSCoordinates)
        //         History (edit history array — Lightroom, Photoshop, etc.)
    
    ----------------------------------------------------------------
    STAGE 2 — INTERNAL CONSISTENCY CHECKS (Anomaly Flagging)
    ----------------------------------------------------------------
    anomaly_flags = []
    
    // Check 2a: Timestamp consistency
    IF exif_data.DateTimeOriginal AND exif_data.DateTimeDigitized:
        delta = abs(exif_data.DateTimeOriginal - exif_data.DateTimeDigitized)
        IF delta > TIMESTAMP_TOLERANCE (e.g. 60 seconds):
            anomaly_flags.add("TIMESTAMP_MISMATCH: Original vs Digitized differ by {delta}s")
    
    IF xmp_data.ModifyDate AND exif_data.DateTimeOriginal:
        IF xmp_data.ModifyDate < exif_data.DateTimeOriginal:
            anomaly_flags.add("TIMESTAMP_IMPOSSIBLE: XMP ModifyDate predates capture time")
    
    // Check 2b: GPS-timezone consistency
    IF exif_data.GPS_Latitude AND exif_data.OffsetTimeOriginal:
        expected_offset = infer_timezone_from_gps(exif_data.GPS_Latitude, exif_data.GPS_Longitude)
        actual_offset   = parse_offset(exif_data.OffsetTimeOriginal)
        IF abs(expected_offset - actual_offset) > 60 minutes:
            anomaly_flags.add("GPS_TIMEZONE_MISMATCH: GPS coords suggest {expected_offset} but timezone is {actual_offset}")
    
    // Check 2c: Resolution consistency
    declared_w = exif_data.PixelXDimension
    declared_h = exif_data.PixelYDimension
    actual_w, actual_h = image_dimensions(rgb_array)
    IF declared_w != actual_w OR declared_h != actual_h:
        anomaly_flags.add("DIMENSION_MISMATCH: Declared {declared_w}x{declared_h}, actual {actual_w}x{actual_h}")
    
    // Check 2d: Thumbnail authenticity
    IF exif_data.ThumbnailOffset AND exif_data.ThumbnailLength:
        thumbnail = extract_thumbnail(raw_metadata, exif_data.ThumbnailOffset, exif_data.ThumbnailLength)
        thumb_hash  = perceptual_hash(thumbnail)
        main_hash   = perceptual_hash(rgb_array, size=thumbnail.size)
        IF hamming_distance(thumb_hash, main_hash) > PHASH_THRESHOLD (e.g. 20):
            anomaly_flags.add("THUMBNAIL_MISMATCH: Embedded thumbnail does not match main image")
            // This is a strong indicator of content replacement (splicing the image
            // body while leaving the original camera thumbnail intact, or vice versa)
    
    // Check 2e: Software trace vs. claimed originality
    IF exif_data.Software contains known_editing_software:
        // e.g. "Adobe Photoshop", "GIMP", "Snapseed", "Lightroom", "CapCut"
        anomaly_flags.add("EDITING_SOFTWARE_DETECTED: {exif_data.Software}")
    
    IF xmp_data.History AND len(xmp_data.History) > 0:
        anomaly_flags.add("XMP_EDIT_HISTORY_PRESENT: {len(xmp_data.History)} edit operations logged")
    
    // Check 2f: MakerNote vs. declared Make/Model
    IF exif_data.MakerNote:
        detected_make = parse_makernote_brand(exif_data.MakerNote)
        IF detected_make AND detected_make != exif_data.Make:
            anomaly_flags.add("MAKERNOTE_BRAND_CONFLICT: MakerNote implies {detected_make}, EXIF says {exif_data.Make}")
    
    // Check 2g: GPS altitude physical sanity
    IF exif_data.GPS_Altitude:
        IF exif_data.GPS_Altitude < -500 OR exif_data.GPS_Altitude > 9000:
            anomaly_flags.add("GPS_ALTITUDE_IMPLAUSIBLE: {exif_data.GPS_Altitude}m")
    
    ----------------------------------------------------------------
    STAGE 3 — STRUCTURED METADATA REPORT ASSEMBLY
    ----------------------------------------------------------------
    // Package fields for downstream consumption by both the
    // Forensic Report and the Geolocation Engine.
    
    metadata_report = {
        // ── Geolocation-relevant fields ──
        "gps_coords"         : parse_dms_to_decimal(exif_data.GPS_Latitude, exif_data.GPS_Longitude)
                               IF both fields present ELSE NULL,
        "gps_altitude"       : exif_data.GPS_Altitude,
        "timezone_offset"    : exif_data.OffsetTimeOriginal,
        "device_make"        : exif_data.Make,
        "device_model"       : exif_data.Model,
        "software"           : exif_data.Software,
        "iptc_city"          : iptc_data.City,
        "iptc_province"      : iptc_data["Province-State"],
        "iptc_country"       : iptc_data["Country-PrimaryLocationName"],
        "xmp_gps"            : xmp_data.GPSCoordinates IF present ELSE NULL,
        
        // ── Forensic-relevant fields ──
        "capture_time"       : exif_data.DateTimeOriginal,
        "modify_time"        : xmp_data.ModifyDate,
        "editing_software"   : exif_data.Software,
        "xmp_edit_history"   : xmp_data.History,
        "thumbnail_present"  : (exif_data.ThumbnailOffset IS NOT NULL),
        
        // ── Anomaly summary ──
        "anomaly_count"      : len(anomaly_flags),
        "anomaly_flags"      : anomaly_flags,
        "anomaly_severity"   : compute_severity(anomaly_flags)
                               // LOW / MEDIUM / HIGH based on flag types
    }
    
    RETURN metadata_report
```

**Outputs:**
- `metadata_report`: Structured dict for Geolocation Engine's metadata pipeline.
- `anomaly_flags`: List of detected inconsistencies for the Forensic Report.
- `anomaly_severity`: `LOW` / `MEDIUM` / `HIGH` — rolled up from flag types.

**Why this design:**
Metadata is the cheapest signal to compute and the richest in direct geographic information. The thumbnail mismatch check in particular is highly forensically valuable — it is a strong, low-false-positive indicator of image body replacement that no pixel-level technique can detect in isolation. Separating MEXA as an explicit named module (rather than leaving metadata as an implicit preprocessing step) ensures metadata anomalies are surfaced in the Forensic Report alongside pixel-level findings, and allows the geolocation engine to receive structured, validated metadata rather than a raw unverified EXIF dump.

---

### 3.3 MODULE: PRNU-PAD (PRNU-based Photo Response Non-Uniformity + Presentation Attack Detection)

**Purpose:** (A) Identify the source camera by matching sensor noise fingerprint against a reference database. (B) Detect whether the image has been passed through a diffusion/AI model (which destroys or synthesises PRNU patterns).

**Algorithm:** *[Provided in PRNU.txt]*

Key stages:
1. **Residual extraction** via wavelet denoising: `residual = image − WaveletDenoise(image)`
2. **Feature extraction** from residual:
   - Feature group A: Radial frequency band energies (8 bands, via 2D FFT) — shared utility function with CC-MAD's Branch B.
   - Feature group B: Inter-channel cross-correlations (R-G, G-B, R-B) — 3 values.
   - Combined feature vector: length 11.
3. **PCE test** against camera fingerprint database (Dresden Image Database reference fingerprints) — matches to known camera if PCE > threshold.
4. **PAD classification** via trained Random Forest (trained on Dresden images + AI-processed variants at 3 Stable Diffusion denoising strengths) → `REAL_CAMERA` / `AI_PROCESSED`.

**Key design note from the literature (PMC12737310):** The PMC review confirms that PRNU-based methods remain the legally accepted gold standard for device-level identification (>90% accuracy), while deep learning methods still lag at device level (~44–49% for >2 devices per model). Our choice of traditional PCE-based PRNU for identification, combined with a lightweight RF classifier for PAD detection, is therefore the correct balance for a forensic application — legally defensible for attribution, and ML-enhanced for AI detection.

**Critical limitation to acknowledge:** As the PMC review shows, even minor AI enhancement (e.g., Meitu beauty filters, camera built-in AI) can collapse PCE scores from ~63 to ~0.15. Our system handles this through the PAD verdict: when PCE is low but PAD says `AI_PROCESSED`, the system explicitly reports "possible AI processing that may have destroyed fingerprint" rather than a false negative.

**Dataset:** Dresden Image Database (74 devices, 25 camera models, 16,960 images). Freely available. The PRNU reference fingerprints are pre-computed offline per camera.

**Outputs:** `PAD_verdict` (`REAL_CAMERA` / `AI_PROCESSED`), `PAD_confidence`, `PCE_score`, `matched_camera`

---

### 3.4 MODULE: CC-MAD (Compression-Conditioned Multi-Cue AIGI Detector)

**Purpose:** Determine whether the image was AI-generated (diffusion model, GAN) rather than captured by a real camera.

**Algorithm:** *[Provided in AI_Gen.txt]*

Key stages:
1. **Dual preprocessing**: crop_view (224×224 centre crop) for Branches A/B; global resized view for Branch C.
2. **Branch A — MLEP (Multi-granularity Local Entropy Patterns)**: Entropy statistics (mean, std, skewness) at patch sizes 8, 16, 32px after pixel-shuffling (destroys semantic content, preserves statistical distribution). Output: 9-dim vector.
3. **Branch B — Frequency-Color Joint Probe**: (a) Radial FFT band energies — 8 values (reuses PRNU module's FFT utility); (b) Noise-Quantization Probe (CoDA-style): adds Gaussian noise, quantises, averages over 8 repetitions, computes residual statistics — 5 values. Output: 13-dim vector.
4. **Branch C — Foundation Model Attention-Pooled Embedding (TAP-style)**: Frozen CLIP ViT-L/14 backbone extracts patch tokens; a small learned attention pooling head (Tunable Attention Pooling) emphasises forensically relevant spatial regions. Only the TAP head is trained (thousands of parameters, not millions). Output: 2×D embedding.
5. **Compression context conditioning**: Appends `[hop_count, primary_qf, ela_residual]` from `compression_history_report` — this is the novel cross-engine contribution. The fusion classifier learns to recalibrate its score based on compression history.
6. **Calibrated Gradient-Boosted Ensemble**: Fuses all branches + compression context → temperature-scaled probability → verdict.

**Why this is defensible against "you're just using CLIP":** Only Branch C uses CLIP, and only as a frozen backbone (no fine-tuning). The TAP head (a few thousand parameters) is the only trained component in Branch C. Branches A and B require no training at all — they are hand-crafted statistical probes. The compression conditioning vector is a novel integration with the ELA module not present in any published AIGI detector. The Gradient-Boosted Ensemble itself requires training, but on a small feature vector (9+13+2D+3 numbers), not on raw images.

**Training data needed for CC-MAD:**
- Real images: any standard image dataset (ImageNet, COCO subsets)
- AI-generated: use publicly available sets — GenImage, AIGIBench test set, LAION-Aesthetics-generated subsets
- Re-compress at multiple QFs during training to teach the compression context signal

---

### 3.5 MODULE: CASTLE (Cross-domain Adaptive Steganalysis with Texture-conditioned Localization and Cryptanalytic triagE)

**Purpose:** Detect hidden payloads (steganographic data) embedded in the image, localise suspected embedding regions, attempt payload extraction, and classify what type of data was found.

**Algorithm:** *[Provided in crypto_algo.txt]*

Key stages:
1. **Dual-Domain Feature Extraction (SRM-lite + DCTR-lite)**: Spatial residuals via SRM high-pass filter bank (8 directional kernels); DCT residual histograms. These are algorithm-agnostic — they detect the statistical disturbance of steganographic embedding without knowing which algorithm was used.
2. **Texture-Complexity Map + Conditional Anomaly Scoring**: The core novel contribution. Instead of asking "is there an anomaly here?", asks "is there more noise-residual energy than this texture complexity would normally produce?" Adaptive steganography (HUGO, HILL, WOW, S-UNIWARD) all hide in high-texture regions, so this conditional normalisation is what makes the detection algorithm-agnostic.
3. **Compression-Context-Conditioned Classifier**: Appends `[hop_count, primary_qf]` from AECH-ELA's `compression_history_report`. The Gradient-Boosted Ensemble learns that heavily re-compressed images produce higher baseline anomaly scores, and recalibrates accordingly.
4. **Payload Localization Map**: Fuses global probability × local anomaly map → binary heatmap of suspected embedding regions.
5. **Localization-Guided Payload Extraction**: LSB-plane extraction restricted to high-confidence regions (not whole-image naive LSB dump) → reduces false-positive candidate streams.
6. **Cryptanalytic Triage**: Shannon entropy profile + chi-square randomness test + serial correlation + magic byte scan → classifies payload as `STRUCTURED_FILE` / `COMPRESSED_DATA` / `ENCRYPTED_OR_RANDOM` / `PLAINTEXT` / `INCONCLUSIVE`.

**Training data needed for CASTLE:**
- BOSSBase (10,000 images) + BOWS2 (10,000 images) — standard steganalysis benchmarks, freely available.
- Apply multiple adaptive algorithms (HUGO, HILL, WOW, S-UNIWARD) at embedding rates 0.1, 0.2, 0.4 bpp.
- Re-compress each at several QFs during training to teach compression conditioning.

---

### 3.6 MODULE: Gap X3 (Consolidated Fused Verdict Layer)

**Purpose:** Aggregate all five module outputs into a single coherent Forensic Report with cross-module consistency signals.

```
FUNCTION run_gap_x3(tamper_mask, compression_report, metadata_report,
                    prnu_output, ccmad_output, castle_output):

    ----------------------------------------------------------------
    STAGE 1 — CROSS-MODULE CONSISTENCY SIGNALS
    ----------------------------------------------------------------
    // Signal X1: AIGI × PRNU consistency
    x1_consistent = (ccmad_output.aigi_verdict == "AI_GENERATED"
                     AND prnu_output.PAD_verdict == "AI_PROCESSED")
                 OR (ccmad_output.aigi_verdict == "REAL"
                     AND prnu_output.PAD_verdict == "REAL_CAMERA")
    // Disagreement between CC-MAD and PRNU-PAD is flagged for analyst review.
    // They operate on entirely different feature spaces, so agreement raises
    // confidence; disagreement reveals a genuine ambiguity.
    
    // Signal X2: AIGI × STEGO carrier flag
    x2_ai_carrier = (ccmad_output.aigi_verdict == "AI_GENERATED"
                     AND castle_output.stego_verdict != "CLEAN")
    // AI-generated images used as steganographic carriers — a documented
    // emerging threat per SADBench (2026). Flagged as high priority.
    
    // Signal X3: PRNU × STEGO spatial overlap
    x3_prnu_stego_overlap = (prnu_output.PAD_verdict == "AI_PROCESSED"
                             AND castle_output.stego_verdict != "CLEAN")
    // Possible scenario: image was AI-edited to launder/embed a payload.
    
    // Signal X4: ELA × Metadata thumbnail conflict consistency
    x4_tampering_corroborated = (max(tamper_mask) > 0
                                  AND "THUMBNAIL_MISMATCH" in metadata_report.anomaly_flags)
    // Both ELA pixel-level and metadata structural evidence point to tampering.
    
    // Signal X5: Metadata anomaly × ELA localization
    x5_metadata_anomaly_with_edit = (metadata_report.anomaly_severity in ["MEDIUM", "HIGH"]
                                      AND max(tamper_mask) > 0)
    
    ----------------------------------------------------------------
    STAGE 2 — CONSOLIDATED VERDICT ASSEMBLY
    ----------------------------------------------------------------
    overall_manipulation_score = weighted_combination(
        ela_evidence    = (z_map_max / 10.0),           // normalised z-score
        metadata_flags  = (metadata_report.anomaly_count / 5.0),
        prnu_evidence   = (1.0 if PAD_verdict == "AI_PROCESSED" else 0.0),
        ccmad_evidence  = ccmad_output.aigi_confidence,
        stego_evidence  = castle_output.stego_probability,
        weights         = [0.25, 0.15, 0.20, 0.20, 0.20]
    )
    
    ----------------------------------------------------------------
    STAGE 3 — STRUCTURED REPORT GENERATION
    ----------------------------------------------------------------
    forensic_report = {
        // Per-module verdicts
        "ela_verdict"         : { "tamper_mask": tamper_mask,
                                   "compression_hops": compression_report.estimated_hop_count },
        "prnu_verdict"        : { "pad": prnu_output.PAD_verdict,
                                   "pce_score": prnu_output.PCE_score,
                                   "matched_camera": prnu_output.matched_camera },
        "aigi_verdict"        : { "verdict": ccmad_output.aigi_verdict,
                                   "confidence": ccmad_output.aigi_confidence,
                                   "branch_breakdown": ccmad_output.branch_breakdown },
        "metadata_verdict"    : { "anomaly_flags": metadata_report.anomaly_flags,
                                   "severity": metadata_report.anomaly_severity },
        "stego_verdict"       : { "verdict": castle_output.stego_verdict,
                                   "probability": castle_output.stego_probability,
                                   "payload_type": castle_output.payload_classification,
                                   "payload_map": castle_output.payload_map },
        
        // Cross-module signals
        "x1_aigi_prnu_consistent"      : x1_consistent,
        "x2_ai_carrier_flag"           : x2_ai_carrier,
        "x3_prnu_stego_overlap"        : x3_prnu_stego_overlap,
        "x4_tampering_corroborated"    : x4_tampering_corroborated,
        "x5_metadata_anomaly_with_edit": x5_metadata_anomaly_with_edit,
        
        // Overall
        "overall_manipulation_score"   : overall_manipulation_score,
        "analyst_priority_flags"       : filter_high_priority(x1..x5)
    }
    
    RETURN forensic_report
```

---

## SECTION 4: HANDOFF INTERFACE — FORENSICS → GEOLOCATION

This is the contract between the two engines. The Forensics Engine produces exactly these two objects for the Geolocation Engine:

```
HANDOFF_PACKAGE = {

    // (A) Tamper mask — from AECH-ELA
    "tamper_mask": binary_image_array,    // same dimensions as input image
                                           // 1 = suspected tampered pixel
                                           // Used by PAKGEO to exclude edited
                                           // regions from OCR

    // (B) Metadata report — from MEXA
    "metadata_report": {
        "gps_coords"      : (lat, lon) OR NULL,
        "gps_altitude"    : float OR NULL,
        "timezone_offset" : string (e.g. "+05:00") OR NULL,
        "device_make"     : string OR NULL,
        "device_model"    : string OR NULL,
        "software"        : string OR NULL,
        "iptc_city"       : string OR NULL,
        "iptc_province"   : string OR NULL,
        "iptc_country"    : string OR NULL,
        "xmp_gps"         : (lat, lon) OR NULL,
        "anomaly_flags"   : [string],     // geoloc engine uses these to
                                           // down-weight untrustworthy fields
        "anomaly_severity": "LOW"|"MEDIUM"|"HIGH"
    }
}
```

**Note on metadata trust:** If `anomaly_severity == "HIGH"` or if `"TIMESTAMP_IMPOSSIBLE"` or `"GPS_TIMEZONE_MISMATCH"` appear in `anomaly_flags`, the Geolocation Engine's Metadata Pipeline applies a trust penalty to GPS coordinates. Specifically, a GPS coordinate flagged with `GPS_TIMEZONE_MISMATCH` has its confidence score reduced from 0.95 to 0.55, reflecting that it may have been planted.

---

## SECTION 5: ENGINE 2 — PAKGEO GEOLOCATION ENGINE

*[Full algorithm specification in GeolocEngine_Algorithm_v1.md. Summarised here for integration context.]*

### 5.1 Three Parallel Pipelines

**Pipeline 1 — Metadata Pipeline:**
- Receives `metadata_report` from MEXA handoff.
- Extracts GPS, timezone, device locale, IPTC place fields.
- Applies trust penalties where MEXA flagged anomalies.
- Outputs: `L1` (location candidate set with confidence scores).

**Pipeline 2 — OCR + Gazetteer Pipeline:**
- Receives `tamper_mask` from AECH-ELA handoff; applies it to mask edited regions before OCR runs.
- PaddleOCR-VL (PP-OCRv5 / 0.9B) extracts text in Urdu (Nastaliq), English, Arabic.
- Named entity classification → gazetteer lookup (GeoNames Pakistan + OSM Pakistan extract).
- Pakistan-specific: PTL phone prefix map (021→Karachi, 042→Lahore, 051→Islamabad, etc.), postal code geo-inference.
- Outputs: `L2` (location candidate set with confidence scores and evidence strings).

**Pipeline 3 — Visual Embedding + Satellite Matching Pipeline:**
- Locatability estimator runs first; low-locatability images skip expensive retrieval.
- Environment feature extraction → geographic prior (Punjab/Sindh/KPK/Balochistan/GB priors).
- GeoCLIP encoder produces image embedding; FAISS index of Sentinel-2 Pakistan tiles queried for top-10 coarse matches.
- Fine-grained re-ranking on top-3 using reference imagery + infrastructure feature matching.
- Outputs: `L3` (location candidate set with confidence scores).

### 5.2 Fusion Module

Spatial clustering (1km radius) → evidence-weighted scoring (0.35 metadata / 0.35 OCR / 0.30 visual) → locatability multiplier → Pakistan bounding-box filter → evidence chain assembly → top-5 ranked candidates.

### 5.3 Output to Final Report

```
GeolocationResult = {
    ranked_candidates: [top 5 × {rank, coords, estimated_radius_km, 
                                  composite_score, admin_levels, 
                                  evidence_chain, pipeline_contributions}],
    locatability_score: float,
    tampered_region_ocr_exclusion: bool,    // true if any OCR regions were masked
    pipeline_status: {metadata_ran, ocr_ran, visual_ran}
}
```

---

## SECTION 6: FINAL FORENSIC REPORT

The report aggregates outputs from both engines into a single analyst-facing document:

```
FINAL_REPORT = {
    "image_summary"    : { filename, dimensions, format, filesize },
    "forensics"        : consolidated_forensic_report,       // from Gap X3
    "geolocation"      : GeolocationResult,                  // from PAKGEO
    "analyst_flags"    : high_priority_cross_engine_signals, // from Gap X3
    "confidence_summary": {
        "tampering_evidence"    : overall_manipulation_score,
        "ai_generation_likely"  : ccmad_output.aigi_confidence,
        "stego_present"         : castle_output.stego_probability,
        "geolocation_confidence": top_candidate.composite_score
    }
}
```

---

## SECTION 7: COHERENCE NOTES & DESIGN DECISIONS

### 7.1 Why AECH-ELA runs before everything else

AECH-ELA produces the `compression_history_report` consumed by CC-MAD, CASTLE, and PRNU-PAD for compression conditioning. It also produces the `tamper_mask` consumed by PAKGEO. It is the dependency root of the entire pipeline and must run first.

### 7.2 Why MEXA is a named module, not preprocessing

Three reasons. First, metadata anomalies (thumbnail mismatch, GPS-timezone conflict) are forensically important findings that must appear in the Forensic Report with their own section. Second, the metadata fields need to be validated and trust-scored before being passed to the Geolocation Engine — raw EXIF passed directly is unreliable. Third, naming it explicitly allows the Gap X3 fusion layer to use metadata anomaly count and severity as an independent signal alongside pixel-level evidence.

### 7.3 Why PRNU uses traditional PCE not a deep learning approach

The PMC review (Li & Law, 2025) shows definitively that while DL approaches excel at model-level identification (~97% accuracy), device-level DL accuracy drops to ~44% when more than 2 devices per model are present. Traditional PRNU-PCE consistently delivers >90% device-level accuracy and is **legally court-accepted** — critical for an intelligence application. Our hybrid approach (PCE for attribution + RF classifier for PAD detection) combines legal defensibility with AI detection capability.

### 7.4 Why CC-MAD uses a frozen CLIP backbone, not fine-tuning

Fine-tuning CLIP requires substantial GPU resources and a large, carefully curated AI-generated image dataset. The TAP (Tunable Attention Pooling) head — which is all we train — has a few thousand parameters and can be trained in hours on a modest GPU (CVPR 2026 paper shows TAP achieves state-of-the-art results with minimal training overhead). Using a frozen backbone also makes the system more robust to domain shift: the backbone's general visual representations are preserved.

### 7.5 Why CASTLE uses hand-crafted features + GBE rather than a CNN

SADBench (2026) shows that CNN-based steganalysis detectors trained on one embedding algorithm fail catastrophically when tested on another (Cross-Steganographic Mismatch / CSM problem). The SRM+DCTR feature space is algorithm-agnostic by design — it captures statistical anomalies in the image residual regardless of which steganographic algorithm produced them. The texture-conditioned anomaly normalisation is likewise algorithm-agnostic, exploiting the fact that all modern adaptive steganographic algorithms share the same high-texture embedding philosophy. The Gradient-Boosted Ensemble is then conditioned on compression history to further recalibrate per-image.

### 7.6 Why the geolocation engine masks edited regions before OCR

A sophisticated adversary may plant false geographic evidence in image regions they know will be read by a forensic tool — e.g., a faked street sign pasted over the real one. The AECH-ELA `tamper_mask` allows the OCR pipeline to explicitly ignore these regions. No published geolocation system does this; it is a genuine forensic contribution of our architecture.

### 7.7 Pakistan-specific considerations

- **PRNU fingerprint database:** The Dresden database is used for reference fingerprints. For Pakistani context, most images will not match any known camera in Dresden, so the PCE result will typically be "no match found" — which is handled gracefully (the PAD verdict still runs independently).
- **CC-MAD:** The compression conditioning handles Pakistani social media sharing patterns (WhatsApp, Snapchat re-compression is extremely common in Pakistan), making the system robust to the high compression hop counts typical of locally shared images.
- **CASTLE:** Adaptive steganographic tools are globally distributed; no Pakistan-specific adjustment needed.
- **MEXA:** IPTC fields may be in Urdu — the parser should handle UTF-8 strings. EXIF GPS coordinates are format-agnostic.
- **PAKGEO:** Fully Pakistan-scoped (see GeolocEngine_Algorithm_v1.md).

---

## SECTION 8: TRAINING REQUIREMENTS SUMMARY

| Module | Requires Training? | Training Data | Scale |
|---|---|---|---|
| AECH-ELA (all stages) | Partially | Clean JPEG images for BASELINE_TABLE calibration | ~1,000 images |
| MEXA | No | Rule-based only | — |
| PRNU-PAD (PCE stage) | No | Pre-compute fingerprints from Dresden DB | 74 camera devices |
| PRNU-PAD (RF classifier) | Yes | Dresden DB images + SD img2img augmented versions | ~5,000 images |
| CC-MAD Branch A | No | Statistical — no training | — |
| CC-MAD Branch B | No | Statistical + CoDA probe — no training | — |
| CC-MAD Branch C (TAP head only) | Yes | Real images + AI-generated images | ~10,000–50,000 |
| CC-MAD Fusion GBE | Yes | Same dataset as above, feature vectors | Same |
| CASTLE Stages 1–2 | Partially | Clean images for EXPECTED_RESIDUAL_TABLE | ~1,000 images |
| CASTLE Stage 3 GBE | Yes | BOSSBase + BOWS2 + multi-algo stego | ~20,000 images |
| PAKGEO FAISS index | Indexing only | Sentinel-2 Pakistan tiles | ~175,000 tiles |
| PAKGEO Locatability (zero-shot) | No | FAISS proxy — no training | — |
| PAKGEO OCR (PaddleOCR) | No | Pretrained weights | — |
| PAKGEO NER/Gazetteer | No | Rule-based + static tables | — |

---

## SECTION 9: OPEN RISKS & HONEST LIMITATIONS

| Risk | Module | Mitigation |
|---|---|---|
| ELA false positives on PNG/non-JPEG | AECH-ELA | Flag format; adjust confidence; skip compression history stages |
| PRNU destroyed by AI enhancement | PRNU-PAD | PAD verdict explicitly reports this; does not produce false negative |
| CC-MAD not trained on Pakistan-specific camera models | CC-MAD | Generic training is sufficient; AIGI detection is model-agnostic |
| CASTLE CSM sensitivity | CASTLE | Texture-conditioned features + compression conditioning partially address this |
| Sentinel-2 at 10m resolution is coarse | PAKGEO | Fine-stage re-ranking with reference imagery; acknowledged as scope limitation |
| No Pakistan-specific geolocation ground truth | PAKGEO | Evaluate on manually collected test set; quantitative results are pending |
| Modern AI cameras destroy PRNU | PRNU-PAD | Documented in PMC review; PAD classifier designed specifically for this |
| MEXA can only detect metadata, not absence | MEXA | If all metadata is stripped, MEXA produces empty report — pipeline continues without metadata signal |

---

*Document prepared for FYP Milestone 2 — Full System Architecture*
*Digital Forensics & Geolocation Application — Final Pre-Implementation Specification*
