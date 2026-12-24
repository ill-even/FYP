# Pipeline 3 -- Visual Embedding and Satellite Matching

Three parts, matching the spec's own Sub-stage A / Sub-stage B split, plus a
locatability gate in front of both:

1. `../../colab_notebooks/01_satellite_index_builder.ipynb` -- builds the
   full-Pakistan Sentinel-2 + SigLIP FAISS index (Sub-stage A's data).
2. `../../colab_notebooks/02_regional_style_trainer.ipynb` -- trains the
   regional visual-style model (replaces the spec's "infrastructure feature
   matching," which has no real dataset behind it -- see that notebook's
   first cell for why).
3. This package (`locatability.py`, `siglip_embedder.py`, `coarse_matcher.py`,
   `fine_reranker.py`, `pipeline3_orchestrator.py`) -- the code that CONSUMES
   what the two notebooks produce. Built and tested here today with injected
   fake artifacts (`tests/test_pipeline3.py`, 9/9 passing) -- real accuracy is
   only provable once you run the notebooks and hand back their outputs.

## Use

    from pakgeo.pipeline3 import run_visual_pipeline
    result = run_visual_pipeline(
        image_bgr,
        index_path="pakistan_sentinel2.faiss",         # from notebook 1
        meta_path="pakistan_sentinel2_meta.parquet",    # from notebook 1
        regional_style_model_dir="path/to/regional_style_dir",   # from notebook 2 (optional)
        province_centroids=None,   # optional: {province: embedding}, see fine_reranker.py docstring
    )
    result["point_candidates"]      # list[LocationCandidate], same type Pipelines 1/2 use
    result["locatability_score"]    # 0-1
    result["notes"]                 # what ran, what fell back, and why

## Honest deviations from the spec (each documented at the point they're made)

1. **No sandbox can build or test the satellite index or trained model.**
   Earth Engine, Mapillary, and HuggingFace model downloads are all outside
   this sandbox's network. The two notebooks are written against real,
   verified APIs (SigLIP and FAISS confirmed installable and correct here;
   Earth Engine and Mapillary confirmed installable but their live services
   were never reached) but are **untested end-to-end** -- unlike every other
   module built earlier in this project, which was run against real or
   realistic weights.
2. **National export is two-level, not one.** ~176,000 individual Earth
   Engine export tasks would hit per-user quotas. Notebook 1 exports ~330
   large regional mosaics (matching the spec's own "tens of GB" estimate for
   the offline index almost exactly) and does the fine 2.24km-tile slicing
   locally after download.
3. **"Infrastructure feature matching" (architecture/road/signage/utility, as
   4 separately-labeled attributes) has no real dataset anywhere.** Rebuilt
   as a genuinely trainable proxy: a small CNN, transfer-learned on
   Mapillary-sourced Pakistan street photos, predicting *province* from
   visual style. Its embedding stands in for the spec's infra-match score.
4. **Sub-stage B's "OSM-derived street-level reference imagery" doesn't exist
   as a downloadable dataset at the needed scale.** Fine re-ranking is
   redesigned around the two real artifacts this project produces: a second
   look at the same SigLIP embedding space (visual term) plus the regional-
   style model's agreement with the candidate's province (infra term),
   combined with the spec's own 0.6/0.4 split. Documented in
   `fine_reranker.py` as a real limitation: the visual term is not an
   independent confirmation, since it reuses the coarse stage's embedding
   space rather than comparing against separately-sourced reference imagery.
5. **Geographic prior is a soft multiplier, never a hard filter** (Section
   6.4's own explicit design note) -- covered by a test that a zeroed-out
   province's tile can still surface if its similarity is high enough.
6. **Locatability estimation is a classical-CV heuristic today, not a trained
   model** (the spec names no such dataset either). `locatability.py`
   documents a real, found limitation: its "sky" signal can still be fooled
   by a plain bright indoor wall/ceiling, which is why it's only one of three
   averaged signals rather than a standalone gate. A `set_vlm_scorer()` hook
   exists for a CLIP/SigLIP zero-shot upgrade later.

## What to hand back after running the notebooks
- `pakistan_sentinel2.faiss` + `pakistan_sentinel2_meta.parquet` (notebook 1)
- `regional_style_backbone.pt` + `regional_style_config.pkl` (notebook 2)
- The validation accuracy notebook 2 prints (needed for the FYP report --
  nothing here can produce or verify that number)
