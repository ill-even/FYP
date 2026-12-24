# Data sources and their terms

Checked 2026-10-22. Quotes are from the live documents on that date. Re-check before submission, because terms change.

## Google Street View: ruled out for training

**Google Maps Platform Terms of Service** (last modified August 26, 2026), §3.2.3 *Restrictions Against Misusing
the Services*:

| Clause | Text (verbatim) | What it rules out here |
|---|---|---|
| (a) No Scraping | "Customer will not: (i) pre-fetch, index, store, reshare, or rehost Google Maps Content outside the services; (ii) bulk download Google Maps tiles, Street View images, …" | Downloading and keeping ~10k images (v4 A5) |
| (b) No Caching | "Customer will not cache Google Maps Content except as expressly permitted under the Maps Service Specific Terms." | Keeping images, metadata coordinates or dates (v4 A3, A5, A6) |
| (c)(vii) No Creating Content | "Customer will not … use Google Maps Content to improve machine learning and artificial intelligence models, including to train, test, validate or fine-tune the models." | Training, validating or testing the regional-style model on Street View (v4 Part B) |
| (e) No Use With Non-Google Maps | "Customer will not … (ii) display Street View imagery and non-Google Maps on the same screen" | Showing Street View inside the app next to the OpenStreetMap tactical map |

**Service Specific Terms** (last modified October 15, 2026), §3 Google ID Caching: the only Street View Static
item that may be cached is "pano_ID". Neither document has an academic, educational or research exemption.
**§5.2(d)**: Google "may immediately Suspend Customer's use of the Services if … Customer violates Section 3.2."

Conclusion: `legacy/notebooks/02_regional_style_trainer_v4_streetview_DO_NOT_RUN.ipynb` is kept only as a record of the
evaluated approach. Paying for the API doesn't change this; the restriction is on use, not on cost.

## Sources the project does use

| Source | Used for | Terms | What we must do |
|---|---|---|---|
| Mapillary | Regional-style training images (v3, v5) | Imagery CC BY-SA 4.0 | Attribute Mapillary and contributors; derived *imagery* shared alike. The trained weights are generally treated as a separate work, but say so in the report |
| Wikimedia Commons | Regional-style top-up for scarce provinces (v5) | Per file: only CC0, public domain, CC BY, CC BY-SA are kept (NC/ND rejected by the notebook) | Credit author + licence + source page for every file: v5 writes `CREDITS.csv` (also copied into the model export); identify the client with a contact in its User-Agent |
| Copernicus Sentinel-2 (via Earth Engine) | Satellite FAISS index | Free and open, including for commercial use; Earth Engine noncommercial tier | Credit "contains modified Copernicus Sentinel data [year]" |
| OpenStreetMap extract (Geofabrik) → `data/pk_osm_pois.parquet` | Offline landmark lookup for OCR'd sign text (Pipeline 2) | ODbL 1.0 | Credit "© OpenStreetMap contributors"; the table is a derived database, so share it under ODbL if it is ever distributed on its own |
| OpenStreetMap tiles / Nominatim / Photon | Tactical map, address, landmarks, online landmark lookup | Data ODbL; tile and Nominatim usage policies (light use, identifying User-Agent, Nominatim ≤ 1 req/s) | Attribution is shown on the map ("© OpenStreetMap contributors"); `desktop/intel.py` rate-limits and caches |
| geoBoundaries ADM1 | Province polygons / labels | CC BY 4.0 | Cite geoBoundaries (Runfola et al.) |
| GeoNames (via geonamescache) | Gazetteer towns | CC BY 4.0 | Credit GeoNames |
