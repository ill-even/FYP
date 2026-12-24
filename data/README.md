# data/ -- external, large, not bundled into the .exe

The desktop app reads these from `data/` in the repo root, or next to PAKGEO.exe
when packaged. Change the location with the DATA FOLDER setting (SYSTEM screen
in the app, stored in settings.json).

| File | Source | Status |
|---|---|---|
| `pakistan_sentinel2.faiss` | `notebooks/01_satellite_index_builder.ipynb` | Present (248,242 tiles) |
| `pakistan_sentinel2_meta.parquet` | same | Present |
| `pk_osm_pois.parquet` | `tools/build_osm_poi_index.py` from the Geofabrik OSM Pakistan extract | 173k named places (venues, mosques, schools, shops, roads); Pipeline 2 landmark lookup. © OpenStreetMap contributors, ODbL |
| `pak_adm1.geojson` | geoBoundaries ADM1 (CC BY 4.0) | Province polygons for search areas and labels |
| `raw/pakistan-latest.osm.pbf` | https://download.geofabrik.de/asia/pakistan-latest.osm.pbf | Input to the POI builder only; not shipped |
| `regional_style/` | `notebooks/02_regional_style_trainer_v5_open.ipynb`, section B6 | v5 installed 2026-10-23: val balanced acc 0.74 (v3 was 0.61); `CREDITS.csv` = Commons/Mapillary attribution. Previous v3 model in `legacy/models/` |
| `street_index/` | `notebooks/03_street_retrieval_index.ipynb` (T4, ~20 min) | Installed 2026-10-24: 155,208 photos (Mapillary v3 + targeted, Commons). Held-out test (33 photos, 300 m exclusion): with GeoCLIP, median error 39.9 -> 13.7 km, within 1 km 0% -> 18%. Without it street-photo matching is skipped |

## regional_style/

Copy the contents of `MyDrive/pakgeo_regional_style/export/` (or the
`regional_style_export.zip` the notebook downloads) here:

```
data/regional_style/
  regional_style_model.pt       weights (best epoch)
  regional_style_config.json    provinces, normalisation, province centroids,
                                centroid temperature, per-province reliability, metrics
  regional_style_net.py         reference copy only -- never imported from here
```

`pakgeo/pipeline3/regional_style.py` loads these (JSON config, `weights_only=True`
weights, model class from its own vendored `regional_style_net.py`), and
`fine_reranker.py` uses the centroids + reliability from the config. Nothing else
needs to be passed in.

## EDIT-LOC weights (forensics_engine/edit_loc/weights/)

`edit_loc_model.pt` + `edit_loc_config.json` come from `notebooks/04_edit_localizer_trainer.ipynb`
(`MyDrive/pakgeo_edit_loc/edit_loc_export.zip`). Unzip into `forensics_engine/edit_loc/weights/`; the exe build
bundles them. Without them the AI edit localisation card shows OFFLINE.

Installed 2026-10-24: held-out COCO test AUC 0.87, 62% of edits detected at 4.8% false alarms, pixel F1 0.61.
Runs at 512 px (`infer_max_side`): at 1024 px it flagged 9/32 genuine street photos, at 512 px 1/32.
Known limitation: it does not detect the 8.png -> 9.png face edit (both images light up, or neither).
