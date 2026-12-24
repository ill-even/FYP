# PAKGEO / Gap X3

Final Year Project: a desktop app for forensic analysts. Given **one image**, it produces

1. a **forensic verdict** (tampered? AI-generated? hidden payload? what does the metadata reveal?) and
2. a **geolocation estimate**: the top-5 ranked, evidence-backed locations in Pakistan.

```
image ─┬─► Forensics Engine (ELA · MEXA · PRNU-PAD · CC-MAD · CASTLE · EDIT-LOC) ─► Gap X3 fusion ─► forensic_report
       │                                    │
       │                     handoff: tamper_mask + metadata_report
       │                                    ▼
       └─► PAKGEO (P1 metadata · P2 OCR+gazetteer · P3 visual/satellite) ─► PAKGEO Fusion ─► top-5 locations
```

Spec: [docs/MASTER_SYSTEM_ARCHITECTURE.md](docs/MASTER_SYSTEM_ARCHITECTURE.md).
Data sources and licences: [docs/DATA_LICENSING.md](docs/DATA_LICENSING.md).

## Repository layout

```
.
├── run_app.bat             Double-click to start the desktop app
├── desktop/                Desktop app: native window (pywebview / Edge WebView2) + HUD-style UI
│   ├── main.py             window + Api exposed to the page (media, analysis, intel, case files, settings)
│   ├── engine.py           runs forensics -> pipelines 1-3 -> fusion; formats every metric for display
│   ├── intel.py            location intel: address (Nominatim), landmarks + roads (Photon/Overpass), offline gazetteer
│   ├── cases.py, config.py case files (cases/<id>/) and settings.json
│   └── ui/                 index.html, styles.css, app.js, vendored Leaflet (tactical map)
├── backend.py              The one integration seam: pipeline dicts -> PipelineOutput; BackendUnavailable per pipeline
├── launcher.py             PyInstaller entry point (starts the desktop app; --selftest for a headless check)
├── build_exe.ps1           Builds PAKGEO.exe and assembles PAKGEO_release/
├── packaging/              PyInstaller spec + HOW_TO_RUN.txt shipped with the release
├── requirements.txt        Full stack
├── setup_env.bat / .ps1    One-time environment setup (creates .venv, installs everything, verifies)
├── check_env.py            Checks every third-party import
│
├── forensics_engine/       Forensics Engine package
│   ├── pipeline.py         run_forensics(path) -> {forensic_report, handoff, bundle, ...}
│   ├── adapters.py         one run_<module>(bundle) per module
│   ├── check_setup.py      verifies weights + packages; run this first
│   ├── run_analysis.py     CLI: analyse one image, save report.json + mask PNGs
│   ├── common/             image_io: decode once, share across modules
│   ├── ela/                AECH-ELA: classical + TamperNet two-stream CNN   [tampernet_twostream.pt]
│   ├── mexa/               MEXA: EXIF / IPTC / XMP parsing + cross-anomaly checks
│   ├── prnu/               PRNU-PAD: PCE camera attribution + AI-processing classifier [fingerprint_db.pkl, prnu_rf_model.pkl]
│   ├── ccmad/              CC-MAD: AIGI detector (entropy + freq/colour + CLIP-L/14 TAP head) [gbe_model.pkl, tap_head.pt]
│   ├── castle/             CASTLE: steganalysis + payload triage           [gbe_model.pkl]
│   ├── edit_loc/           EDIT-LOC: our localiser for small AI/inpainting edits (U-Net, SRM noise + RGB) [weights/, notebook 04]
│   ├── fusion/gap_x3.py    cross-module signals X1-X5, MODULE_RELIABILITY, overall score
│   └── tests/              test_smoke.py, test_mexa.py
│
├── pakgeo/                 Geolocation Engine package
│   ├── common/             types (LocationCandidate, RegionPrior, PipelineOutput), geo, gazetteer, telecom
│   ├── pipeline1/          metadata: GPS/XMP cross-check, timezone, IPTC -> gazetteer, GPS trust penalty
│   ├── pipeline2/          OCR (PaddleOCR, EN+UR) with tamper-mask gating -> NER -> gazetteer
│   ├── pipeline3/          locatability -> SigLIP -> FAISS coarse match -> fine rerank (regional style)
│   ├── fusion/             1 km clustering, 0.35/0.35/0.30 weighting, locatability, bbox filter, top-5
│   └── tests/              test_pipeline1/2/3.py, test_fusion.py
│
├── data/                   External large files, not bundled in the exe (see data/README.md)
│   ├── pakistan_sentinel2.faiss          (762 MB, 248,242 Sentinel-2 tiles)
│   ├── pakistan_sentinel2_meta.parquet
│   ├── regional_style/                   v5 regional-style model (balanced acc 0.74)
│   └── street_index/                     optional: GeoCLIP street-photo index (notebook 03)
│
├── notebooks/              Colab notebooks
│   ├── 01_satellite_index_builder.ipynb              v2 (Pakistan-boundary-filtered grid); output is in data/
│   ├── 02_regional_style_trainer_v5_open.ipynb       CURRENT: trained the installed model (v3 data + targeted Mapillary + Commons)
│   ├── 02_regional_style_trainer_v3.ipynb            Mapillary only (previous model; its cache is v5's base)
│   ├── 02_regional_style_trainer_v2_FIXED.ipynb      previous version (first full training run)
│   ├── 03_street_retrieval_index.ipynb               GeoCLIP embeddings of every cached street photo -> data/street_index/
│   ├── 04_edit_localizer_trainer.ipynb               EDIT-LOC: generates inpainted COCO edits + trains the localiser
│   └── FYP_*.ipynb, fyp-prnu, geo_build_*            per-module training notebooks (ELA, PRNU, CC-MAD, CASTLE, geo)
│
├── docs/
│   ├── MASTER_SYSTEM_ARCHITECTURE.md, GeolocEngine_Algorithm_v1.md
│   ├── BUILD_EXE.md        packaging recipe (PyInstaller --onedir, CPU torch)
│   ├── DATA_LICENSING.md   terms of every data source; why Google Street View is ruled out
│   └── algorithms/         pseudocode per forensics module (ela, prnu, ccmad, castle)
│
├── PAKGEO_release/         BUILT, NOT IN GIT: the one folder to copy to the demo machine
└── legacy/                 NOT USED by the app: old model + exports, dead-end notebooks, dev notes, build intermediates
```

Weight files load from the folder of the module that uses them (`os.path.dirname(__file__)`), which is why they live inside `forensics_engine/<module>/` and not in `data/`. They are git-ignored because of their size, so back them up separately.

## Setup

Double-click **`setup_env.bat`**, or run:

```powershell
powershell -ExecutionPolicy Bypass -File setup_env.ps1            # add -Recreate to rebuild, -SkipOCR to skip PaddleOCR
.venv\Scripts\activate
```

The script finds Python 3.12 (or 3.11, and installs 3.12 if neither exists), creates `.venv`, installs CPU-only torch and then `requirements.txt`, checks every import, and runs `forensics_engine/check_setup.py`. Python 3.13 and newer won't work: `scikit-learn==1.6.1`, `faiss-cpu` and `paddlepaddle` have no wheels for them.

CC-MAD downloads `openai/clip-vit-large-patch14` on first run. For offline use, set `FORENSICS_CLIP_PATH`. PaddleOCR downloads its own models on first use.

## Run

Double-click **`run_app.bat`**, or:

```powershell
cd C:\Users\DC\Desktop\Projects\FYP
.venv\Scripts\activate
python -m desktop            # add --debug for the WebView dev tools
```

The app opens as a native window:

| Screen | What it does |
|---|---|
| **COMMAND** | System status banner plus entry to the other screens |
| **NEW ANALYSIS** | Select or drop an image, then **RUN FORENSIC ANALYSIS** |
| **Scan** | Radar and live progress through all 10 stages; an offline stage is skipped, and the run continues |
| **Report → FORENSICS** | Overall manipulation score and one card per finding (tamper mask overlay, compression history, AI-generation, sensor fingerprint, steganography heatmap, metadata), plus analyst priority flags |
| **Report → GEOLOCATION** | Tactical map: every candidate circled at its real uncertainty radius, zoomed to the selected one. The **Location Intel** panel shows street, area, city, district, province, zone, all named landmarks inside the predicted area (major ones first) and the roads. **SAVE CASE FILE** stores the case |
| **Report → EVIDENCE CHAIN / METADATA** | Why each location was ranked, pipeline status, extracted EXIF/IPTC/XMP |
| **CASE FILES** | Reopen or delete saved cases (`cases/<case id>/`) |
| **SYSTEM** | Module readiness and settings: online intel, map style, landmark search radius, data/cases folders |

Map tiles, address and landmarks come from OpenStreetMap and need internet. Offline, the map has no tiles, but the circles, rankings and the gazetteer's landmarks still work.

Forensics only, from the command line: `python forensics_engine/run_analysis.py photo.jpg`.

First-run downloads, about 2.5 GB in total, cached afterwards: CLIP ViT-L/14 for CC-MAD, SigLIP for Pipeline 3, and the PaddleOCR models. After that, a full analysis takes about 40 s on CPU.

## Build the .exe and the release folder

```powershell
powershell -ExecutionPolicy Bypass -File build_exe.ps1      # 10-30 min; -SkipBuild re-assembles only
```

This produces **`PAKGEO_release/`**. Zip that one folder and copy it to the demo machine:

```
PAKGEO_release/
  PAKGEO/PAKGEO.exe     double-click to run (no Python needed)
  PAKGEO/data/          satellite index + regional-style model
  PAKGEO/models/        CLIP, SigLIP, PaddleOCR (bundled, so the exe runs offline)
  notebooks/            the training notebooks for the panel
  HOW_TO_RUN.txt
```

Run one analysis from source before building (`python -m desktop`), because the script copies the downloaded
models from your caches. Check a build without the UI with `PAKGEO.exe --selftest photo.jpg`, which writes
`logs/selftest.json`. Packaging details are in [docs/BUILD_EXE.md](docs/BUILD_EXE.md).

## Tests

Run from the repo root:

```powershell
python check_env.py                         # every third-party import
python desktop/tests/test_desktop.py        # 14/14 (metric formatting, case files, offline intel)
python pakgeo/tests/test_fusion.py          # 24/24
python pakgeo/tests/test_pipeline1.py       # 12/12
python pakgeo/tests/test_pipeline2.py       # 13/13 (includes real PaddleOCR reading a rendered sign)
python pakgeo/tests/test_pipeline3.py       # 15/15 (includes the v3 regional-style export format)
python forensics_engine/tests/test_smoke.py
python forensics_engine/tests/test_mexa.py
```

PaddleOCR checks its model hosts on every start. Set `PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True` to skip that once the models are downloaded (they cache in `%USERPROFILE%\.paddlex`).
