# Forensics Engine (FYP) -- integration package

Runs the five forensic modules on one image, fuses them with Gap X3, and prepares the two
hand-offs (`tamper_mask`, `metadata_report`) for the Geolocation Engine (PAKGEO).

```
forensics_engine/
  pipeline.py        run_forensics(path) -> result dict      (the entry point the UI will call)
  adapters.py        one adapter per module (right input format + caveats)
  run_analysis.py    command-line runner
  check_setup.py     verifies artifacts + packages + module imports
  common/            image_io.py  -- decode once, share with every module
  ela/               classical AECH-ELA + TamperNetTwoStream CNN (primary mask)
  mexa/              metadata extraction + anomaly checks
  prnu/              PRNU-PAD
  ccmad/             CC-MAD (new run_ccmad wrapper)
  castle/            CASTLE (magic-byte bug fixed)
  fusion/            Gap X3
  tests/test_smoke.py
```

## Setup (once)

1. `pip install -r requirements.txt`   (note: `scikit-learn==1.6.1` -- the models were saved with that version)
2. Copy your six large artifacts into place (the small config files are already included):

| Copy this file                | into this folder |
|-------------------------------|------------------|
| `tampernet_twostream.pt`      | `ela/`           |
| `fingerprint_db.pkl`          | `prnu/`          |
| `prnu_rf_model.pkl`           | `prnu/`          |
| `gbe_model.pkl` (CC-MAD's)    | `ccmad/`         |
| `tap_head.pt`                 | `ccmad/`         |
| `gbe_model.pkl` (CASTLE's)    | `castle/`        |

   CC-MAD and CASTLE both call their model `gbe_model.pkl` -- keep them in separate folders.
   CC-MAD's is the small one (~0.3 MB, 2073 features); CASTLE's is ~1.3 MB (321 features).
3. `python check_setup.py`  -> must end with `SETUP COMPLETE`.
4. First CC-MAD run downloads CLIP ViT-L/14 (~1.7 GB) from HuggingFace. For an offline machine, download
   `openai/clip-vit-large-patch14` once, then set `FORENSICS_CLIP_PATH=<folder>` and `FORENSICS_OFFLINE=1`.

## Use

    python run_analysis.py photo.jpg                 # prints findings, writes photo_forensics/report.json + mask images
    python run_analysis.py photo.jpg --modules mexa prnu

    from forensics_engine.pipeline import run_forensics
    result = run_forensics("photo.jpg", progress=lambda text, frac: ...)
    result["forensic_report"]   # Gap X3 report (per-module verdicts, X1-X5 signals, score, analyst flags)
    result["handoff"]           # {"tamper_mask", "metadata_report", ...} for PAKGEO
    result["module_status"]     # which modules ran / failed (a failed module never stops the rest)

## Design decisions worth knowing

* ELA: the CNN is the primary `tamper_mask` (multi-scale sliding window, threshold 0.5 from `scan_threshold`);
  classical ELA always runs (it feeds the CNN its z-map channel and supplies `compression_history_report`) and
  is the fallback mask. Images over 900 px are downscaled for the CNN exactly as in training; their compression
  history is estimated separately on a native-resolution crop, because resizing destroys the JPEG grid.
* CASTLE analyses a native 512x512 centre crop (its training size), never a resized copy.
* PRNU-PAD needs the native image; camera attribution is skipped below 1024x1024.
* EXIF orientation is ignored on load so forensic modules see sensor-native pixels.
* Gap X3 tunables are in `fusion/gap_x3.py: CONFIG` (weights, ELA z-scale, mask-coverage floor).

## Known limitations (also reported inside the forensic report)

* CASTLE: high false-positive rate on clean images (held-out clean recall 0.23; trained on uncompressed grayscale only).
* ELA: whole-image localisation is weak (CNN held-out IoU ~0.20); it flags several percent of authentic images.
* `overall_manipulation_score` is a weighted triage heuristic, not a calibrated probability. Its ELA term
  (`z_map_max / 10`) saturates on ordinary photos until recalibrated.
* CC-MAD was evaluated on ImageNet-style benchmark images, not phone photos or heavily re-shared images.
