# Building the .exe

Read this before you're on day 4 — PyInstaller + this dependency stack
(torch, paddleocr, faiss, transformers for CLIP/SigLIP) is the single
riskiest remaining step, more from bundle size/build time than difficulty.
Start this early, not last.

## 1. Build incrementally, not all at once

Don't try to package everything (Forensics Engine + all 3 PAKGEO pipelines)
in one go on day 4. Build the .exe in two passes:

1. **Pass 1 — lighter stack**: Forensics Engine + Pipeline 1 (metadata) +
   Pipeline 2 (OCR, needs PaddleOCR) + Fusion. No torch/transformers/faiss
   needed for this pass since PRNU-PAD/CC-MAD do need torch too (CC-MAD uses
   CLIP) — so this "lighter" pass still isn't tiny, but it's smaller than
   adding Pipeline 3's satellite stack on top.
2. **Pass 2 — add Pipeline 3**: once the regional-style model is actually
   trained, add `faiss-cpu` and the SigLIP/CLIP embedder. If you run out of
   time, the app already degrades gracefully without it (shows "Pipeline 3
   unavailable", Fusion still produces results from metadata+OCR, capped at
   ~0.70 composite score — this is intentional, see pakgeo/fusion/README.md).

Get Pass 1 working and tested on a clean machine *first*. That's your
fallback demo if Pipeline 3 isn't ready in time.

## 2. Use a CPU-only torch build for packaging

Install the CPU-only wheel in the venv you build from — the panel's demo
machine almost certainly has no CUDA GPU, and the CUDA build of torch adds
multiple extra gigabytes of DLLs you don't need:

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

## 3. Install PyInstaller and build --onedir (not --onefile)

```
pip install pyinstaller
```

`--onefile` self-extracts to a temp folder on *every launch* — with this
much weight (torch, PaddleOCR models, CLIP weights) that's a slow, flaky
startup and a common antivirus false-positive trigger. `--onedir` produces a
folder (`dist/PAKGEO/`) with the .exe inside it — slightly less "clean" to
hand someone, but zip the folder and it's still one download, one unzip, one
double-click.

The app is a native window (pywebview + Edge WebView2, `desktop/`), not
Streamlit. `--windowed` hides the console window; drop it while debugging a
build so tracebacks are visible.

```
pyinstaller --name PAKGEO --onedir --noconfirm --windowed ^
  --collect-all webview ^
  --collect-all pakgeo ^
  --collect-all forensics_engine ^
  --collect-all desktop ^
  --add-data "desktop/ui;desktop/ui" ^
  --add-data "backend.py;." ^
  --collect-all faiss --collect-all transformers ^
  --collect-all paddleocr --collect-all paddlex --collect-all paddle ^
  launcher.py
```

(`^` is the Windows cmd line-continuation character — put it all on one line
if you're pasting into PowerShell instead, or use `` ` `` there.)

After the build, copy `data/` (satellite index + `regional_style/`) next to
`dist/PAKGEO/PAKGEO.exe`. `cases/` and `settings.json` are created there on
first use. The target machine needs the Edge WebView2 runtime, which ships
with Windows 10 (21H2+) and 11. For older machines, Microsoft's Evergreen
WebView2 installer adds it.

PyInstaller will likely miss some of PaddleOCR's and torch's dynamically
loaded submodules on the first attempt — that's normal, not a sign something
is broken. The fix each time is the same pattern: read the `ModuleNotFoundError`
in the traceback when you run `dist/PAKGEO/PAKGEO.exe`, add
`--collect-all <that package>` (or `--hidden-import <that module>` for a single
missing one), rebuild. Expect 2-4 rounds of this, not zero.

## 4. Keep the satellite data external, not bundled

The Sentinel-2 FAISS index + parquet (~15GB) must **not** be embedded in the
PyInstaller bundle — that would make the installer itself ~15GB and rebuild
it on every change. Instead:

- Ship them as a `data/` folder sitting next to `PAKGEO.exe` (outside the
  PyInstaller bundle entirely), e.g. `dist/PAKGEO/data/pakistan_sentinel2.faiss`.
- Pipeline 3's loader should read from a path relative to the exe
  (`os.path.dirname(sys.executable)` when frozen), not a hardcoded path —
  flag this to me when Pipeline 3's real loading code is back in the
  project and I'll wire that in.
- If `data/` is missing, Pipeline 3 should raise the same kind of
  "unavailable" signal the rest of backend.py uses, not crash — it already
  will, as long as the loader's `FileNotFoundError` gets caught the same way.

## 5. Test on a machine that isn't your dev machine

PyInstaller bundles that work on the machine you built them on can fail on
another machine over missing Visual C++ Redistributables or a different
Windows build. Test `dist/PAKGEO/` (zip it, copy it, unzip elsewhere — a
lab machine, a friend's laptop, anything that isn't your dev setup) *before*
the day you present. This is the step most likely to surface something you
need a day to fix, so don't find out about it with no time left.

## 6. Current state (2026-10-22)

| Piece | Status |
|---|---|
| Desktop app (`desktop/`, `launcher.py`, `run_app.bat`) | pywebview window, tested on the dev machine: window opens, JS-Python bridge works, full analysis runs |
| Forensics weights (`forensics_engine/<module>/`) | Present; all 5 modules produce verdicts |
| PaddleOCR | Installed by `setup_env.ps1`; models download on first use to `%USERPROFILE%\.paddlex` (copy that folder to the demo machine to avoid the download) |
| CLIP (CC-MAD) / SigLIP (Pipeline 3) | Download on first use to the HuggingFace cache (`%USERPROFILE%\.cache\huggingface`); copy it too for an offline demo |
| Satellite index + regional-style model | In `data/`; ship `data/` next to the exe |
| Map tiles, address, landmarks | Online (OpenStreetMap). Offline, the map has no tiles but circles, rankings and the gazetteer landmarks still work |
