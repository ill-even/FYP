# PyInstaller spec for PAKGEO.exe -- run via build_exe.ps1 (repo root), not directly.
import os

from PyInstaller.utils.hooks import collect_all, collect_data_files

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))

datas = [(os.path.join(ROOT, "desktop", "ui"), os.path.join("desktop", "ui"))]
binaries, hiddenimports = [], ["backend"]
for pkg in ("forensics_engine", "pakgeo", "desktop", "webview", "clr_loader", "pythonnet",
            "paddle", "paddlex", "paddleocr", "transformers", "tokenizers", "safetensors", "faiss",
            "geonamescache", "rapidfuzz", "pywt", "skimage", "sklearn", "piexif", "pyarrow",
            "torchvision",             # torchvision: its _C_stable/image_stable .pyd ops must ship too
            "geoclip",                 # GeoCLIP (Pipeline 3)
            "anthropic"):              # optional AI vision assist
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

# research detectors tested for the report but not used by the app (B-Free weights: non-commercial licence, 346 MB;
# Community Forensics: 87 MB) stay out of the exe
_SKIP = (os.path.join("ccmad", "bfree"), os.path.join("ccmad", "commfor"))
datas = [d for d in datas if not any(k in d[0] for k in _SKIP)]

# PaddleX checks its dependencies (including the OCR extras) through importlib.metadata at runtime,
# so every installed package it lists needs its dist-info in the bundle, or pipeline creation fails
import importlib.metadata as _md
import re as _re

from PyInstaller.utils.hooks import copy_metadata

_meta = {"paddlex", "paddleocr", "paddlepaddle"}
for _pkg in ("paddlex", "paddleocr"):
    for _req in _md.requires(_pkg) or []:
        _meta.add(_re.split(r"[\s;<>=!~\[(]", _req, 1)[0])
for _name in sorted(_meta):
    try:
        datas += copy_metadata(_name)
    except Exception:
        pass                     # optional extra that isn't installed

a = Analysis(
    [os.path.join(ROOT, "launcher.py")],
    pathex=[ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["tkinter", "IPython", "jupyter", "notebook", "pytest", "streamlit", "tensorboard"],   # not matplotlib: PaddleOCR imports it
    noarchive=False,
    # ship these as plain .py: module-level code that loops over dir()/vars() (scipy.stats, torch._numpy)
    # raises NameError when PyInstaller byte-compiles it into the archive
    module_collection_mode={"scipy": "py", "torch": "py", "torchvision": "py"},
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="PAKGEO", console=False,
          icon=os.path.join(SPECPATH, "pakgeo.ico") if os.path.isfile(os.path.join(SPECPATH, "pakgeo.ico")) else None)
coll = COLLECT(exe, a.binaries, a.datas, name="PAKGEO")
