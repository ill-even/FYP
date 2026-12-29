"""PyInstaller entry point for PAKGEO.exe (built by build_exe.ps1, see docs/BUILD_EXE.md).

    PAKGEO.exe                      start the desktop app
    PAKGEO.exe --selftest photo.jpg run one full analysis without the UI, write logs/selftest.json

For development, run `python -m desktop` (or run_app.bat) instead.
"""
import multiprocessing
import os
import sys


def _redirect_output():
    """A windowed exe has no console: sys.stdout/stderr are None and any library that prints crashes.
    Send both to logs/pakgeo.log instead (also handy for debugging on the demo machine)."""
    from desktop import config
    os.makedirs(config.LOG_DIR, exist_ok=True)
    log = open(os.path.join(config.LOG_DIR, "pakgeo.log"), "a", encoding="utf-8", buffering=1)
    if sys.stdout is None:
        sys.stdout = log
    if sys.stderr is None:
        sys.stderr = log


def _selftest(image_path):
    import json
    import time

    from desktop import config, engine
    t0 = time.time()
    case = engine.run_case(image_path, config.load_settings(),
                           progress=lambda **kw: print(f"{kw['fraction'] * 100:5.1f}% {kw['state']:8s} {kw['label']}", flush=True))
    out = os.path.join(config.LOG_DIR, "selftest.json")
    summary = {"seconds": round(time.time() - t0, 1), "threat_count": case["threat_count"], "answer": case["forensics"]["answer"],
               "modules": case["forensics"]["modules"], "pipelines": case["geolocation"]["pipelines"],
               "top_candidates": [{k: c[k] for k in ("rank", "lat", "lon", "score", "city_sure", "exact_sure", "province")}
                                  for c in case["geolocation"]["candidates"]]}
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("SELFTEST OK ->", out, flush=True)


def _diag():
    """Imports each heavy dependency on its own and logs the full traceback of any failure."""
    import importlib
    import traceback
    for mod in ("numpy", "scipy", "sklearn", "torch", "torchvision", "transformers", "faiss", "paddle", "paddleocr",
                "forensics_engine.prnu.prnu_module", "forensics_engine.ccmad.ccmad_module", "forensics_engine.castle.castle_module"):
        try:
            importlib.import_module(mod)
            print("OK  ", mod, flush=True)
        except Exception:
            print("FAIL", mod, "\n" + traceback.format_exc(), flush=True)
    try:
        from transformers import SiglipImageProcessor  # noqa: F401
        print("OK   transformers.SiglipImageProcessor", flush=True)
    except Exception:
        print("FAIL transformers.SiglipImageProcessor\n" + traceback.format_exc(), flush=True)


if __name__ == "__main__":
    multiprocessing.freeze_support()     # torch/paddle worker processes in a frozen exe
    from desktop import config
    config.apply_model_env()
    _redirect_output()
    if len(sys.argv) > 1 and sys.argv[1] == "--diag":
        _diag()
    elif len(sys.argv) > 2 and sys.argv[1] == "--selftest":
        _selftest(sys.argv[2])
    else:
        from desktop.main import main
        main()
