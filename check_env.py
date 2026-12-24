"""Checks that every third-party package the project imports is installed.

    .venv\\Scripts\\python check_env.py
"""
import importlib
import sys

MODULES = ["numpy", "scipy", "cv2", "pywt", "skimage", "sklearn", "piexif", "PIL", "torch", "torchvision",
           "transformers", "rapidfuzz", "geonamescache", "pandas", "pyarrow", "faiss", "geoclip", "webview", "paddle", "paddleocr"]

missing = []
for name in MODULES:
    try:
        mod = importlib.import_module(name)
        print(f"  OK      {name:13s} {getattr(mod, '__version__', '')}")
    except Exception as exc:
        missing.append(name)
        print(f"  MISSING {name:13s} {type(exc).__name__}: {exc}")
print(f"\nPython {sys.version.split()[0]}: " + ("all imports OK" if not missing else f"missing {missing}"))
sys.exit(1 if missing else 0)
