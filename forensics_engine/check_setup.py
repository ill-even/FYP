"""Run this first:   python check_setup.py
Verifies every artifact is in the right folder and every module loads."""
import importlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

REQUIRED = {
    "ela":    ["baseline_table.pkl", "tampernet_twostream.pt", "tampernet_inference_config.pkl"],
    "prnu":   ["fingerprint_db.pkl", "prnu_rf_model.pkl", "config.pkl"],
    "ccmad":  ["gbe_model.pkl", "config.pkl", "tap_head.pt"],
    "castle": ["gbe_model.pkl", "config.pkl"],
}

ok = True
print("--- artifact files ---")
for folder, files in REQUIRED.items():
    for f in files:
        p = os.path.join(HERE, folder, f)
        exists = os.path.isfile(p)
        ok &= exists
        print(f"  {'OK     ' if exists else 'MISSING'} {folder}/{f}" + (f"  ({os.path.getsize(p) / 1e6:.1f} MB)" if exists else ""))

print("\n--- python packages ---")
for pkg in ["numpy", "scipy", "cv2", "pywt", "skimage", "sklearn", "piexif", "PIL", "torch", "transformers"]:
    try:
        m = importlib.import_module(pkg)
        print(f"  OK      {pkg} {getattr(m, '__version__', '')}")
    except Exception as e:
        ok = False
        print(f"  MISSING {pkg}  ({e})")
try:
    import sklearn
    if sklearn.__version__ != "1.6.1":
        print(f"  NOTE    scikit-learn is {sklearn.__version__}; the models were saved with 1.6.1. "
              "They usually load with a warning, but pin scikit-learn==1.6.1 for identical results.")
except Exception:
    pass

print("\n--- modules ---")
for label, mod in [("ELA (classical + CNN)", "forensics_engine.ela.tampernet"), ("MEXA", "forensics_engine.mexa"),
                   ("PRNU-PAD", "forensics_engine.prnu.prnu_module"), ("CC-MAD", "forensics_engine.ccmad.ccmad_module"),
                   ("CASTLE", "forensics_engine.castle.castle_module")]:
    try:
        importlib.import_module(mod)
        print(f"  OK      {label}")
    except Exception as e:
        ok = False
        print(f"  FAILED  {label}: {type(e).__name__}: {e}")

print("\nCLIP weights (CC-MAD) are downloaded on first run; set FORENSICS_CLIP_PATH for an offline copy.")
print("\nSETUP", "COMPLETE" if ok else "INCOMPLETE -- fix the items above")
sys.exit(0 if ok else 1)
