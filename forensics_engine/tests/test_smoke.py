"""Smoke test:   python tests/test_smoke.py
Builds a few test images from the sample photos bundled with scikit-image (no downloads),
runs the full pipeline and checks the structure of the result. CC-MAD needs the CLIP weights;
if they cannot be loaded (e.g. offline first run) that module is reported as skipped, not failed."""
import io
import os
import sys
import tempfile

import cv2
import numpy as np
import piexif
import skimage.data as sd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from forensics_engine.pipeline import MODULES, run_forensics  # noqa: E402

tmp = tempfile.mkdtemp()
coffee = cv2.cvtColor(sd.coffee(), cv2.COLOR_RGB2BGR)
paths = {}

paths["clean_jpeg"] = os.path.join(tmp, "clean.jpg")
cv2.imwrite(paths["clean_jpeg"], coffee, [cv2.IMWRITE_JPEG_QUALITY, 85])

other = cv2.resize(cv2.cvtColor(sd.astronaut(), cv2.COLOR_RGB2BGR), (160, 120))
thumb = cv2.imencode(".jpg", other)[1].tobytes()
exif = {"0th": {piexif.ImageIFD.Software: b"Adobe Photoshop 25.0"}, "Exif": {}, "GPS": {}, "1st": {}, "thumbnail": thumb}
buf = io.BytesIO()
piexif.insert(piexif.dump(exif), cv2.imencode(".jpg", coffee)[1].tobytes(), buf)
paths["forged_metadata"] = os.path.join(tmp, "forged.jpg")
open(paths["forged_metadata"], "wb").write(buf.getvalue())

paths["urdu_name_png"] = os.path.join(tmp, "تصویر.png")
cv2.imencode(".png", coffee)[1].tofile(paths["urdu_name_png"])

failures = 0
for label, path in paths.items():
    res = run_forensics(path)
    rep = res["forensic_report"]
    problems = []
    for m in MODULES:
        st = res["module_status"][m]
        if not st["ok"]:
            if m == "editloc" and "not installed" in st["error"]:
                print("  (skipped editloc: model not installed)")
            elif m == "ccmad" and ("clip" in st["error"].lower() or "connection" in st["error"].lower()):
                print(f"  (skipped ccmad: CLIP weights unavailable: {st['error'][:70]}...)")
            else:
                problems.append(f"{m} failed: {st['error']}")
    mask = res["handoff"]["tamper_mask"]
    if mask.shape != (res["bundle"].height, res["bundle"].width):
        problems.append("tamper_mask does not match the image size")
    if label == "forged_metadata" and rep["metadata_verdict"]["severity"] != "HIGH":
        problems.append("forged thumbnail was not flagged HIGH by MEXA")
    print(("PASS " if not problems else "FAIL ") + label, problems or "")
    failures += bool(problems)

# CASTLE payload triage: magic bytes must be recognised (regression test for the escaped-backslash bug)
from forensics_engine.castle import castle_module as cm  # noqa: E402
zip_like = np.frombuffer(b"PK\x03\x04" + bytes(range(200)), dtype=np.uint8)
ok = cm._triage(zip_like) == "STRUCTURED_FILE (ZIP)"
print(("PASS " if ok else "FAIL ") + "castle magic-byte detection")
failures += (not ok)
sys.exit(1 if failures else 0)
