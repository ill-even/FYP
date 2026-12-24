"""Saves the raw OCR detections (text, box, confidence) of every evaluation photo, so gazetteer changes can be tested on
real sign text in seconds instead of re-running OCR.

    python tools/cache_ocr_detections.py        resumable; data/eval/cache/ocr_detections.jsonl

Same photos as tools/cache_pipeline_outputs.py (220 Mapillary, 197 Commons ground). OCR runs on the full image with no
mask, exactly as the cached Pipeline 2 outputs did. Runs on 4 threads; set Idle priority from PowerShell after starting.
"""
import json
import os
import sys
import time

THREADS = "4"
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, THREADS)

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("PAKGEO_DATA_DIR", os.path.join(ROOT, "data"))
CACHE = os.path.join(ROOT, "data", "eval", "cache", "outputs.jsonl")
OUT = os.path.join(ROOT, "data", "eval", "cache", "ocr_detections.jsonl")


def main():
    import torch
    torch.set_num_threads(int(THREADS))
    from pakgeo.pipeline2.ocr_engine import run_multiscript_ocr
    with open(CACHE, encoding="utf-8") as f:
        rows = [r for r in map(json.loads, filter(str.strip, f)) if "ocr" in r]
    done = set()
    if os.path.isfile(OUT):
        with open(OUT, encoding="utf-8") as f:
            done = {(r["set"], r["file"]) for r in map(json.loads, filter(str.strip, f))}
    todo = [r for r in rows if (r["set"], r["file"]) not in done]
    print(f"{len(done)} saved, {len(todo)} to go", flush=True)
    t0 = time.time()
    for k, r in enumerate(todo):
        row = {"set": r["set"], "file": r["file"]}
        if "No text detected" in (r["ocr"]["notes"] or ""):
            row["detections"] = []                     # the cached run already found no text
        else:
            img = cv2.imdecode(np.fromfile(os.path.join(ROOT, "data", "eval", r["set"], "images", r["file"]), np.uint8),
                               cv2.IMREAD_COLOR)
            try:
                row["detections"] = [{"text": d["text"], "confidence": float(d["confidence"]),
                                      "bbox": [float(v) for v in d["bbox"]], "script": d.get("script")}
                                     for d in run_multiscript_ocr(img, None)]
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
        with open(OUT, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, default=float) + "\n")
        if k % 10 == 0:
            print(f"  {k + 1}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
