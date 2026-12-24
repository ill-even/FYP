"""Head-to-head test of AI-generated image detectors on full-size and downscaled/re-saved copies.

Why: the app's detector (CC-MAD + CLIP probe v2) catches 100% of OpenFake's full-size GPT-image files but misses the
user's own AI images, which were downscaled (empress_ai.jpg is 682x1024 = ChatGPT's 1024x1536 shrunk by a third).
Downscaling destroys the fine generator traces most detectors rely on, so every image is tested three ways:
  orig      the file as it is
  down67    shrunk to 2/3 size, JPEG quality 92 (what a "save as" / resize in a phone gallery does)
  down50    shrunk to 1/2 size, JPEG quality 75 (heavy sharing: messaging apps, social media)

Detectors:
  ccmad     the app's current verdict (forensics_engine.adapters.run_ccmad_module: CC-MAD + CLIP probe v2)
  commfor   Community Forensics, CVPR 2025 (forensics_engine/ccmad/commfor_detector.py)
  bfree     B-Free, CVPR 2025 (forensics_engine/ccmad/bfree_detector.py, once its weights are in place)

Usage (resumable, results in data/eval/ai_detectors/results.jsonl):
  python tools/eval_ai_detectors.py run commfor
  python tools/eval_ai_detectors.py run ccmad
  python tools/eval_ai_detectors.py report
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT_DIR = os.path.join(ROOT, "data", "eval", "ai_detectors")
RESULTS = os.path.join(OUT_DIR, "results.jsonl")
VARIANT_DIR = os.path.join(OUT_DIR, "variants")
VARIANTS = {"orig": None, "down67": (2 / 3, 92), "down50": (0.5, 75)}
THRESHOLD = 0.5
EDIT_GROUPS = {"edit_object_subject", "edit_scene_context", "edit_text_symbols"}


def manifest():
    """[(path, label, group)] with label 1 = AI, 0 = real, None = not labelled (scores only)."""
    items = []
    for d in sorted(glob.glob(os.path.join(ROOT, "data", "eval", "ai_modern", "*", ""))):
        g = os.path.basename(os.path.dirname(d))
        label = 0 if g.startswith("real_") else 1
        items += [(p, label, g) for p in sorted(glob.glob(os.path.join(d, "*")))]
    with open(os.path.join(ROOT, "data", "eval", "forensics", "manifest.json")) as f:
        for x in json.load(f):
            if x["case"] == "genuine":
                items.append((os.path.join(ROOT, x["path"]), 0, "genuine_" + x["group"]))
            elif x["case"] == "ai":
                items.append((os.path.join(ROOT, x["path"]), 1, "older_" + x["group"]))
    for name in ("soomro_ai.png", "empress_ai.jpg"):
        items.append((os.path.join(ROOT, "data", "eval", "user_cases", name), 1, "user_ai"))
    items.append((os.path.join(ROOT, "data", "eval", "user_cases", "empress_real_edit.jpg"), None, "user_edited_real"))
    for p in sorted(glob.glob(os.path.join(ROOT, "Test Photos", "AI + Compression", "*"))):
        items.append((p, None, "testphotos_ai_compression"))
    return [(os.path.normpath(p), l, g) for p, l, g in items if os.path.isfile(p)]


def read(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def variant_image(path, variant):
    """BGR image of the variant; the re-saved copies are written once to VARIANT_DIR so every detector sees the same bytes."""
    if VARIANTS[variant] is None:
        return read(path), path
    scale, quality = VARIANTS[variant]
    rel = os.path.relpath(path, ROOT).replace(os.sep, "__").replace(" ", "_")
    out = os.path.join(VARIANT_DIR, variant, os.path.splitext(rel)[0] + ".jpg")
    if not os.path.isfile(out):
        img = read(path)
        h, w = img.shape[:2]
        small = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])
        buf.tofile(out)
    return read(out), out


def detector(name):
    if name == "commfor":
        from forensics_engine.ccmad import commfor_detector as m
        return lambda img, path: m.probability(img)
    if name == "bfree":
        from forensics_engine.ccmad import bfree_detector as m
        return lambda img, path: m.probability(img)
    if name == "ccmad":
        from forensics_engine.adapters import run_ccmad_module
        from forensics_engine.common.image_io import load_image
        return lambda img, path: float(run_ccmad_module(load_image(path))["aigi_probability"])
    raise SystemExit(f"unknown detector {name}")


def done_keys():
    keys = set()
    if os.path.isfile(RESULTS):
        with open(RESULTS) as f:
            for line in f:
                r = json.loads(line)
                keys.add((r["path"], r["variant"], r["detector"]))
    return keys


def run(name):
    os.makedirs(OUT_DIR, exist_ok=True)
    fn = detector(name)
    items = manifest()
    done = done_keys()
    todo = [(p, l, g, v) for p, l, g in items for v in VARIANTS if (os.path.relpath(p, ROOT), v, name) not in done]
    print(f"{name}: {len(todo)} to run ({len(items)} images x {len(VARIANTS)} variants)", flush=True)
    t0 = time.time()
    with open(RESULTS, "a") as f:
        for i, (p, label, group, v) in enumerate(todo, 1):
            rec = {"path": os.path.relpath(p, ROOT), "variant": v, "detector": name, "label": label, "group": group}
            try:
                img, used = variant_image(p, v)
                rec["p"] = fn(img, used)
            except Exception as e:                       # record and keep going
                rec["error"] = f"{type(e).__name__}: {e}"
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if i % 50 == 0:
                print(f"  {i}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
    print("done", flush=True)


def auc(pos, neg):
    if not pos or not neg:
        return None
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))


def report():
    rows = [json.loads(l) for l in open(RESULTS)]
    rows = [r for r in rows if "p" in r]
    dets = sorted({r["detector"] for r in rows})
    groups = sorted({r["group"] for r in rows})
    out = {"threshold": THRESHOLD, "flagged_as_ai": {}, "auc_vs_all_real": {}, "scores_unlabelled": {}}
    print(f"Share flagged as AI at {THRESHOLD} (AI groups: higher is better; real groups: lower is better)\n")
    print(f"{'group':34s} " + " ".join(f"{d + ':' + v:>15s}" for d in dets for v in VARIANTS))
    for g in groups:
        cells, line = {}, []
        for d in dets:
            for v in VARIANTS:
                ps = [r["p"] for r in rows if r["group"] == g and r["detector"] == d and r["variant"] == v]
                rate = (sum(p >= THRESHOLD for p in ps) / len(ps)) if ps else None
                cells[f"{d}:{v}"] = {"n": len(ps), "rate": rate}
                line.append(f"{(f'{100 * rate:.0f}% ({len(ps)})' if rate is not None else '-'):>15s}")
        out["flagged_as_ai"][g] = cells
        print(f"{g:34s} " + " ".join(line))
    print("\nAUC against all real photos of the same variant (generators / AI edits / user images)")
    for d in dets:
        for v in VARIANTS:
            sel = [r for r in rows if r["detector"] == d and r["variant"] == v]
            neg = [r["p"] for r in sel if r["label"] == 0]
            gens = [r["p"] for r in sel if r["label"] == 1 and r["group"] not in EDIT_GROUPS and r["group"] != "user_ai"]
            edits = [r["p"] for r in sel if r["group"] in EDIT_GROUPS]
            a = {"generators": auc(gens, neg), "edits": auc(edits, neg), "n_real": len(neg)}
            out["auc_vs_all_real"][f"{d}:{v}"] = a
            print(f"  {d:8s} {v:7s} generators {a['generators'] or 0:.3f}  edits {a['edits'] or 0:.3f}")
    print("\nPer-image scores, user images and unlabelled folders")
    for r in sorted(rows, key=lambda r: (r["path"], r["detector"], r["variant"])):
        if r["group"] in ("user_ai", "user_edited_real", "testphotos_ai_compression"):
            out["scores_unlabelled"].setdefault(r["path"], {})[f"{r['detector']}:{r['variant']}"] = round(r["p"], 4)
    for p, s in out["scores_unlabelled"].items():
        print(f"  {p}: " + ", ".join(f"{k} {v:.2f}" for k, v in s.items()))
    with open(os.path.join(ROOT, "data", "eval", "ai_detectors_results.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "run":
        run(sys.argv[2])
    elif len(sys.argv) >= 2 and sys.argv[1] == "report":
        report()
    else:
        print(__doc__)
