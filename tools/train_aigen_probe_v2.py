"""Version 2 of CC-MAD's CLIP-probe extension: adds 2025-2026 generators, AI edits of real photos and high-quality real
photos to the version 1 training data (tools/train_aigen_probe.py, which stays as it is).

Why: on images it never saw (tools/eval_ai_modern.py, OpenFake test split) version 1 flagged 74% of Nano Banana Pro,
37-77% of AI edits, and 67% of high-quality real camera photos (DOCCI), so part of what it learned was "clean, sharp
photo" rather than "generated".

    python tools/train_aigen_probe_v2.py download   OpenFake TRAIN split + our real Pakistani photos (data/raw/aigen_v2/)
    python tools/train_aigen_probe_v2.py features   CLIP feature + original CC-MAD probability per image (resumable)
    python tools/train_aigen_probe_v2.py train      leave-one-generator-out, then the unseen OpenFake test images,
                                                    the forensic set's genuine photos and the user's images
                                                    -> forensics_engine/ccmad/aigen_probe_v2.pkl (not used by the app
                                                    until it is switched on after these results)
Every image gets the same random resize + JPEG re-save as in version 1 (augment()), real and generated alike.
"""
import glob
import json
import os
import random
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import train_aigen_probe as v1  # noqa: E402

DS = "ComplexDataLab/OpenFake"
RAW = os.path.join(ROOT, "data", "raw", "aigen_v2")
FEATS = os.path.join(RAW, "features_v2.jsonl")
OUT = os.path.join(ROOT, "forensics_engine", "ccmad", "aigen_probe_v2.pkl")
TEST_DIR = os.path.join(ROOT, "data", "eval", "ai_modern")
# OpenFake's TRAIN split holds the 2024-2025 generators; its TEST split (the unseen test, tools/eval_ai_modern.py) holds
# their newer versions (gpt-image-1.5/2, nano-banana-pro, midjourney-7, seedream-v5), so the test is "trained on last
# year's generators, tested on this year's"
MODERN = ("gpt-image-1", "imagen-4.0", "imagen-3.0-002", "ideogram-3.0", "flux-1.1-pro", "flux.2-dev", "flux.2-klein-4b",
          "midjourney-6", "nano-banana-2", "seedream-v4.0", "qwen-image", "grok-2-image-1212", "grok-imagine",
          "hidream-i1-full", "sd-3.5", "sdxl-epic-realism", "mystic", "chroma", "kolors-v1.0")
PER_GEN, N_EDIT, N_REAL_EACH = 120, 300, 300
REALS = ("pexels", "laion")
MAX_ROWS = 80000
SEED = 11


def _save_raw(url, path):
    import requests
    if os.path.isfile(path):
        return True
    for attempt in range(3):
        try:
            r = requests.get(url, headers=v1.HEAD, timeout=60)
            if r.status_code == 200 and len(r.content) > 2000:
                open(path, "wb").write(r.content)
                return True
        except Exception:
            pass
        time.sleep(3)
    return False


def download():
    """Pages through the TRAIN splits (the baseline test images come from the core TEST split, and the edit images used
    in the test are skipped by row index), keeping PER_GEN per generator."""
    os.makedirs(RAW, exist_ok=True)
    test_edit_rows = {os.path.splitext(f)[0] for d in glob.glob(os.path.join(TEST_DIR, "edit_*")) for f in os.listdir(d)}
    want = {**{m: PER_GEN for m in MODERN}, **{f"real-{r}": N_REAL_EACH for r in REALS}}
    have = {k: len(glob.glob(os.path.join(RAW, f"{k}_*"))) for k in want}
    offset, t0 = 0, time.time()
    while any(have[k] < want[k] for k in want) and offset < MAX_ROWS:
        got = v1.rows(DS, "core", "train", offset)
        if not got:
            print(f"  no rows at offset {offset}", flush=True)
            break
        for r in got:
            row = r["row"]
            key = row["model"] if row.get("label") == "fake" else f"real-{row['model']}"
            if key in want and have[key] < want[key]:
                ext = os.path.splitext(row["image"]["src"].split("?")[0])[1] or ".jpg"
                if _save_raw(row["image"]["src"], os.path.join(RAW, f"{key}_{r['row_idx']}{ext}")):
                    have[key] += 1
        offset += 100
        if offset % 5000 == 0:
            print(f"  core offset {offset}: {have} ({time.time() - t0:.0f}s)", flush=True)
    n_edit = len(glob.glob(os.path.join(RAW, "edit_*")))
    offset = 0
    while n_edit < N_EDIT and offset < 40000:
        got = v1.rows(DS, "supplement_edit", "train", offset)
        if not got:
            break
        for r in got:
            row = r["row"]
            if row.get("label") != "fake" or str(r["row_idx"]) in test_edit_rows or n_edit >= N_EDIT:
                continue
            ext = os.path.splitext(row["image"]["src"].split("?")[0])[1] or ".jpg"
            if _save_raw(row["image"]["src"], os.path.join(RAW, f"edit_{r['row_idx']}{ext}")):
                n_edit += 1
        offset += 100
    print(f"DOWNLOAD DONE: {have}, edits {n_edit}", flush=True)


def pakistan_real():
    """Real photos of Pakistan that are NOT in the forensic test set (those 120 genuine photos stay a test)."""
    man = json.load(open(os.path.join(ROOT, "data", "eval", "forensics", "manifest.json")))
    used = {os.path.normpath(m["path"]) for m in man}
    out = []
    for s in ("mapillary", "commons"):
        for p in sorted(glob.glob(os.path.join(ROOT, "data", "eval", s, "images", "*"))):
            if os.path.normpath(os.path.relpath(p, ROOT)) not in used:
                out.append(p)
    random.Random(SEED).shuffle(out)
    return out[:300]


def items():
    out = []
    for p in sorted(glob.glob(os.path.join(RAW, "*"))):
        b = os.path.basename(p)
        if b.startswith("features") or b.startswith("_"):
            continue
        g = b.split("_")[0]
        out.append((p, 0 if g.startswith("real-") else 1, g))
    out += [(p, 0, "real-pakistan") for p in pakistan_real()]
    return out


def _feature(path, rng, augment=True):
    import cv2
    import torch
    from PIL import Image
    from forensics_engine.ccmad.ccmad_module import get_branch_c_backbone, run_ccmad
    processor, model, _, device = get_branch_c_backbone()
    im = Image.open(path).convert("RGB")
    if augment:
        im = v1.augment(im, rng)
    with torch.no_grad():
        h = model(pixel_values=processor(images=[im], return_tensors="pt")["pixel_values"].to(device))
        f = torch.nn.functional.normalize(h.pooler_output, dim=-1).cpu().numpy()[0]
    c = run_ccmad(cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR))["aigi_probability"]
    return f, c


def features():
    import torch
    torch.set_num_threads(4)
    done = {json.loads(l)["path"] for l in open(FEATS, encoding="utf-8")} if os.path.isfile(FEATS) else set()
    todo = [it for it in items() if os.path.relpath(it[0], ROOT) not in done]
    # unseen test images (no augmentation: they are measured as they are)
    tests = [(p, 0 if "real" in os.path.basename(os.path.dirname(p)) else 1, "TEST:" + os.path.basename(os.path.dirname(p)))
             for p in sorted(glob.glob(os.path.join(TEST_DIR, "*", "*")))]
    man = json.load(open(os.path.join(ROOT, "data", "eval", "forensics", "manifest.json")))
    tests += [(os.path.join(ROOT, m["path"]), 0, f"TEST:genuine-{m['group']}") for m in man if m["case"] == "genuine"]
    tests += [(os.path.join(ROOT, m["path"]), 1, f"TEST:old-ai-{m['group']}") for m in man if m["case"] == "ai"]
    tests += [(p, 1, "TEST:user") for p in glob.glob(os.path.join(ROOT, "data", "eval", "user_cases", "*"))
              if p.lower().endswith((".jpg", ".png")) and "real_edit" not in p]
    todo += [t for t in tests if os.path.relpath(t[0], ROOT) not in done]
    print(f"{len(todo)} images to embed", flush=True)
    rng = random.Random(SEED)
    t0 = time.time()
    with open(FEATS, "a", encoding="utf-8") as f:
        for k, (p, y, g) in enumerate(todo):
            try:
                x, c = _feature(p, rng, augment=not g.startswith("TEST:"))
            except Exception as exc:
                print("  skip", p, exc, flush=True)
                continue
            f.write(json.dumps({"path": os.path.relpath(p, ROOT), "y": y, "group": g, "ccmad": float(c),
                                "x": [round(float(v), 5) for v in x]}) + "\n")
            f.flush()
            if k % 50 == 0:
                print(f"  {k + 1}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
    print("FEATURES DONE", flush=True)


def train():
    import pickle
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    old = np.load(v1.FEATS)
    old_c = np.load(os.path.join(v1.RAW, "ccmad_scores.npz"))["train"]
    rows = [json.loads(l) for l in open(FEATS, encoding="utf-8")]
    tr_rows = [r for r in rows if not r["group"].startswith("TEST:")]
    te_rows = [r for r in rows if r["group"].startswith("TEST:")]
    X = np.vstack([old["X"], np.array([r["x"] for r in tr_rows])])
    y = np.r_[old["y"], [r["y"] for r in tr_rows]]
    g = np.r_[old["group"].astype(str), [r["group"] for r in tr_rows]]
    C = np.r_[old_c, [r["ccmad"] for r in tr_rows]]
    XC = np.hstack([X, v1._logit(C)])
    lr = lambda: LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced")
    rng = np.random.default_rng(SEED)
    real_idx = np.where(y == 0)[0]
    real_test = set(rng.choice(real_idx, len(real_idx) // 5, replace=False).tolist())
    results = {"leave_one_generator_out": {}}
    print("leave one new generator out:", flush=True)
    for held in [m for m in MODERN + ("edit",) if (g == m).any()]:
        tr = np.array([i for i in range(len(y)) if (y[i] == 0 and i not in real_test) or (y[i] == 1 and g[i] != held)])
        te = np.array(sorted(real_test) + np.where(g == held)[0].tolist())
        p = lr().fit(XC[tr], y[tr]).predict_proba(XC[te])[:, 1]
        results["leave_one_generator_out"][held] = {
            "auc": round(float(roc_auc_score(y[te], p)), 3), "caught": round(float(np.mean(p[y[te] == 1] >= 0.5)), 3),
            "real_kept": round(float(np.mean(p[y[te] == 0] < 0.5)), 3)}
        print(f"  {held:18s} {results['leave_one_generator_out'][held]}", flush=True)
    final = lr().fit(XC, y)
    v1_clf = pickle.load(open(os.path.join(ROOT, "forensics_engine", "ccmad", "aigen_probe.pkl"), "rb"))["clf"]
    Xt = np.array([r["x"] for r in te_rows])
    Xt_c = np.hstack([Xt, v1._logit(np.array([r["ccmad"] for r in te_rows]))])
    p_v1, p_v2 = v1_clf.predict_proba(Xt_c)[:, 1], final.predict_proba(Xt_c)[:, 1]
    results["unseen_tests"] = {}
    for grp in sorted({r["group"] for r in te_rows}):
        idx = [i for i, r in enumerate(te_rows) if r["group"] == grp]
        yy = te_rows[idx[0]]["y"]
        key = "flagged_ai_pct"
        results["unseen_tests"][grp[5:]] = {"n": len(idx), "is_ai": bool(yy),
                                            "v1 " + key: round(100 * float(np.mean(p_v1[idx] >= 0.5)), 1),
                                            "v2 " + key: round(100 * float(np.mean(p_v2[idx] >= 0.5)), 1)}
    results["user_images"] = {te_rows[i]["path"]: [round(float(p_v1[i]), 3), round(float(p_v2[i]), 3)]
                              for i, r in enumerate(te_rows) if r["group"] == "TEST:user"}
    with open(OUT, "wb") as f:
        pickle.dump({"clf": final, "inputs": "CLIP ViT-L/14 pooler_output (L2-normalised) + logit of CC-MAD's probability",
                     "results": results}, f)
    json.dump(results, open(os.path.join(ROOT, "data", "eval", "aigen_probe_v2_results.json"), "w"), indent=1)
    print(json.dumps(results["unseen_tests"], indent=1))
    print("user images (v1, v2):", results["user_images"])


if __name__ == "__main__":
    {"download": download, "features": features, "train": train}[sys.argv[1]]()
