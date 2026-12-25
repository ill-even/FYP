"""Version 3 of CC-MAD's CLIP-probe extension: version 2's training data plus 600 AI-generated Pakistani scenes, so the
probe stops treating "looks like Pakistan" as "real" (version 2 saw 300 real Pakistani photos and no AI Pakistani ones;
the team's own AI street images of Pakistan scored only 2-26% AI).

The 600 images (tools/gen_pk_ai.py, run on Colab) are Stable Diffusion 2 inpaintings of version 2's own 300 Pakistani
training photos: "full" redraws the whole scene from a Pakistani prompt, "partial" redraws 15-40% of the photo.
Versions 1 and 2 stay as they are; the app uses version 3 only after these results are checked.

    python tools/train_aigen_probe_v3.py features   CLIP feature + CC-MAD probability of the new images and new tests
    python tools/train_aigen_probe_v3.py train      -> forensics_engine/ccmad/aigen_probe_v3.pkl + data/eval/aigen_probe_v3_results.json

Tests
  held-out scenes   5 folds over the 300 Pakistani photos: a fold's real photos AND the AI images made from them are left
                    out of training together, so v3 is scored on scenes it never saw in either form (v2's score on the same
                    real photos is optimistic: v2 trained on them)
  unseen generators the OpenFake test split, the forensic set's genuine/AI photos and the user's images (as in v2)
  team test photos  the 51 geolocation test photos (real photos; a false-alarm check) and "Test Photos/AI + Compression"
"""
import glob
import json
import os
import pickle
import random
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import train_aigen_probe as v1  # noqa: E402
import train_aigen_probe_v2 as v2  # noqa: E402

PK = os.path.join(ROOT, "data", "raw", "aigen_pk")
FEATS = os.path.join(PK, "features_v3.jsonl")
OUT = os.path.join(ROOT, "forensics_engine", "ccmad", "aigen_probe_v3.pkl")
RESULTS = os.path.join(ROOT, "data", "eval", "aigen_probe_v3_results.json")
SEED = 13
FOLDS = 5
# Chosen on the held-out Pakistani scenes (not on the test sets): with both kinds at full weight, real photos were flagged
# 4-17x more often (Mapillary 0 -> 17%); "partial" inpaintings send the whole photo through the VAE, look almost real and
# taught the probe that "almost real" means AI. Full redraws only, at half weight, keep v2's false-alarm rate on the
# team's test photos (3.9%) and its threshold (0.50, the 98th percentile of the held-out real Pakistani photos).
KINDS = ("pk-full",)
PK_WEIGHT = 0.5
TEST_PHOTO_DIRS = ("Test Photos", "Test Photos (poor results, not for demo)")
AICOMP = os.path.join(ROOT, "Test Photos", "AI + Compression")
IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".jfif")


def _norm(p):
    return os.path.normpath(p).lower()


def new_items():
    gen = [json.loads(l) for l in open(os.path.join(PK, "generated.jsonl"), encoding="utf-8")]
    srcs = [_norm(s) for s in json.load(open(os.path.join(PK, "sources.json")))]
    out = []
    for g in gen:
        fold = srcs.index(_norm(g["source"])) % FOLDS
        out.append((os.path.join(PK, g["out"]), 1, f"pk-{g['kind']}", {"source": g["source"], "fold": fold}))
    tests = []
    for d in TEST_PHOTO_DIRS:
        for p in sorted(glob.glob(os.path.join(ROOT, d, "*", "*"))):
            if p.lower().endswith(IMG_EXT) and "AI + Compression" not in p:
                tests.append((p, 0, "TEST:team-test-photos", {}))
    for p in sorted(glob.glob(os.path.join(AICOMP, "*"))):
        if p.lower().endswith(IMG_EXT):
            tests.append((p, -1, "TEST:ai-compression-folder", {}))    # -1: label not known
    return out + tests


def features():
    import torch
    torch.set_num_threads(4)
    done = {json.loads(l)["path"] for l in open(FEATS, encoding="utf-8")} if os.path.isfile(FEATS) else set()
    todo = [it for it in new_items() if os.path.relpath(it[0], ROOT) not in done]
    print(f"{len(todo)} images to embed", flush=True)
    rng = random.Random(SEED)
    t0 = time.time()
    with open(FEATS, "a", encoding="utf-8") as f:
        for k, (p, y, g, extra) in enumerate(todo):
            try:
                x, c = v2._feature(p, rng, augment=not g.startswith("TEST:"))
            except Exception as exc:
                print("  skip", p, exc, flush=True)
                continue
            f.write(json.dumps({"path": os.path.relpath(p, ROOT), "y": y, "group": g, "ccmad": float(c), **extra,
                                "x": [round(float(v), 5) for v in x]}) + "\n")
            f.flush()
            if k % 50 == 0:
                print(f"  {k + 1}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
    print("FEATURES DONE", flush=True)


def _lr():
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced")


def _fit(X_old, y_old, rows, feat):
    w = np.r_[np.ones(len(y_old)), [PK_WEIGHT if r["group"].startswith("pk-") else 1.0 for r in rows]]
    return _lr().fit(np.vstack([X_old, feat(rows)]), np.r_[y_old, [r["y"] for r in rows]], sample_weight=w)


def train():
    from sklearn.metrics import roc_auc_score
    old = np.load(v1.FEATS)
    old_c = np.load(os.path.join(v1.RAW, "ccmad_scores.npz"))["train"]
    r2 = [json.loads(l) for l in open(v2.FEATS, encoding="utf-8")]
    r3 = [json.loads(l) for l in open(FEATS, encoding="utf-8")]
    tr2 = [r for r in r2 if not r["group"].startswith("TEST:")]
    pk_all = [r for r in r3 if r["group"].startswith("pk-")]
    pk_ai = [r for r in pk_all if r["group"] in KINDS]
    tests = [r for r in r2 + r3 if r["group"].startswith("TEST:")]
    srcs = [_norm(s) for s in json.load(open(os.path.join(PK, "sources.json")))]
    fold_of = {_norm(os.path.join(ROOT, s)): i % FOLDS for i, s in enumerate(srcs)}
    for r in tr2:
        r["fold"] = fold_of.get(_norm(os.path.join(ROOT, r["path"]))) if r["group"] == "real-pakistan" else None
    print(f"v2 training rows {len(tr2)}, new AI Pakistani {len(pk_ai)}, tests {len(tests)}", flush=True)

    feat = lambda rows: np.hstack([np.array([r["x"] for r in rows]), v1._logit(np.array([r["ccmad"] for r in rows]))])
    X_old = np.hstack([old["X"], v1._logit(old_c)])
    y_old = old["y"]
    v2_clf = pickle.load(open(v2.OUT, "rb"))["clf"]
    results = {"held_out_scenes": {}, "unseen_tests": {}}

    # 1. held-out Pakistani scenes
    agg = {"v2_real_kept": [], "v3_real_kept": [], "v2_ai_caught": [], "v3_ai_caught": [],
           "v3_full_caught": [], "v3_partial_caught": [], "v2_full_caught": [], "v2_partial_caught": []}
    for f in range(FOLDS):
        tr = [r for r in tr2 if r.get("fold") != f] + [r for r in pk_ai if r["fold"] != f]
        te_real = [r for r in tr2 if r.get("fold") == f]
        te_ai = [r for r in pk_all if r["fold"] == f]          # both kinds are scored, even the one not trained on
        clf = _fit(X_old, y_old, tr, feat)
        for name, model in (("v2", v2_clf), ("v3", clf)):
            pr = model.predict_proba(feat(te_real))[:, 1]
            pa = model.predict_proba(feat(te_ai))[:, 1]
            agg[f"{name}_real_kept"] += list(pr < 0.5)
            agg[f"{name}_ai_caught"] += list(pa >= 0.5)
            for kind in ("full", "partial"):
                agg[f"{name}_{kind}_caught"] += [p >= 0.5 for p, r in zip(pa, te_ai) if r["group"] == f"pk-{kind}"]
    results["held_out_scenes"] = {k: round(100 * float(np.mean(v)), 1) for k, v in agg.items()}
    results["held_out_scenes"]["note"] = ("percent; v2 trained on these real photos (optimistic for v2 on real_kept) and "
                                          "never saw the AI versions")
    print("held-out scenes:", json.dumps(results["held_out_scenes"]), flush=True)

    # 2. final model on everything, then the unseen tests
    allrows = tr2 + pk_ai
    final = _fit(X_old, y_old, allrows, feat)
    p2, p3 = v2_clf.predict_proba(feat(tests))[:, 1], final.predict_proba(feat(tests))[:, 1]
    for grp in sorted({r["group"] for r in tests}):
        idx = [i for i, r in enumerate(tests) if r["group"] == grp]
        yy = tests[idx[0]]["y"]
        results["unseen_tests"][grp[5:]] = {"n": len(idx), "is_ai": None if yy == -1 else bool(yy),
                                            "v2 flagged_ai_pct": round(100 * float(np.mean(p2[idx] >= 0.5)), 1),
                                            "v3 flagged_ai_pct": round(100 * float(np.mean(p3[idx] >= 0.5)), 1)}
    lab = [i for i, r in enumerate(tests) if r["y"] in (0, 1) and not r["group"].startswith("TEST:team")]
    yl = np.array([tests[i]["y"] for i in lab])
    results["unseen_auc"] = {"v2": round(float(roc_auc_score(yl, p2[lab])), 3),
                             "v3": round(float(roc_auc_score(yl, p3[lab])), 3)}
    results["per_image"] = {tests[i]["path"]: [round(float(p2[i]), 3), round(float(p3[i]), 3)]
                            for i, r in enumerate(tests) if r["group"] in ("TEST:user", "TEST:ai-compression-folder")}
    with open(OUT, "wb") as fh:
        pickle.dump({"clf": final, "inputs": "CLIP ViT-L/14 pooler_output (L2-normalised) + logit of CC-MAD's probability",
                     "results": results, "training": {"kinds": KINDS, "pk_weight": PK_WEIGHT}}, fh)
    json.dump(results, open(RESULTS, "w"), indent=1)
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    {"features": features, "train": train}[sys.argv[1]]()
