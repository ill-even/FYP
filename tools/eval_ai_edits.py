"""How well do EDIT-LOC and CC-MAD do on pictures edited by AI tools they never saw (seven editors, tools/ai_edit_pairs.py)?

Every original and its edited copy are scored at the same size and JPEG quality 90, without metadata, so only the
picture itself can give the answer.

    python tools/eval_ai_edits.py run PAIRS PART PARTS     score PAIRS pairs per editor (resumable; PARTS copies in parallel)
    python tools/eval_ai_edits.py report
"""
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import ai_edit_pairs as P  # noqa: E402

TAG = os.environ.get("PAKGEO_EVAL_TAG", "before")          # one result set per model version
OUT = os.path.join(ROOT, "data", "eval", "ai_edits", TAG)


def jpeg(img):
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1], cv2.IMREAD_COLOR)


def run(n, part, parts):
    import torch
    torch.set_num_threads(2)
    from forensics_engine.ccmad import clip_probe, run_ccmad
    from forensics_engine.edit_loc import run_edit_loc
    os.makedirs(OUT, exist_ok=True)
    done = set()
    for f in glob.glob(os.path.join(OUT, "*.jsonl")):
        done |= {json.loads(l)["name"] for l in open(f, encoding="utf-8")}
    jobs = [(ed, *p) for ed in P.TEST for p in P.pairs(ed)[::max(1, 80 // n)][:n]]
    t0 = time.time()
    with open(os.path.join(OUT, f"part{part}.jsonl"), "a", encoding="utf-8") as out:
        for k, (ed, name, real, fake) in enumerate(jobs):
            if k % parts != part or name in done:
                continue
            two = P.same_size(P.read(real), P.read(fake))
            row = {"name": name, "editor": ed, "kind": name[len(ed) + 1:].split("_")[0], "shape_changed": two is None}
            if two is None:
                fk = P.read(fake)
                s = min(1, 1024 / max(fk.shape[:2]))
                two = P.read(real), cv2.resize(fk, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                info, mask = {"ok": False}, None
            else:
                mask, info = P.edit_mask(*two)
            row["mask"] = info
            for side, img in zip(("real", "fake"), two):
                img = jpeg(img)
                loc = run_edit_loc(img)
                p = run_ccmad(img)["aigi_probability"]
                if clip_probe.available():
                    p = clip_probe.score(img, p)["combined_probability"]
                row[side] = {"loc_score": float(loc["integrity_score"]), "ai": float(p),
                             "loc_found": bool(loc["integrity_score"] >= loc["det_threshold"] and loc["regions"])}
                if side == "fake" and info["ok"]:
                    g, b = mask > 0, loc["heatmap"] >= 0.5
                    row["f1"] = float(2 * (g & b).sum() / (g.sum() + b.sum() + 1e-9))
            out.write(json.dumps(row) + "\n")
            out.flush()
    print(f"part {part} done in {time.time() - t0:.0f}s")


def report():
    rows = [json.loads(l) for f in glob.glob(os.path.join(OUT, "*.jsonl")) for l in open(f, encoding="utf-8")]

    def line(rs):
        m = lambda v: round(100 * float(np.mean(v)), 1) if len(v) else None
        f1 = [r["f1"] for r in rs if "f1" in r]
        d = {"pairs": len(rs)}
        for side in ("fake", "real"):
            d[side] = {"editloc_yes": m([r[side]["loc_found"] for r in rs]), "ai_yes": m([r[side]["ai"] >= .8 for r in rs]),
                       "ai_yes_or_not_sure": m([r[side]["ai"] >= .5 for r in rs]),
                       "either_yes": m([r[side]["loc_found"] or r[side]["ai"] >= .8 for r in rs])}
        d["mask_usable"] = len(f1)
        d["pixel_f1"] = round(float(np.mean(f1)), 3) if f1 else None
        return d
    from sklearn.metrics import roc_auc_score
    y = [0] * len(rows) + [1] * len(rows)
    res = {"all": line(rows), "auc": {k: round(float(roc_auc_score(y, [r["real"][k] for r in rows] + [r["fake"][k] for r in rows])), 3)
                                      for k in ("loc_score", "ai")}}
    for key in ("editor", "kind"):
        res[key] = {v: line([r for r in rows if r[key] == v]) for v in sorted({r[key] for r in rows})}
    json.dump(res, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print("all", res["all"], "\nAUC", res["auc"])
    for key in ("editor", "kind"):
        for v, d in res[key].items():
            print(f"{v:18s} n={d['pairs']:3d}  edited: boxes {d['fake']['editloc_yes']}  AI yes {d['fake']['ai_yes']}  not sure+ "
                  f"{d['fake']['ai_yes_or_not_sure']} | real: boxes {d['real']['editloc_yes']}  AI yes {d['real']['ai_yes']} | F1 {d['pixel_f1']} ({d['mask_usable']})")


if __name__ == "__main__":
    run(*map(int, sys.argv[2:5])) if sys.argv[1] == "run" else report()
