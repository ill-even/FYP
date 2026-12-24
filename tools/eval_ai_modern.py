"""Tests the AI-image detector on generators released after CC-MAD was trained, and on AI edits of real photos.

    python tools/eval_ai_modern.py download   images from ComplexDataLab/OpenFake (test split + FLUX.2 edit supplement)
    python tools/eval_ai_modern.py run        run_forensics(modules=("ccmad",)) on every image (resumable)
    python tools/eval_ai_modern.py report     catch rate per generator, false alarms on real photos

The files are saved exactly as served (no re-encoding), so the file format does not change the result.
Writes data/eval/ai_modern/results.jsonl and data/eval/ai_modern_results.json.
"""
import glob
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
DS = "ComplexDataLab/OpenFake"
FILTER = "https://datasets-server.huggingface.co/filter"
HEAD = {"User-Agent": "PAKGEO-FYP-eval/1.0 (final year project)"}
OUT = os.path.join(ROOT, "data", "eval", "ai_modern")
RESULTS = os.path.join(OUT, "results.jsonl")
PER_GROUP = 30
# (config, split, column, value, group name)
GROUPS = [("core", "test", "model", m, m) for m in (
    "gpt-image-1.5", "gpt-image-2", "nano-banana-pro", "midjourney-7", "seedream-v5.0", "flux.2-klein-9b",
    "z-image-turbo", "recraft-v3", "ideogram-2.0", "ernie-image", "illustrious")] + [
    ("core", "test", "model", "docci", "real_docci"), ("core", "test", "model", "imagenet", "real_imagenet"),
    ("supplement_edit", "train", "edit_family", "scene_context", "edit_scene_context"),
    ("supplement_edit", "train", "edit_family", "object_subject", "edit_object_subject"),
    ("supplement_edit", "train", "edit_family", "text_symbols", "edit_text_symbols")]


ROWS = "https://datasets-server.huggingface.co/rows"
MAX_OFFSET = {"core": 30000, "supplement_edit": 20000}   # how far to page before giving up on a rare generator


def page(config, split, offset):
    """100 rows at a time (the /filter endpoint for this dataset never finished loading)."""
    import requests
    for attempt in range(6):
        try:
            r = requests.get(ROWS, params={"dataset": DS, "config": config, "split": split, "offset": offset,
                                           "length": 100}, headers=HEAD, timeout=90)
            if r.status_code == 200:
                return r.json()["rows"]
        except Exception:
            pass
        time.sleep(10 * (attempt + 1))
    return None


def download():
    import requests
    for config, split in (("core", "test"), ("supplement_edit", "train")):
        groups = [(col, val, g) for c, sp, col, val, g in GROUPS if c == config]
        for _, _, g in groups:
            os.makedirs(os.path.join(OUT, g), exist_ok=True)
        have = {g: len(os.listdir(os.path.join(OUT, g))) for _, _, g in groups}
        offset = 0
        while min(have.values()) < PER_GROUP and offset < MAX_OFFSET[config]:
            got = page(config, split, offset)
            if not got:
                print(f"  no rows at {config} offset {offset}", flush=True)
                break
            for r in got:
                row = r["row"]
                for col, val, g in groups:
                    if row.get(col) != val or have[g] >= PER_GROUP:
                        continue
                    if row.get("label") == "real" and not g.startswith("real"):
                        continue      # the edit supplement also lists its untouched source photos
                    src = row["image"]["src"]
                    ext = os.path.splitext(src.split("?")[0])[1] or ".jpg"
                    p = os.path.join(OUT, g, f"{r['row_idx']}{ext}")
                    if os.path.isfile(p):
                        continue
                    try:
                        resp = requests.get(src, headers=HEAD, timeout=60)
                        if resp.status_code == 200:
                            open(p, "wb").write(resp.content)
                            have[g] += 1
                    except Exception:
                        pass
            offset += 100
            if offset % 2000 == 0:
                print(f"  {config} offset {offset}: {have}", flush=True)
        print(config, have, flush=True)
    print("DOWNLOAD DONE", flush=True)


def run():
    from forensics_engine.pipeline import run_forensics
    done = set()
    if os.path.isfile(RESULTS):
        done = {json.loads(l)["path"] for l in open(RESULTS, encoding="utf-8")}
    files = sorted(p for p in glob.glob(os.path.join(OUT, "*", "*")) if os.path.relpath(p, ROOT) not in done)
    files += [p for p in glob.glob(os.path.join(ROOT, "data", "eval", "user_cases", "*"))
              if p.lower().endswith((".jpg", ".png")) and os.path.relpath(p, ROOT) not in done]
    print(f"{len(files)} to run", flush=True)
    with open(RESULTS, "a", encoding="utf-8") as f:
        for k, p in enumerate(files):
            rel = os.path.relpath(p, ROOT)
            group = os.path.basename(os.path.dirname(p))
            try:
                out = run_forensics(p, modules=("ccmad",))["module_outputs"]["ccmad"]
                rec = {"path": rel, "group": group, "ok": True, "verdict": out["aigi_verdict"],
                       "p": out["aigi_probability"], "p_original": out.get("ccmad_original_probability")}
            except Exception as exc:
                rec = {"path": rel, "group": group, "ok": False, "error": str(exc)[:200]}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if k % 20 == 0:
                print(f"  {k + 1}/{len(files)}", flush=True)
    print("RUN DONE", flush=True)


def report():
    rows = [json.loads(l) for l in open(RESULTS, encoding="utf-8")]
    out = {}
    for g in sorted({r["group"] for r in rows}):
        rs = [r for r in rows if r["group"] == g and r["ok"]]
        flagged = sum(r["verdict"] == "AI_GENERATED" for r in rs)
        orig = sum((r["p_original"] or 0) >= 0.5 for r in rs)
        out[g] = {"n": len(rs), "flagged_ai": flagged, "flagged_pct": round(100 * flagged / max(1, len(rs)), 1),
                  "original_ccmad_alone_pct": round(100 * orig / max(1, len(rs)), 1)}
    json.dump(out, open(os.path.join(ROOT, "data", "eval", "ai_modern_results.json"), "w", encoding="utf-8"), indent=1)
    for g, v in out.items():
        print(f"{g:24s} n={v['n']:3d}  flagged AI {v['flagged_pct']:5.1f}%   (original CC-MAD alone {v['original_ccmad_alone_pct']:5.1f}%)")


if __name__ == "__main__":
    {"download": download, "run": run, "report": report}[sys.argv[1]]()
