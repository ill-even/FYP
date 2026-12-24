"""Runs the full desktop app (desktop.engine.run_case) on the team's own test photos and scores the location against the
province folder each photo sits in ("Test Photos/<province>/..." and "Test Photos (poor results, not for demo)/...").

    python tools/eval_test_photos.py run base     the app as it is (AI vision assist off)
    python tools/eval_test_photos.py run vlm      the same with the local vision model (Ollama) switched on
    python tools/eval_test_photos.py report       -> data/eval/test_photos_results.json

Only the province is known for these photos, so the scores are province-level: is the top answer in the right province,
and is any of the top 5. Every answer (place, distance from the other variant, the AI vision text) is also kept so the
exact-place results can be checked by hand. Resumable: finished photos are skipped.
"""
import glob
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT_DIR = os.path.join(ROOT, "data", "eval", "test_photos")
FOLDERS = {"Test Photos": "demo", "Test Photos (poor results, not for demo)": "poor"}
PROVINCE = {"Balochistan": "Balochistan", "Islamabad": "Islamabad Capital Territory", "Kashmir": "Azad Kashmir",
            "kpk": "Khyber Pakhtunkhwa", "Punjab": "Punjab", "Sindh": "Sindh"}


def photos():
    out = []
    for folder, group in FOLDERS.items():
        for sub, prov in PROVINCE.items():
            for p in sorted(glob.glob(os.path.join(ROOT, folder, sub, "*"))):
                if os.path.isfile(p):
                    out.append((p, group, prov))
    return out


def run(variant):
    import torch
    torch.set_num_threads(4)
    from desktop import config
    from desktop.engine import run_case
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"{variant}.jsonl")
    done = {json.loads(l)["path"] for l in open(path, encoding="utf-8")} if os.path.isfile(path) else set()
    settings = config.load_settings()
    settings["ai_vision"] = variant == "vlm"
    if variant == "vlm":
        os.environ["PAKGEO_AI_VISION_BACKEND"] = "ollama"
    todo = [t for t in photos() if os.path.relpath(t[0], ROOT) not in done]
    print(f"{len(todo)} photos to run ({variant})", flush=True)
    for k, (p, group, prov) in enumerate(todo):
        t0 = time.time()
        try:
            res = run_case(p, settings)
        except Exception as exc:
            print("  failed", p, exc, flush=True)
            continue
        geo = res["geolocation"]
        cands = [{k2: c[k2] for k2 in ("lat", "lon", "radius_km", "score", "province")} | {"evidence": c["evidence"][:4]}
                 for c in geo["candidates"][:5]]
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"path": os.path.relpath(p, ROOT), "group": group, "truth_province": prov,
                                "candidates": cands, "seconds": round(time.time() - t0, 1),
                                "p3_notes": (geo.get("pipelines") or {}).get("visual", {}).get("notes")
                                if isinstance(geo.get("pipelines"), dict) else None}) + "\n")
        top = cands[0]["province"] if cands else None
        print(f"  {k + 1}/{len(todo)} {os.path.basename(p)[:40]:40s} truth {prov:28s} top {top} "
              f"({time.time() - t0:.0f}s)", flush=True)
    print("RUN DONE", variant, flush=True)


def _score(rows):
    n = len(rows)
    top1 = sum(bool(r["candidates"]) and r["candidates"][0]["province"] == r["truth_province"] for r in rows)
    top5 = sum(any(c["province"] == r["truth_province"] for c in r["candidates"]) for r in rows)
    none = sum(not r["candidates"] for r in rows)
    return {"n": n, "top1_province_pct": round(100 * top1 / max(1, n), 1),
            "top5_province_pct": round(100 * top5 / max(1, n), 1), "no_answer": none}


def report():
    res = {}
    for variant in ("base", "vlm"):
        path = os.path.join(OUT_DIR, f"{variant}.jsonl")
        if not os.path.isfile(path):
            continue
        rows = [json.loads(l) for l in open(path, encoding="utf-8")]
        res[variant] = {"all": _score(rows), **{g: _score([r for r in rows if r["group"] == g]) for g in FOLDERS.values()}}
    json.dump(res, open(os.path.join(ROOT, "data", "eval", "test_photos_results.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"run": lambda: run(sys.argv[2]), "report": report}[sys.argv[1]]()
