"""Compares the original landmark index (data/landmark_index) with the extended one (data/landmark_v2/landmark_index,
built by tools/expand_landmark_index.py) through the app's own path: geoclip_locator.locate gives the query CLIP
embedding and GeoCLIP's regions, and landmark_recognition.recognise decides.

    python tools/eval_landmark_index.py features   run GeoCLIP once per photo, cache features (resumable)
    python tools/eval_landmark_index.py report     both indexes on the same cached features

Photo sets:
  held_out   Commons category photos of the landmarks that were kept OUT of the extended index (the fair test)
  street     the 417 geolocation test photos (Mapillary + Commons ground): a pin far from the true GPS is a false pin
  user       the user's own photos in data/eval/user_cases (true place: Empress Market)
Writes data/eval/landmark_index_results.json.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
FEATS = os.path.join(ROOT, "data", "eval", "landmark_test", "features.jsonl")
EMPRESS = (24.8625, 67.02944444)
PIN_OK_KM = 1.0       # a held-out photo counts as correctly recognised when the pin lands within 1 km of its landmark
STREET_OK_KM = 5.0    # a pin on a street test photo is wrong when it is further than this from the photo's GPS


def photo_list():
    import pandas as pd
    import build_landmark_index as base
    out = []
    listing = json.load(open(os.path.join(base.CACHE, "_extra_items.json"), encoding="utf-8"))
    items = {it["qid"]: it for it in json.load(open(os.path.join(base.CACHE, "_items.json"), encoding="utf-8"))}
    for e in listing:
        for t in e["test"] or []:
            p = base.cache_path(t)
            if os.path.isfile(p):
                it = items[e["qid"]]
                out.append({"set": "held_out", "id": t, "path": p, "lat": it["lat"], "lon": it["lon"],
                            "qid": e["qid"], "label": e["label"], "city": e["city"]})
    ov = os.path.join(base.CACHE, "_openverse_items.json")      # tools/expand_landmark_openverse.py
    if os.path.isfile(ov):
        for e in json.load(open(ov, encoding="utf-8")):
            for t in e["test"]:
                p = os.path.join(base.CACHE, "openverse", f"{t['id']}.jpg")
                if os.path.isfile(p):
                    it = items[e["qid"]]
                    out.append({"set": "held_out", "id": f"openverse:{t['id']}", "path": p, "lat": it["lat"],
                                "lon": it["lon"], "qid": e["qid"], "label": e["label"], "city": e["city"]})
    for line in open(os.path.join(ROOT, "data", "eval", "cache", "outputs.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        out.append({"set": "street", "id": f"{r['set']}/{r['file']}", "lat": r["lat"], "lon": r["lon"],
                    "path": os.path.join(ROOT, "data", "eval", r["set"], "images", r["file"]), "group": r["set"]})
    for f in sorted(os.listdir(os.path.join(ROOT, "data", "eval", "user_cases"))):
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            out.append({"set": "user", "id": f, "path": os.path.join(ROOT, "data", "eval", "user_cases", f),
                        "lat": EMPRESS[0], "lon": EMPRESS[1], "label": "Empress Market"})
    return out


def features():
    import cv2
    import torch
    torch.set_num_threads(4)
    from pakgeo.pipeline3 import geoclip_locator
    done = set()
    if os.path.isfile(FEATS):
        done = {json.loads(l)["id"] for l in open(FEATS, encoding="utf-8")}
    todo = [p for p in photo_list() if p["id"] not in done]
    print(f"{len(todo)} photos to run ({len(done)} done)", flush=True)
    with open(FEATS, "a", encoding="utf-8") as f:
        for k, p in enumerate(todo):
            img = cv2.imdecode(np.fromfile(p["path"], dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            gc = geoclip_locator.locate(img)
            rec = {**{k2: v for k2, v in p.items() if k2 != "path"},
                   "clip_feat": [round(float(v), 6) for v in gc["clip_feat"]],
                   "regions": [(c["lat"], c["lon"], c["radius_km"]) for c in gc["candidates"]]}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if k % 25 == 0:
                print(f"  {k + 1}/{len(todo)}", flush=True)
    print("FEATURES DONE", flush=True)


def report():
    from pakgeo.pipeline3 import landmark_recognition as lr
    from pakgeo.pipeline3.landmark_recognition import _km
    rows = [json.loads(l) for l in open(FEATS, encoding="utf-8")]
    dirs = {"original": os.path.join(ROOT, "data"), "extended": os.path.join(ROOT, "data", "landmark_v2")}
    res = {name: [] for name in dirs}
    for name, d in dirs.items():
        for r in rows:
            matches, info = lr.recognise(np.array(r["clip_feat"], dtype=np.float32), regions=r["regions"], data_dir=d)
            top = matches[0] if matches else None
            dist = None if top is None else float(_km(top["lat"], top["lon"], r["lat"], r["lon"]))
            res[name].append({"id": r["id"], "set": r["set"], "city": r.get("city"), "pin": top and top["label"],
                              "pin_km": dist, "ambiguous": bool(top and top["ambiguous"]),
                              "best": info["best"] and info["best"]["label"],
                              "best_margin": info["best"] and round(info["best"]["margin"], 4)})

    def summ(rs, ok_km):
        n = len(rs)
        pins = [x for x in rs if x["pin"]]
        right = [x for x in pins if x["pin_km"] <= ok_km]
        return {"photos": n, "pinned": len(pins), "right": len(right), "wrong": len(pins) - len(right),
                "right_pct": round(100 * len(right) / max(1, n), 1), "wrong_pct": round(100 * (len(pins) - len(right)) / max(1, n), 1)}

    summary = {}
    for name, rs in res.items():
        held = [x for x in rs if x["set"] == "held_out"]
        s = {"held_out_all": summ(held, PIN_OK_KM)}
        for c in sorted({x["city"] for x in held}):
            s[f"held_out_{c}"] = summ([x for x in held if x["city"] == c], PIN_OK_KM)
        s["street_417"] = summ([x for x in rs if x["set"] == "street"], STREET_OK_KM)
        s["user"] = [{k: x[k] for k in ("id", "pin", "pin_km", "best", "best_margin")} for x in rs if x["set"] == "user"]
        summary[name] = s
    changed = [(a["id"], a["pin"], b["pin"]) for a, b in zip(res["original"], res["extended"])
               if a["set"] == "street" and a["pin"] != b["pin"]]
    summary["street_pins_changed"] = changed
    json.dump({"summary": summary, "rows": res}, open(os.path.join(ROOT, "data", "eval", "landmark_index_results.json"), "w",
                                                     encoding="utf-8"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    {"features": features, "report": report}[sys.argv[1]]()
