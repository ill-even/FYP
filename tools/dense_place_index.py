"""Exact-spot index from the dense Mapillary photos (tools/mapillary_dense.py) for pakgeo/pipeline3/place_recognition.py.

    python tools/dense_place_index.py bundle Karachi      zip a city's photos for Colab -> _prep/colab/dense_karachi.zip
    python tools/dense_place_index.py bundle pending p1   every downloaded photo not yet described -> dense_p1.zip
    python tools/dense_place_index.py import <zip>...     MegaLoc results from Colab (_prep/colab/megaloc_dense_colab.ipynb)
    python tools/dense_place_index.py eval [N]            held-out test on N query photos -> data/eval/dense_megaloc_results.json
    python tools/dense_place_index.py build               data/place_index/megaloc_emb.npy + meta.parquet

Test: the query photo's whole drive (Mapillary sequence) is hidden from the database, so a match must come from another
drive past the same spot. "Answerable" queries are those with a photo from another drive within 100 m. For every
threshold on the best similarity and on support (how many of the top 5 lie within 250 m of the best one) the table
gives how many photos would get a pin and how many of those pins are right within 100 m / 250 m.
The 13,210 older city photos (data/raw/street_city, already described by tools/pilot_megaloc.py) are added to the
database for cities the dense set does not cover yet.
"""
import glob
import json
import os
import sys
import zipfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
SF = os.environ.get("PAKGEO_REGION") == "san_francisco"      # second region: own photos, results and index folder
DENSE = os.path.join(ROOT, "data", "raw", "street_dense" + ("_sf" if SF else ""))
DENSE_EMB = os.path.join(DENSE, "_megaloc")
OLD = os.path.join(ROOT, "data", "raw", "street_city")
OUT_IDX = os.path.join(ROOT, "data", "place_index" + ("_sf" if SF else ""))
RESULTS = os.path.join(ROOT, "data", "eval", "dense_megaloc_results.json")
TOP_K = 5
AGREE_KM = 0.25


def _hav(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def _described():
    ids = set()
    for f in glob.glob(os.path.join(DENSE_EMB, "*.npz")):
        ids |= {str(i) for i in np.load(f)["ids"]}
    return ids


def bundle(city, name=None):
    """city: a city name, or 'pending' = every downloaded photo that has no MegaLoc descriptor yet."""
    recs = [json.loads(l) for l in open(os.path.join(DENSE, "_selected.jsonl"), encoding="utf-8")]
    if city == "pending":
        done = _described()
        ids = [r["id"] for r in recs if r["id"] not in done]
    else:
        ids = [r["id"] for r in recs if r["city"].lower().startswith(city.lower())]
    name = name or city.lower().split("/")[0]
    out = os.path.join(ROOT, "_prep", "colab", f"dense_{name.replace(' ', '_')}.zip")
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
        for i in ids:
            p = os.path.join(DENSE, "img", f"{i}.jpg")
            if os.path.isfile(p):
                z.write(p, f"img/{i}.jpg")
                n += 1
    print(f"{out}: {n} of {len(ids)} {city} photos, {os.path.getsize(out) / 1e9:.2f} GB")


def import_zip(paths):
    os.makedirs(DENSE_EMB, exist_ok=True)
    for p in paths:
        name = os.path.basename(p)[:-4]
        with zipfile.ZipFile(p) as z:
            for m in z.namelist():
                if m.endswith(".npz"):
                    dst = os.path.join(DENSE_EMB, f"{name}__{os.path.basename(m)}")
                    with z.open(m) as src, open(dst, "wb") as f:
                        f.write(src.read())
        print("imported", p)


def _load():
    """(emb float16 [N, D] L2-normalised, meta list of dicts) for dense + older photos, one row per photo id."""
    import csv  # noqa: F401
    meta = {}
    for l in open(os.path.join(DENSE, "_selected.jsonl"), encoding="utf-8"):
        r = json.loads(l)
        meta[r["id"]] = {"id": r["id"], "lat": r["lat"], "lon": r["lon"], "city": r["city"], "province": r.get("province"),
                         "sequence": r.get("sequence"), "set": "dense"}
    old = {}
    for l in [] if SF else open(os.path.join(OLD, "_listing.jsonl"), encoding="utf-8"):
        r = json.loads(l)
        old[r["id"]] = {"id": r["id"], "lat": r["lat"], "lon": r["lon"], "city": r["city"], "province": r.get("province"),
                        "sequence": r.get("sequence"), "set": "old"}
    embs, rows, seen = [], [], set()
    for src, files, table in ((DENSE_EMB, sorted(glob.glob(os.path.join(DENSE_EMB, "*.npz"))), meta),
                              (OLD, sorted(glob.glob(os.path.join(OLD, "_megaloc", "*.npz"))), old)):
        for f in files:
            z = np.load(f)
            keep = [k for k, i in enumerate(z["ids"]) if str(i) in table and str(i) not in seen]
            if not keep:
                continue
            embs.append(z["emb"][keep].astype(np.float16))
            for k in keep:
                i = str(z["ids"][k])
                seen.add(i)
                rows.append(table[i])
    emb = np.concatenate(embs).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8
    dense_cities = {r["city"] for r in rows if r["set"] == "dense"}
    keep = [k for k, r in enumerate(rows) if r["set"] == "dense"]          # same database as the shipped index
    return emb[keep].astype(np.float16), [rows[k] for k in keep]


def evaluate(n_queries=1500, only_city=None):
    emb, rows = _load()
    lat = np.array([r["lat"] for r in rows])
    lon = np.array([r["lon"] for r in rows])
    seq = np.array([r["sequence"] or r["id"] for r in rows])
    city = np.array([r["city"] for r in rows])
    rng = np.random.default_rng(20261227)
    dense_idx = np.array([k for k, r in enumerate(rows) if r["set"] == "dense" and (only_city is None or r["city"] == only_city)])
    q_idx = rng.choice(dense_idx, size=min(n_queries, len(dense_idx)), replace=False)
    db32 = emb.astype(np.float32)
    res = []
    for qi in q_idx:
        sims = db32 @ db32[qi]
        sims[seq == seq[qi]] = -1.0
        top = np.argsort(-sims)[:TOP_K]
        b = top[0]
        d_best = float(_hav(lat[qi], lon[qi], lat[b], lon[b]))
        support = int(sum(_hav(lat[b], lon[b], lat[i], lon[i]) <= AGREE_KM for i in top[1:]))
        others = seq != seq[qi]
        answerable = bool((_hav(lat[qi], lon[qi], lat[others], lon[others]) <= 0.1).any())
        res.append({"sim": float(sims[b]), "support": support, "err_km": d_best, "answerable": answerable,
                    "city": str(city[qi])})
    sims = np.array([r["sim"] for r in res])
    sup = np.array([r["support"] for r in res])
    err = np.array([r["err_km"] for r in res])
    ans = np.array([r["answerable"] for r in res])
    out = {"database_photos": len(rows), "queries": len(res), "answerable_pct": round(100 * ans.mean(), 1),
           "all": {"within_100m_pct": round(100 * (err <= 0.1).mean(), 1), "within_250m_pct": round(100 * (err <= 0.25).mean(), 1),
                   "within_1km_pct": round(100 * (err <= 1).mean(), 1)},
           "answerable": {"within_100m_pct": round(100 * (err[ans] <= 0.1).mean(), 1),
                          "within_250m_pct": round(100 * (err[ans] <= 0.25).mean(), 1)},
           "per_city": {}, "calibration": []}
    for c in sorted(set(r["city"] for r in res)):
        m = np.array([r["city"] == c for r in res])
        out["per_city"][c] = {"n": int(m.sum()), "within_250m_pct": round(100 * (err[m] <= 0.25).mean(), 1)}
    for smin in [0.0] + [round(float(x), 3) for x in np.quantile(sims, [0.5, 0.7, 0.8, 0.9, 0.95, 0.98])]:
        for kmin in (0, 1, 2, 3):
            m = (sims >= smin) & (sup >= kmin)
            if m.sum() < 10:
                continue
            out["calibration"].append({"sim_min": smin, "support_min": kmin, "pinned_pct": round(100 * m.mean(), 1),
                                       "n": int(m.sum()), "right_100m_pct": round(100 * (err[m] <= 0.1).mean(), 1),
                                       "right_250m_pct": round(100 * (err[m] <= 0.25).mean(), 1)})
    bands = [(0.353, 0), (0.277, 0), (0.217, 1), (0.19, 0)]
    taken = np.zeros(len(res), bool)
    out["bands"] = []
    for smin, kmin in bands:                     # exclusive bands, strongest first (what place_recognition.TIERS uses)
        m = (sims >= smin) & (sup >= kmin) & ~taken
        taken |= m
        out["bands"].append({"sim_min": smin, "support_min": kmin, "n": int(m.sum()), "pinned_pct": round(100 * m.mean(), 1),
                             "right_100m_pct": round(100 * (err[m] <= 0.1).mean(), 1) if m.any() else None,
                             "right_250m_pct": round(100 * (err[m] <= 0.25).mean(), 1) if m.any() else None,
                             "right_1km_pct": round(100 * (err[m] <= 1).mean(), 1) if m.any() else None})
    out["queries_detail"] = res
    out["query_city"] = only_city or "all"
    json.dump(out, open(RESULTS if only_city is None else RESULTS.replace(".json", f"_{only_city.split('/')[0].lower().replace(' ', '_')}.json"),
                        "w", encoding="utf-8"), indent=1)
    for b in out["bands"]:
        print("  band", b)
    print(json.dumps({k: v for k, v in out.items() if k != "calibration"}, indent=1))
    for c in out["calibration"]:
        print(f"  sim>={c['sim_min']:.3f} support>={c['support_min']}  pinned {c['pinned_pct']:5.1f}% (n={c['n']:4d})  "
              f"right 100 m {c['right_100m_pct']:5.1f}%  250 m {c['right_250m_pct']:5.1f}%")


def build():
    """Dense photos only: the confidences were measured on them; the older 256 px photos were far weaker in the pilot."""
    import pandas as pd
    emb, rows = _load()
    keep = [k for k, r in enumerate(rows) if r["set"] == "dense"]
    emb, rows = emb[keep], [rows[k] for k in keep]
    os.makedirs(OUT_IDX, exist_ok=True)
    np.save(os.path.join(OUT_IDX, "megaloc_emb.npy"), emb)
    pd.DataFrame([{k: r[k] for k in ("id", "lat", "lon", "city", "province", "sequence")} for r in rows]).to_parquet(
        os.path.join(OUT_IDX, "meta.parquet"), index=False)
    by = {}
    for r in rows:
        by[r["city"]] = by.get(r["city"], 0) + 1
    print(f"index: {len(rows)} photos, {emb.nbytes / 1e6:.0f} MB", by)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "bundle":
        bundle(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    elif cmd == "import":
        import_zip(sys.argv[2:])
    elif cmd == "eval":
        evaluate(int(sys.argv[2]) if len(sys.argv) > 2 else 1500, sys.argv[3] if len(sys.argv) > 3 else None)
    elif cmd == "build":
        build()
