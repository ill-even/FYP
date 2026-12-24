"""Fine-tunes GeoCLIP for Pakistan on the CPU, using the street index we already have.

    python tools/train_geoclip_pk_adapter.py            (about 10-20 minutes on a laptop CPU)

GeoCLIP was trained on photos from all over the world, and only a small share of them come from Pakistan, so on its own
it places a Pakistani street at roughly city or regional level. Our street index (notebook 03) already holds 155,208
geotagged Pakistani photos encoded with GeoCLIP's own image encoder, so the expensive part of fine-tuning, running
the image encoder, is already done. This script trains a small adapter on top of those features:

    f' = normalise(f + f W + b)          W starts at zero, so before training the adapter changes nothing

scored against GeoCLIP's (frozen) location features of our Pakistan grid, with a soft target around the photo's
true position. The split is by map area (0.1 degree cells, about 11 km): every photo of a held-out cell is used only
for testing, so the test measures places the adapter has never seen. Training samples are re-weighted so that each
province counts the same (Sindh, mostly Karachi, is 72% of the index).

Output: data/geoclip_pk_adapter/adapter.pt and adapter_config.json (with the measured before/after results).
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("PAKGEO_DATA_DIR", os.path.join(ROOT, "data"))
OUT = os.path.join(ROOT, "data", "geoclip_pk_adapter")

CELL_DEG = 0.1            # spatial split unit
TEST_EVERY = 5            # 1 in 5 cells is held out
TEST_PER_PROVINCE = 400   # balanced test set
SIGMA_KM = 10.0           # width of the soft target around the true position
STEPS = 4000
BATCH = 512
LR = 1e-3
SEED = 0


def cell_hash(lat, lon):
    a = np.floor(lat / CELL_DEG).astype(np.int64)
    b = np.floor(lon / CELL_DEG).astype(np.int64)
    return (a * 73856093 ^ b * 19349663) % 1000003


def km_matrix(lat1, lon1, lat2, lon2):
    """[n] x [g] great-circle distances in km (torch)."""
    p = math.pi / 180
    la1, lo1 = lat1[:, None] * p, lon1[:, None] * p
    la2, lo2 = lat2[None, :] * p, lon2[None, :] * p
    a = torch.sin((la2 - la1) / 2) ** 2 + torch.cos(la1) * torch.cos(la2) * torch.sin((lo2 - lo1) / 2) ** 2
    return 12742 * torch.asin(torch.sqrt(a.clamp(0, 1)))


class Adapter(torch.nn.Module):
    def __init__(self, dim, scale, prior_weight):
        super().__init__()
        self.W = torch.nn.Parameter(torch.zeros(dim, dim))
        self.b = torch.nn.Parameter(torch.zeros(dim))
        self.log_scale = torch.nn.Parameter(torch.tensor(float(math.log(scale))))
        self.prior_weight = torch.nn.Parameter(torch.tensor(float(prior_weight)))

    def forward(self, f):
        return torch.nn.functional.normalize(f + f @ self.W + self.b, dim=-1)


def evaluate(name, logits_fn, f, lat, lon, prov, g_lat, g_lon, g_prov):
    preds = []
    with torch.no_grad():
        for i in range(0, len(f), 1024):
            preds.append(logits_fn(f[i:i + 1024]).argmax(-1))
    pred = torch.cat(preds)
    err = km_matrix(lat, lon, g_lat, g_lon).gather(1, pred[:, None])[:, 0].numpy() if len(f) <= 4096 else None
    if err is None:
        err = np.concatenate([km_matrix(lat[i:i + 1024], lon[i:i + 1024], g_lat, g_lon)
                              .gather(1, pred[i:i + 1024, None])[:, 0].numpy() for i in range(0, len(f), 1024)])
    pp = np.array([g_prov[k] for k in pred.numpy()])
    res = {"median_km": float(np.median(err)), "within_25km": float(np.mean(err < 25)),
           "within_100km": float(np.mean(err < 100)), "province_acc": float(np.mean(pp == prov))}
    per = {}
    for pv in sorted(set(prov)):
        m = prov == pv
        per[pv] = {"n": int(m.sum()), "median_km": round(float(np.median(err[m])), 1), "province_acc": round(float(np.mean(pp[m] == pv)), 3)}
    res["macro_province_acc"] = float(np.mean([v["province_acc"] for v in per.values()]))
    res["macro_median_km"] = float(np.mean([v["median_km"] for v in per.values()]))
    res["per_province"] = per
    print(f"{name:28s} median {res['median_km']:6.1f} km | <25 km {100 * res['within_25km']:4.1f}% | <100 km "
          f"{100 * res['within_100km']:4.1f}% | province {100 * res['province_acc']:4.1f}% (macro "
          f"{100 * res['macro_province_acc']:4.1f}%, macro median {res['macro_median_km']:.1f} km)", flush=True)
    return res


def main():
    import pandas as pd
    from pakgeo.pipeline3 import geoclip_locator as gl
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    emb = np.load(os.path.join(ROOT, "data", "street_index", "street_embeddings.npy")).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9
    meta = pd.read_parquet(os.path.join(ROOT, "data", "street_index", "street_meta.parquet"))
    lat_all, lon_all = meta["lat"].to_numpy(), meta["lon"].to_numpy()
    prov_all = meta["province"].to_numpy()
    m = gl._model()
    pts, loc_feats, g_prov, prior = gl._pakistan_gallery()
    scale = float(m.logit_scale.exp())
    g_lat = torch.tensor(pts[:, 0], dtype=torch.float32)
    g_lon = torch.tensor(pts[:, 1], dtype=torch.float32)
    L = loc_feats.float()
    prior = prior.float()
    print(f"{len(emb)} street photos, {len(pts)} grid points ({time.time() - t0:.0f}s)", flush=True)

    is_test_cell = cell_hash(lat_all, lon_all) % TEST_EVERY == 0
    train_idx = np.where(~is_test_cell)[0]
    test_pool = np.where(is_test_cell)[0]
    test_idx = np.concatenate([rng.permutation(test_pool[prov_all[test_pool] == pv])[:TEST_PER_PROVINCE]
                               for pv in sorted(set(prov_all))])
    print(f"train {len(train_idx)} photos, test {len(test_idx)} photos from held-out cells", flush=True)

    ft = torch.from_numpy(emb[test_idx])
    lt, nt = torch.tensor(lat_all[test_idx], dtype=torch.float32), torch.tensor(lon_all[test_idx], dtype=torch.float32)
    pt = prov_all[test_idx]
    results = {"before": evaluate("GeoCLIP + prior (current)", lambda f: scale * f @ L.T + gl.PRIOR_WEIGHT * prior,
                                  ft, lt, nt, pt, g_lat, g_lon, g_prov)}

    # province-balanced sampling weights
    counts = {pv: int((prov_all[train_idx] == pv).sum()) for pv in set(prov_all)}
    w = np.array([1.0 / counts[pv] for pv in prov_all[train_idx]])
    w /= w.sum()
    ftr = torch.from_numpy(emb[train_idx])
    ltr = torch.tensor(lat_all[train_idx], dtype=torch.float32)
    ntr = torch.tensor(lon_all[train_idx], dtype=torch.float32)

    model = Adapter(emb.shape[1], scale, gl.PRIOR_WEIGHT)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)

    def logits_fn(f):
        return model.log_scale.exp() * model(f) @ L.T + model.prior_weight * prior

    for step in range(1, STEPS + 1):
        b = torch.from_numpy(rng.choice(len(train_idx), BATCH, p=w))
        d = km_matrix(ltr[b], ntr[b], g_lat, g_lon)
        target = torch.exp(-0.5 * (d / SIGMA_KM) ** 2)
        target = target / target.sum(1, keepdim=True).clamp_min(1e-9)
        loss = -(target * torch.log_softmax(logits_fn(ftr[b]), -1)).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 500 == 0:
            print(f"  step {step}: loss {loss.item():.3f} ({time.time() - t0:.0f}s)", flush=True)
        if step % 2000 == 0 or step == STEPS:
            model.eval()
            res = evaluate(f"adapter, step {step}", logits_fn, ft, lt, nt, pt, g_lat, g_lon, g_prov)
            model.train()
    results["after"] = res
    os.makedirs(OUT, exist_ok=True)
    torch.save({"W": model.W.detach(), "b": model.b.detach(), "log_scale": model.log_scale.detach(),
                "prior_weight": model.prior_weight.detach()}, os.path.join(OUT, "adapter.pt"))
    cfg = {"description": "Pakistan adapter on GeoCLIP image features (tools/train_geoclip_pk_adapter.py)",
           "input": "GeoCLIP image feature of the photo squashed to 256x256 (geoclip_locator.retrieval_embedding)",
           "cell_deg": CELL_DEG, "test_every": TEST_EVERY, "sigma_km": SIGMA_KM, "steps": STEPS, "batch": BATCH,
           "lr": LR, "train_photos": int(len(train_idx)), "test_photos": int(len(test_idx)),
           "scale": float(model.log_scale.exp()), "prior_weight": float(model.prior_weight), "results": results}
    with open(os.path.join(OUT, "adapter_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1)
    print(f"saved {OUT} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
