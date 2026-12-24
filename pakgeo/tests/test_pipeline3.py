"""python tests/test_pipeline3.py"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pakgeo.pipeline3 import coarse_matcher, locatability, siglip_embedder  # noqa: E402
from pakgeo.pipeline3.pipeline3_orchestrator import run_visual_pipeline  # noqa: E402
from pakgeo.pipeline3.regional_style import set_model as set_style_model  # noqa: E402
import pakgeo.pipeline3.pipeline3_orchestrator as _orch  # noqa: E402

_orch.GEOCLIP_ENABLED = False   # these tests drive the satellite path with fake models

results = []


def check(name, condition):
    print(("PASS " if condition else "FAIL ") + name)
    results.append(condition)


IMG = np.random.default_rng(0).integers(0, 255, (300, 300, 3), dtype=np.uint8)

# ---------------------------------------------------------------- build a small, real FAISS index
import faiss

DIM = 8
rng = np.random.default_rng(1)
tile_vecs = rng.normal(size=(6, DIM)).astype("float32")
tile_vecs /= np.linalg.norm(tile_vecs, axis=1, keepdims=True)
tile_coords = [(24.86, 67.01), (31.55, 74.34), (33.68, 73.05), (34.01, 71.58), (30.18, 66.98), (27.71, 68.86)]
tile_ids = [f"tile_{i}" for i in range(6)]

index = faiss.IndexFlatIP(DIM)
index.add(tile_vecs)

import pandas as pd

meta_df = pd.DataFrame({"tile_id": tile_ids, "lat": [c[0] for c in tile_coords], "lon": [c[1] for c in tile_coords]})

TMP = tempfile.mkdtemp(prefix="pakgeo_test_index_")
INDEX_PATH, META_PATH = os.path.join(TMP, "idx.faiss"), os.path.join(TMP, "meta.parquet")
faiss.write_index(index, INDEX_PATH)
meta_df.to_parquet(META_PATH)


class FakeSiglipModel:
    def get_image_features(self, pixel_values):
        import torch
        v = np.zeros(DIM, dtype="float32")
        v[int(pixel_values.mean().item() * 1000) % DIM] = 1.0
        return torch.from_numpy(v).unsqueeze(0)


class _Wrap(dict):
    def to(self, device):
        return self


class FakeSiglipProcessor:
    def __call__(self, images, return_tensors):
        import torch
        arr = np.asarray(images[0], dtype="float32") / 255.0
        scalar_mean = float(arr.mean())
        return _Wrap({"pixel_values": torch.full((1, 3, 4, 4), scalar_mean)})


siglip_embedder.set_model("google/siglip-base-patch16-224", FakeSiglipProcessor(), FakeSiglipModel(), "cpu")

# 1) coarse matcher retrieves and ranks by similarity
query_emb = tile_vecs[2].copy()   # exactly matches tile_2 (Islamabad-ish coords)
cands = coarse_matcher.query_coarse(query_emb, index, meta_df, top_k=6)
check("coarse match ranks the exact-match tile first", cands[0]["tile_id"] == "tile_2")

# 2) geographic prior BIASES, doesn't hard-filter -- a zeroed-out province can still appear
biased = coarse_matcher.query_coarse(query_emb, index, meta_df, top_k=6, geographic_prior={"Sindh": 0.01})
check("geographic prior soft-biases, does not exclude", any(c["tile_id"] == "tile_0" for c in biased))
check("geographic prior actually changes ranking", [c["tile_id"] for c in biased] != [c["tile_id"] for c in cands])

# 3) full orchestrator, high locatability -> attempts fine re-ranking (regional-style unavailable -> falls back cleanly)
class FakeBackbone:
    def __call__(self, tensor):
        import torch
        return torch.zeros(1, 4)

    def eval(self):
        return self


import torch.nn as nn


class FakeTransform:
    def __call__(self, pil_img):
        import torch
        return torch.zeros(3, 4, 4)


set_style_model("/tmp/fake_style_dir", FakeBackbone(), FakeTransform(), {"provinces": ["Punjab"], "embed_dim": 4})
locatability.set_vlm_scorer(lambda img: 0.9)   # force "high locatability" path deterministically

result = run_visual_pipeline(IMG, INDEX_PATH, META_PATH, regional_style_model_dir="/tmp/fake_style_dir")
check("orchestrator ran end-to-end with fakes, no crash", result["ran"] is True)
check("orchestrator returns point candidates", len(result["point_candidates"]) > 0)
check("candidates are LocationCandidate with real coords", all(hasattr(c, "lat") and hasattr(c, "confidence") for c in result["point_candidates"]))

# 4) low locatability -> skips fine re-ranking, notes say so, coarse-only path taken
locatability.set_vlm_scorer(lambda img: 0.2)
result_low = run_visual_pipeline(IMG, INDEX_PATH, META_PATH)
check("low locatability skips fine re-ranking", any("Skipping fine re-ranking" in n or "skipping fine" in n.lower() for n in result_low["notes"]))
locatability.set_vlm_scorer(None)

# 5) missing index -> graceful failure, no crash (REAL error path, no fake needed)
result_missing = run_visual_pipeline(IMG, "/tmp/does_not_exist.faiss", "/tmp/does_not_exist.parquet")
check("missing satellite index handled gracefully", result_missing["ran"] is False)

# 6) locatability heuristic itself: real classical-CV logic, no model needed
flat = np.full((200, 200, 3), 180, dtype=np.uint8)
s, method, _ = locatability.estimate_locatability(flat)
check("classical locatability runs without any model", method == "classical_heuristic" and 0.0 <= s <= 1.0)

# 7) real v3 export format (02_regional_style_trainer_v3.ipynb, section B6) round-trips through the
#    loader and the reliability-weighted style term -- untrained weights, but the real code path
import json  # noqa: E402

import torch  # noqa: E402

from pakgeo.pipeline3 import regional_style  # noqa: E402
from pakgeo.pipeline3.fine_reranker import rerank_candidates  # noqa: E402
from pakgeo.pipeline3.regional_style_net import RegionalStyleNet  # noqa: E402

style_dir = tempfile.mkdtemp(prefix="pakgeo_style_")
try:
    regional_style.load_regional_style_model(style_dir)
    check("missing export files raise RegionalStyleUnavailableError", False)
except regional_style.RegionalStyleUnavailableError:
    check("missing export files raise RegionalStyleUnavailableError", True)

style_provs = ["Balochistan", "Punjab", "Sindh"]
torch.save(RegionalStyleNet(len(style_provs), embed_dim=16, unfreeze_last=0, pretrained=False).state_dict(),
           os.path.join(style_dir, regional_style.MODEL_FILE))
cent = np.random.default_rng(3).normal(size=(len(style_provs), 16))
style_cfg = {
    "n_classes": len(style_provs), "embed_dim": 16, "provinces": style_provs, "input_size": 224,
    "normalize_mean": [0.485, 0.456, 0.406], "normalize_std": [0.229, 0.224, 0.225], "l2_normalize_embedding": True,
    "province_centroids": {p: (v / np.linalg.norm(v)).tolist() for p, v in zip(style_provs, cent)},
    "centroid_temperature": 0.1,
    "province_reliability": {"Balochistan": 0.0, "Punjab": 0.8, "Sindh": 0.95},
}
with open(os.path.join(style_dir, regional_style.CONFIG_FILE), "w") as f:
    json.dump(style_cfg, f)

emb = regional_style.embed_image(IMG, style_dir)
check("exported RegionalStyleNet loads and embeds (unit norm, embed_dim)",
      emb.shape == (16,) and abs(float(np.linalg.norm(emb)) - 1.0) < 1e-4)
probs = regional_style.province_probabilities(emb, style_cfg)
check("province probabilities cover every centroid and sum to 1",
      set(probs) == set(style_provs) and abs(sum(probs.values()) - 1.0) < 1e-6)

reranked, _ = rerank_candidates(IMG, coarse_matcher.query_coarse(query_emb, index, meta_df, top_k=6), 0.9,
                                regional_style_model_dir=style_dir, top_k=6)
by_tile = {c["tile_id"]: c for c in reranked}
check("style term active when the config carries centroids", all(c["infra_term"] is not None for c in reranked))
check("zero-reliability province (Balochistan, Quetta tile) gets no style vote",
      by_tile["tile_4"]["style_province"] == "Balochistan" and by_tile["tile_4"]["infra_term"] == 0.0)
check("trusted province (Sindh, Karachi tile) gets p x reliability",
      by_tile["tile_0"]["style_province"] == "Sindh"
      and abs(by_tile["tile_0"]["infra_term"] - probs["Sindh"] * 0.95) < 1e-6)

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
