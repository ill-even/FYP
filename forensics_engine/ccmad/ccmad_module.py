"""CC-MAD -- Compression-Conditioned Multi-Cue AIGI Detector (inference module).

Reconstructed from the FYP_AI_GEN notebook. Feature vector fed to the
GradientBoostingClassifier (2073 dims, in this exact order):

    [ 9 entropy (Branch A) | 13 freq/colour (Branch B) | 3 compression context
      | 2048 CLIP ViT-L/14 + TAP embedding: [CLS token (1024) | attention-pooled patches (1024)] ]

Usage:
    from forensics_engine.ccmad import run_ccmad
    result = run_ccmad(color_image_bgr)

CLIP weights are NOT shipped here. On first use they are loaded from
HuggingFace by name (config.pkl -> clip_model_name). For an offline / air-gapped
machine, download 'openai/clip-vit-large-patch14' once and point the environment
variable FORENSICS_CLIP_PATH at that folder; set FORENSICS_OFFLINE=1 to forbid
any network access.
"""
from __future__ import annotations

import os
import pickle

import cv2
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import skew

_DIR = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(_DIR, "config.pkl"), "rb") as _f:
    _CFG = pickle.load(_f)
with open(os.path.join(_DIR, "gbe_model.pkl"), "rb") as _f:
    GBE = pickle.load(_f)

CLIP_DIM = _CFG["clip_dim"]                    # 1024
CLIP_MODEL_NAME = _CFG["clip_model_name"]      # 'openai/clip-vit-large-patch14'
NORMALIZE_SIZE = tuple(_CFG["normalize_size"]) # (256, 256)
CROP_SIZE = _CFG["crop_size"]                  # 224
JPEG_QUALITY = _CFG["jpeg_quality"]            # 90
DECISION_THRESHOLD = 0.5

_EXPECTED_FEATURES = 9 + 13 + 3 + CLIP_DIM * 2
assert GBE.n_features_in_ == _EXPECTED_FEATURES, (
    f"gbe_model.pkl expects {GBE.n_features_in_} features but this module builds {_EXPECTED_FEATURES}. "
    "Wrong gbe_model.pkl (e.g. CASTLE's, which has the same file name)?")


# ---------------------------------------------------------------------------
# Stage 1 -- dual pre-processing
# ---------------------------------------------------------------------------
def format_normalize(img_bgr):
    """Applied to EVERY image: resize + exactly ONE controlled JPEG re-encode,
    so no image carries a file-format signature into the detector."""
    resized = cv2.resize(img_bgr, NORMALIZE_SIZE)
    ok, enc = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def dual_preprocess(img_bgr):
    h, w = img_bgr.shape[:2]
    y0, x0 = max((h - CROP_SIZE) // 2, 0), max((w - CROP_SIZE) // 2, 0)
    crop_view = img_bgr[y0:y0 + CROP_SIZE, x0:x0 + CROP_SIZE]
    global_view = cv2.resize(img_bgr, (224, 224))
    return crop_view, global_view


# ---------------------------------------------------------------------------
# Branch A -- multi-granularity local entropy patterns (9-dim)
# ---------------------------------------------------------------------------
def batched_entropy(patches_flat, n_bins=256):
    n_patches, n_pixels = patches_flat.shape
    offset = np.arange(n_patches)[:, None] * n_bins
    flat_offset = (patches_flat.astype(np.int64) + offset).ravel()
    counts = np.bincount(flat_offset, minlength=n_patches * n_bins).reshape(n_patches, n_bins)
    probs = counts / n_pixels
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.sum(np.where(probs > 0, probs * np.log2(probs), 0), axis=1)
    return ent


def safe_skew(x):
    if np.std(x) < 1e-9:
        return 0.0
    val = skew(x)
    return 0.0 if np.isnan(val) else float(val)


def compute_entropy_features(crop_view_bgr):
    gray = cv2.cvtColor(crop_view_bgr, cv2.COLOR_BGR2GRAY)
    feats = []
    for patch_size in [8, 16, 32]:
        h, w = gray.shape
        h2, w2 = h - h % patch_size, w - w % patch_size
        img = gray[:h2, :w2]
        nb_y, nb_x = h2 // patch_size, w2 // patch_size
        blocks = img.reshape(nb_y, patch_size, nb_x, patch_size).swapaxes(1, 2).reshape(-1, patch_size * patch_size)
        ent = batched_entropy(blocks)
        feats.extend([ent.mean(), ent.std(), safe_skew(ent)])
    return feats


# ---------------------------------------------------------------------------
# Branch B -- frequency-colour joint probe (13-dim)
# ---------------------------------------------------------------------------
NQP_NOISE_SAMPLES, NQP_SIGMA, NQP_QUANT_LEVELS = 8, 4.0, 32


def compute_frequency_color_features(crop_view_bgr):
    gray = cv2.cvtColor(crop_view_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    spectrum = np.fft.fft2(gray)
    mag = np.abs(np.fft.fftshift(spectrum))
    h, w = mag.shape
    cy, cx = h // 2, w // 2
    Y, X = np.ogrid[:h, :w]
    r = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
    max_r = r.max()
    band_energies = []
    for i in range(8):
        lo, hi = i * max_r / 8, (i + 1) * max_r / 8
        m = (r >= lo) & (r < hi)
        band_energies.append(float((mag[m] ** 2).mean()) if m.any() else 0.0)

    img_f = crop_view_bgr.astype(np.float64)
    rng = np.random.default_rng(0)                      # fixed seed, as in training
    accum = np.zeros_like(img_f)
    for _ in range(NQP_NOISE_SAMPLES):
        noisy = img_f + rng.normal(0, NQP_SIGMA, img_f.shape)
        quantized = np.round(noisy / (256 / NQP_QUANT_LEVELS)) * (256 / NQP_QUANT_LEVELS)
        accum += quantized
    residual = np.abs(img_f - accum / NQP_NOISE_SAMPLES)
    nqp = [float(residual.mean()), float(residual.std()),
           float(residual[:, :, 0].mean()), float(residual[:, :, 1].mean()), float(residual[:, :, 2].mean())]
    return band_energies + nqp


# ---------------------------------------------------------------------------
# Compression context (3-dim)
# NOTE: computed on the format-normalised image (one controlled q90 re-encode),
# exactly as in training -- so it is nearly constant by construction. This is
# why its measured feature importance is ~0.
# ---------------------------------------------------------------------------
CANDIDATE_QF_RANGE = range(50, 100, 5)


def compute_compression_context(gray_image):
    errors = {}
    for qf in CANDIDATE_QF_RANGE:
        ok, enc = cv2.imencode(".jpg", gray_image, [cv2.IMWRITE_JPEG_QUALITY, qf])
        recompressed = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
        errors[qf] = float(np.mean((gray_image.astype(np.float32) - recompressed.astype(np.float32)) ** 2))
    qfs_sorted = sorted(errors.keys())
    vals = np.array([errors[q] for q in qfs_sorted])
    min_idx = int(np.argmin(vals))
    is_real_valley = (0 < min_idx < len(vals) - 1
                      and vals[min_idx] < vals[min_idx - 1] and vals[min_idx] < vals[min_idx + 1])
    confidence = float(1.0 - vals[min_idx] / (vals.mean() + 1e-9)) if is_real_valley else 0.0
    hop_count = 1 if (is_real_valley and confidence >= 0.15) else 0
    primary_qf = qfs_sorted[min_idx] if hop_count > 0 else 100
    return [hop_count, primary_qf, float(vals[min_idx])]


# ---------------------------------------------------------------------------
# Branch C -- frozen CLIP ViT-L/14 + Tunable Attention Pooling (TAP) head
# ---------------------------------------------------------------------------
class TAPHead(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.query = nn.Parameter(torch.randn(dim) * 0.02)
        self.classifier = nn.Linear(dim * 2, 1)   # training-time only; kept so the state dict loads strictly

    def forward(self, cls_token, patch_tokens):
        attn_scores = torch.einsum("bnd,d->bn", patch_tokens, self.query) / (patch_tokens.shape[-1] ** 0.5)
        attn_weights = torch.softmax(attn_scores, dim=-1)
        pooled = torch.einsum("bn,bnd->bd", attn_weights, patch_tokens)
        embedding = torch.cat([cls_token, pooled], dim=-1)
        logit = self.classifier(embedding).squeeze(-1)
        return embedding, logit


_CLIP_CACHE = {}


def _load_clip(device):
    from transformers import CLIPImageProcessor, CLIPVisionModel
    source = os.environ.get("FORENSICS_CLIP_PATH") or CLIP_MODEL_NAME
    offline = os.environ.get("FORENSICS_OFFLINE") == "1"
    kwargs = {"local_files_only": True} if offline else {}
    processor = CLIPImageProcessor.from_pretrained(source, **kwargs)
    model = CLIPVisionModel.from_pretrained(source, **kwargs).to(device).eval()
    for p in model.parameters():
        p.requires_grad = False
    return processor, model


def _load_tap(device):
    tap = TAPHead(CLIP_DIM)
    tap.load_state_dict(torch.load(os.path.join(_DIR, "tap_head.pt"), map_location="cpu"))
    return tap.to(device).eval()


def get_branch_c_backbone(device=None, force_reload=False):
    """Returns (clip_processor, clip_model, tap_head, device); cached after the first call."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device is None else torch.device(device)
    key = str(device)
    if force_reload or key not in _CLIP_CACHE:
        processor, model = _load_clip(device)
        _CLIP_CACHE[key] = (processor, model, _load_tap(device), device)
    return _CLIP_CACHE[key]


def set_backbone(processor, clip_model, tap_head, device):
    """Inject an already-loaded backbone (used by tests / to share one CLIP instance)."""
    _CLIP_CACHE[str(torch.device(device))] = (processor, clip_model, tap_head, torch.device(device))


@torch.no_grad()
def compute_branch_c(global_view_bgr, backbone):
    processor, clip_model, tap_head, device = backbone
    rgb = cv2.cvtColor(global_view_bgr, cv2.COLOR_BGR2RGB)
    inputs = processor(images=[rgb], return_tensors="pt")
    clip_out = clip_model(pixel_values=inputs["pixel_values"].to(device)).last_hidden_state
    embedding, _ = tap_head(clip_out[:, 0, :], clip_out[:, 1:, :])
    return embedding.cpu().numpy()[0]


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def _branch_importance():
    imp = GBE.feature_importances_
    return {
        "A_entropy": float(imp[:9].sum()),
        "B_freq_color": float(imp[9:22].sum()),
        "compression_context": float(imp[22:25].sum()),
        "C_clip_tap": float(imp[25:].sum()),
    }


def run_ccmad(color_image_bgr, device=None):
    """color_image_bgr: uint8 BGR, any resolution.
    Returns dict: aigi_verdict ('AI_GENERATED'|'REAL'), aigi_probability (P[AI]),
    aigi_confidence (confidence in the verdict, 0.5-1.0), branch_breakdown."""
    normalized = format_normalize(color_image_bgr)
    crop_view, global_view = dual_preprocess(normalized)
    gray_normalized = cv2.cvtColor(normalized, cv2.COLOR_BGR2GRAY)

    entropy_feats = compute_entropy_features(crop_view)
    freqcolor_feats = compute_frequency_color_features(crop_view)
    compression_ctx = compute_compression_context(gray_normalized)
    embedding = compute_branch_c(global_view, get_branch_c_backbone(device))

    x = np.concatenate([entropy_feats, freqcolor_feats, compression_ctx, embedding]).reshape(1, -1)
    x = np.nan_to_num(x.astype(np.float64), nan=0.0)

    p_ai = float(GBE.predict_proba(x)[0][1])
    verdict = "AI_GENERATED" if p_ai >= DECISION_THRESHOLD else "REAL"
    return {
        "aigi_verdict": verdict,
        "aigi_probability": p_ai,
        "aigi_confidence": max(p_ai, 1.0 - p_ai),
        "branch_breakdown": {
            "entropy_features": [float(v) for v in entropy_feats],
            "freq_color_features": [float(v) for v in freqcolor_feats],
            "compression_context": {"hop_count": compression_ctx[0], "primary_qf": compression_ctx[1],
                                    "ela_residual": compression_ctx[2]},
            "clip_tap_embedding_dim": int(embedding.shape[0]),
            "model_branch_importance": _branch_importance(),
        },
    }
