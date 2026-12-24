"""Region-level maps for modules that otherwise give one score for the whole image.

A small AI edit (a face, a mask, a sign swapped by inpainting) is a few percent of the pixels, so a whole-image
classifier averages it away and reports "clean". These maps score regions instead:

  noise_inconsistency_map  (PRNU-PAD card)  camera pixels share one sensor-noise pattern; pixels produced by a
      diffusion model's decoder don't. Each block's noise level (robust std of the wavelet noise residual, the same
      denoiser PRNU uses) is compared with blocks of similar brightness; outliers are flagged.
  ccmad_patch_map          (CC-MAD card)    the trained CC-MAD classifier run on overlapping tiles, so an edited
      region is a large share of the tile it sits in instead of a few percent of the whole image.

Each returns a float map (same size as the image, 0-1) plus the bounding boxes of the flagged regions.
"""
from __future__ import annotations

import numpy as np

NOISE_BLOCK = 32
NOISE_Z = 3.5                 # robust z-score (vs blocks of similar brightness) to flag a block
NOISE_MIN_BLOCKS = 4          # a flagged region must span at least this many blocks
MAX_SIDE = 1600               # analysis resolution cap (the residual is O(pixels))

PATCH_FRAC = 0.42             # tile side as a fraction of the short image side
PATCH_STRIDE = 0.5            # overlap between tiles
PATCH_FLAG_P = 0.6            # tile AI-probability that counts as flagged ...
PATCH_FLAG_MARGIN = 0.25      # ... if it is also this far above the image's median tile


def _boxes(binary, min_area_px, scale=1.0):
    import cv2
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a >= min_area_px:
            out.append([int(x * scale), int(y * scale), int((x + w) * scale), int((y + h) * scale)])
    return out


def noise_inconsistency_map(image_bgr):
    import cv2

    from .prnu.prnu_module import _wavelet_denoise
    h0, w0 = image_bgr.shape[:2]
    s = min(1.0, MAX_SIDE / max(h0, w0))
    img = cv2.resize(image_bgr, (int(w0 * s), int(h0 * s)), interpolation=cv2.INTER_AREA) if s < 1 else image_bgr
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
    residual = gray - _wavelet_denoise(gray)
    b = NOISE_BLOCK
    H, W = gray.shape[0] // b, gray.shape[1] // b
    if H < 4 or W < 4:
        return np.zeros((h0, w0), np.float32), [], {"flagged_fraction": 0.0}
    res = residual[:H * b, :W * b].reshape(H, b, W, b).transpose(0, 2, 1, 3).reshape(H, W, b * b)
    sig = np.log(np.median(np.abs(res - np.median(res, axis=2, keepdims=True)), axis=2) / 0.6745 + 1e-3)
    bright = gray[:H * b, :W * b].reshape(H, b, W, b).mean(axis=(1, 3))
    # compare each block only with blocks of similar brightness (noise depends on signal level)
    z = np.zeros_like(sig)
    bins = np.quantile(bright, np.linspace(0, 1, 9))
    which = np.clip(np.digitize(bright, bins[1:-1]), 0, 7)
    for k in range(8):
        sel = which == k
        if sel.sum() < 6:
            continue
        med = np.median(sig[sel])
        mad = np.median(np.abs(sig[sel] - med)) * 1.4826 + 1e-6
        z[sel] = (sig[sel] - med) / mad
    # saturated / flat-clipped blocks carry no noise -- don't call them edits
    valid = (bright > 8) & (bright < 247)
    flagged = (np.abs(z) >= NOISE_Z) & valid
    flagged = cv2.morphologyEx(flagged.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    up = 1.0 / s
    boxes = _boxes(flagged, NOISE_MIN_BLOCKS, scale=b * up)
    heat = np.clip(np.abs(z) / (2 * NOISE_Z), 0, 1) * valid
    heat = cv2.resize(heat.astype(np.float32), (w0, h0), interpolation=cv2.INTER_LINEAR)
    return heat, boxes, {"flagged_fraction": float(flagged.mean())}


def ela_error_map(image_bgr, quality=90, block=16):
    """Error-level map normalised for texture: re-save at `quality`, take the per-block mean error, and divide out
    what the block's edge content alone would predict (edges always have high ELA). A region pasted in or
    regenerated after the last save stands out; returns a 0-1 heat map at image size."""
    import cv2
    ok, enc = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    re = cv2.imdecode(enc, cv2.IMREAD_COLOR).astype(np.float32)
    err = np.abs(image_bgr.astype(np.float32) - re).mean(axis=2)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    grad = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    b = block
    H, W = image_bgr.shape[0] // b, image_bgr.shape[1] // b
    if H < 2 or W < 2:
        return np.zeros(image_bgr.shape[:2], np.float32)
    E = err[:H * b, :W * b].reshape(H, b, W, b).mean(axis=(1, 3))
    G = grad[:H * b, :W * b].reshape(H, b, W, b).mean(axis=(1, 3))
    x, y = np.log(G + 1), np.log(E + 1e-3)
    coef = np.linalg.lstsq(np.vstack([x.ravel(), np.ones(x.size)]).T, y.ravel(), rcond=None)[0]
    r = y - (coef[0] * x + coef[1])
    z = (r - np.median(r)) / (np.median(np.abs(r - np.median(r))) * 1.4826 + 1e-6)
    heat = np.clip(z / 6.0, 0, 1).astype(np.float32)
    return cv2.resize(heat, (image_bgr.shape[1], image_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)


def ccmad_patch_map(image_bgr, run_ccmad):
    """run_ccmad: forensics_engine.ccmad.run_ccmad (passed in so CLIP is loaded once, by CC-MAD)."""
    import cv2
    h, w = image_bgr.shape[:2]
    side = max(160, int(min(h, w) * PATCH_FRAC))
    step = max(32, int(side * PATCH_STRIDE))
    ys = list(range(0, max(1, h - side) + 1, step)) or [0]
    xs = list(range(0, max(1, w - side) + 1, step)) or [0]
    if ys[-1] + side < h:
        ys.append(h - side)
    if xs[-1] + side < w:
        xs.append(w - side)
    tiles = []
    acc, cnt = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    for y in ys:
        for x in xs:
            p = float(run_ccmad(image_bgr[y:y + side, x:x + side])["aigi_probability"])
            tiles.append({"box": [x, y, x + side, y + side], "p": p})
            acc[y:y + side, x:x + side] += p
            cnt[y:y + side, x:x + side] += 1
    heat = acc / np.maximum(cnt, 1)
    med = float(np.median([t["p"] for t in tiles]))
    flagged = [t for t in tiles if t["p"] >= PATCH_FLAG_P and t["p"] - med >= PATCH_FLAG_MARGIN]
    mask = np.zeros((h, w), np.uint8)
    for t in flagged:
        x0, y0, x1, y1 = t["box"]
        mask[y0:y1, x0:x1] = 1
    boxes = _boxes(mask, 1)
    return heat, boxes, {"tiles": len(tiles), "max_tile_p": max(t["p"] for t in tiles), "median_tile_p": med,
                         "flagged_tiles": len(flagged), "tile_probs": tiles}
