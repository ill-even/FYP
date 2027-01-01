"""Original/edited pairs from tools/get_mllm_edit.py: lists them, brings both pictures to the same size and works out
which area the AI changed by comparing them. Used by the evaluation and by the training bundle.

These editors redraw the whole picture, so small differences are everywhere (1-6 grey levels, edges moved by a pixel
or two). The mask therefore keeps only differences that are large, that no 2-pixel shift explains, and that form an area.
"""
import os

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "raw", "mllm_edit")
TRAIN = ("NanoBananaPro-Gemini3Pro", "GPTImage-2-1.5", "Seedream4.5", "QwenImageEditPlus", "FLUX.2-klein-Base9B")
TEST = ("GrokImagine", "ReveV1", "HunyuanImage3.0", "Wan2.6Image", "KlingImage3.0", "GLM-Image", "JoyAI-Image-Edit")


def pairs(editor):
    """[(name, original path, edited path)]; the two files of a pair can have different extensions."""
    side = {}
    for d in ("Real", "Tamper"):
        p = os.path.join(DATA, editor, d)
        side[d] = {os.path.splitext(f)[0]: os.path.join(p, f) for f in os.listdir(p)} if os.path.isdir(p) else {}
    return [(k, side["Real"][k], side["Tamper"][k]) for k in sorted(set(side["Real"]) & set(side["Tamper"]))]


def read(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)


def same_size(a, b, side=1024):
    """Both pictures at one size (the smaller of the two, at most `side`), so size gives nothing away. None if the
    editor changed the shape of the picture."""
    (ha, wa), (hb, wb) = a.shape[:2], b.shape[:2]
    if abs(np.log((wa / ha) / (wb / hb))) > 0.04:
        return None
    s = min(side, max(ha, wa), max(hb, wb)) / max(ha, wa)
    size = (round(wa * s), round(ha * s))
    return cv2.resize(a, size, interpolation=cv2.INTER_AREA), cv2.resize(b, size, interpolation=cv2.INTER_AREA)


def edit_mask(a, b, level=16, shift=2):
    """(mask uint8 0/1, info) for two pictures of the same size. info["ok"] is False when the whole picture changed
    (moved or recoloured), because the difference then does not show where the edit is."""
    h, w = a.shape[:2]
    s = min(1.0, 512 / max(h, w))
    size = (max(1, round(w * s)), max(1, round(h * s)))
    la, lb = (cv2.cvtColor(cv2.GaussianBlur(cv2.resize(x, size, interpolation=cv2.INTER_AREA), (0, 0), 1.2),
                           cv2.COLOR_BGR2LAB).astype(np.float32) for x in (a, b))
    lb = lb - np.median(lb - la, axis=(0, 1))                       # an overall colour shift is not the edit
    d = np.full(la.shape[:2], 1e9, np.float32)
    for dy in range(-shift, shift + 1):
        for dx in range(-shift, shift + 1):
            m = cv2.warpAffine(lb, np.float32([[1, 0, dx], [0, 1, dy]]), size, borderMode=cv2.BORDER_REPLICATE)
            d = np.minimum(d, np.sqrt(((m - la) ** 2).sum(2)))
    background = float(np.median(d))
    k = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    m = (cv2.GaussianBlur(d, (0, 0), 2) > max(level, 3 * background)).astype(np.uint8)
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k(2)), cv2.MORPH_CLOSE, k(7))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    big = max([x[4] for x in st[1:]], default=0)
    for i in range(1, n):
        if st[i, 4] < max(0.001 * m.size, 0.08 * big):
            m[lab == i] = 0
    area = float(m.mean())
    return (cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST),
            {"area": area, "background": background, "ok": background < 6 and 0.003 <= area <= 0.6})
