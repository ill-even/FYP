
"""CASTLE -- steganalysis + cryptanalytic triage. Self-contained module."""
import pickle, os
import numpy as np
import cv2
from scipy.signal import convolve2d
from scipy.ndimage import uniform_filter
from scipy.fft import dctn
from scipy.stats import chisquare

_DIR = os.path.dirname(__file__)
with open(os.path.join(_DIR, "gbe_model.pkl"), "rb") as f:
    GBE = pickle.load(f)
with open(os.path.join(_DIR, "config.pkl"), "rb") as f:
    _CFG = pickle.load(f)

_local_contrast_5x5 = np.full((5,5), -1/24, dtype=np.float64)
_local_contrast_5x5[2,2] = 1.0

SRM_KERNELS = [
    np.array([[0,0,0],[-1,1,0],[0,0,0]], dtype=np.float64),
    np.array([[0,-1,0],[0,1,0],[0,0,0]], dtype=np.float64),
    np.array([[-1,0,0],[0,1,0],[0,0,0]], dtype=np.float64),
    np.array([[0,0,-1],[0,1,0],[0,0,0]], dtype=np.float64),
    np.array([[0,-1,0],[-1,4,-1],[0,-1,0]], dtype=np.float64),
    np.array([[-1,2,-1],[2,-4,2],[-1,2,-1]], dtype=np.float64),
    np.array([[1,-2,1],[0,0,0],[0,0,0]], dtype=np.float64),
    np.array([[1,0,0],[-2,0,0],[1,0,0]], dtype=np.float64),
    np.array([[0,0,-1,0,0],[0,-1,-2,-1,0],[-1,-2,16,-2,-1],
               [0,-1,-2,-1,0],[0,0,-1,0,0]], dtype=np.float64),
    _local_contrast_5x5,
]
DCT_POSITIONS = [(0,1),(1,0),(1,1),(0,2),(2,0)]
CANDIDATE_QF_RANGE = range(50, 100, 5)

def _srm(img, T=2):
    img = img.astype(np.float64)
    bin_edges = np.arange(-T, T + 2) - 0.5
    feats = []
    for K in SRM_KERNELS:
        R = convolve2d(img, K, mode="same", boundary="symm")
        thresh = 2 * R.std()
        feats.extend([np.abs(R).mean(), R.std(), (np.abs(R) > thresh).mean()])
        scale = R.std() + 1e-9
        q = np.clip(np.round(R / scale), -T, T)
        a, b = q[:, :-1].ravel(), q[:, 1:].ravel()
        hist2d, _, _ = np.histogram2d(a, b, bins=[bin_edges, bin_edges])
        hist2d = hist2d / (hist2d.sum() + 1e-9)
        hist2d = (hist2d + hist2d[::-1, ::-1]) / 2.0
        feats.extend(hist2d.ravel().tolist())
    return feats

def _dctr(img, n_bins=5, clip_val=3.0):
    img = img.astype(np.float64)
    h, w = img.shape
    h2, w2 = h - h % 8, w - w % 8
    blocks = img[:h2,:w2].reshape(h2//8, 8, w2//8, 8).swapaxes(1,2)
    d = dctn(blocks, type=2, axes=(-2,-1), norm="ortho")
    bin_edges = np.linspace(-clip_val, clip_val, n_bins + 1)
    feats = []
    for (u,v) in DCT_POSITIONS:
        coefs = d[:,:,u,v].ravel()
        feats.extend([np.abs(coefs).mean(), coefs.std()])
        scale = coefs.std() + 1e-9
        hist, _ = np.histogram(np.clip(coefs / scale, -clip_val, clip_val), bins=bin_edges)
        hist = hist / (hist.sum() + 1e-9)
        feats.extend(hist.tolist())
    return feats

def _texture_score(img):
    img = img.astype(np.float64); KV = SRM_KERNELS[5]
    residual = np.abs(convolve2d(img, KV, mode="same", boundary="symm"))
    tvar = np.clip(uniform_filter(img**2,8) - uniform_filter(img,8)**2, 1e-6, None)
    s = residual / np.sqrt(tvar)
    return [s.mean(), s.std(), s.max()]

def _compression_context(gray):
    errors = {}
    for qf in CANDIDATE_QF_RANGE:
        ok, enc = cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, qf])
        rec = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
        errors[qf] = float(np.mean((gray.astype(np.float32)-rec.astype(np.float32))**2))
    qfs = sorted(errors.keys()); vals = np.array([errors[q] for q in qfs])
    mi = int(np.argmin(vals))
    valley = (0 < mi < len(vals)-1 and vals[mi] < vals[mi-1] and vals[mi] < vals[mi+1])
    conf = float(1.0 - vals[mi]/(vals.mean()+1e-9)) if valley else 0.0
    hop = 1 if (valley and conf >= 0.15) else 0
    return [hop, qfs[mi] if hop else 100, float(vals[mi])]

def _payload_map(img, block=16):
    h, w = img.shape; h2, w2 = h-h%block, w-w%block
    img_c = img[:h2,:w2].astype(np.float64)
    KV = SRM_KERNELS[5]
    residual = np.abs(convolve2d(img_c, KV, mode="same", boundary="symm"))
    tvar = np.clip(uniform_filter(img_c**2,block) - uniform_filter(img_c,block)**2, 1e-6, None)
    score = residual / np.sqrt(tvar)
    nb_y, nb_x = h2//block, w2//block
    block_scores = score.reshape(nb_y, block, nb_x, block).mean(axis=(1,3))
    thresh = np.percentile(block_scores, 80)
    return (block_scores > thresh), block

def _extract_lsb(img, mask, block):
    bits = []
    for by in range(mask.shape[0]):
        for bx in range(mask.shape[1]):
            if mask[by,bx]:
                patch = img[by*block:(by+1)*block, bx*block:(bx+1)*block]
                bits.extend((patch.ravel() & 1).tolist())
    bits = np.array(bits, dtype=np.uint8)
    n = len(bits) - (len(bits) % 8)
    return np.packbits(bits[:n].reshape(-1,8), axis=1).ravel() if n else np.array([], dtype=np.uint8)

_MAGIC = {b"\x50\x4b\x03\x04": "STRUCTURED_FILE (ZIP)", b"\xff\xd8\xff": "STRUCTURED_FILE (JPEG)",
          b"\x89PNG": "STRUCTURED_FILE (PNG)", b"\x1f\x8b": "COMPRESSED_DATA (GZIP)"}

def _triage(byte_arr):
    if len(byte_arr) < 16: return "INCONCLUSIVE"
    header = bytes(byte_arr[:4].tolist())
    for magic, label in _MAGIC.items():
        if header.startswith(magic): return label
    hist = np.bincount(byte_arr, minlength=256); probs = hist/hist.sum()
    entropy = -np.sum(probs[probs>0]*np.log2(probs[probs>0]))
    _, chi_p = chisquare(hist)
    a, b = byte_arr[:-1].astype(np.float64), byte_arr[1:].astype(np.float64)
    serial = np.corrcoef(a,b)[0,1] if len(a) > 1 else 0.0
    if entropy > 7.9 and chi_p > 0.01 and abs(serial) < 0.05: return "ENCRYPTED_OR_RANDOM"
    elif entropy > 7.0: return "COMPRESSED_DATA"
    elif entropy < 5.0: return "PLAINTEXT"
    return "INCONCLUSIVE"

def run_castle(gray_image):
    """gray_image: grayscale uint8 numpy array.
    Returns dict: stego_verdict, stego_probability, payload_map, payload_classification.
    NOTE: extraction only recovers meaningful data for naive/keyless embedding --
    properly-keyed adaptive schemes (WOW/HILL/S-UNIWARD) resist blind extraction
    by design; detection (stego_verdict) is unaffected by this limitation."""
    feats = (_srm(gray_image) + _dctr(gray_image) + _texture_score(gray_image)
             + _compression_context(gray_image))
    feats = np.nan_to_num(np.array(feats).reshape(1,-1))
    stego_verdict = "STEGO" if GBE.predict(feats)[0] == 1 else "CLEAN"
    stego_probability = float(GBE.predict_proba(feats)[0][1])

    mask, block = _payload_map(gray_image)
    byte_arr = _extract_lsb(gray_image, mask, block)
    payload_classification = _triage(byte_arr) if stego_verdict == "STEGO" else "N/A"

    return {
        "stego_verdict": stego_verdict,
        "stego_probability": stego_probability,
        "payload_map": mask,
        "payload_classification": payload_classification,
    }
