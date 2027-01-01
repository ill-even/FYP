"""Packs the AI-edit training pairs for notebooks/06_edit_localizer_finetune.ipynb (Colab or Kaggle).

Only the five training editors go in. The seven test editors (ai_edit_pairs.TEST) never do.

    python tools/bundle_ai_edits.py        -> _prep/colab/ai_edits_bundle.zip

Inside: real/fake pictures at one size (long side up to 640, JPEG 95), masks for the pairs where the edited area is
clear, extra genuine photos (Flickr30k and Pakistani training photos), the current EDIT-LOC network and weights.
The pictures come from MLLM-Edit (research use only, no re-sharing): keep the zip private.
"""
import glob
import json
import os
import sys
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import ai_edit_pairs as P  # noqa: E402

OUT = os.path.join(ROOT, "_prep", "colab", "ai_edits_bundle.zip")
SIDE = 640
N_FLICKR = 1000          # the last 150 Flickr photos are the calibration set (tools/calibrate_localisers.py), so not those


def split(name):
    """Same source photo -> same side, whichever editor changed it."""
    key = "_".join(name.split("_")[-2:])
    return "val" if zlib.crc32(key.encode()) % 100 < 7 else "train"


def jpg(img):
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()


def one(job):
    cv2.setNumThreads(1)
    ed, name, real, fake = job
    try:
        two = P.same_size(P.read(real), P.read(fake), SIDE)
        if two is None or min(two[0].shape[:2]) < 160:
            return None
        mask, info = P.edit_mask(*two)
    except Exception as e:
        print("skipped", name, e)
        return None
    return {"name": name, "editor": ed, "split": split(name), "mask": bool(info["ok"]), "area": info["area"]}, \
        jpg(two[0]), jpg(two[1]), cv2.imencode(".png", mask * 255)[1].tobytes() if info["ok"] else None


def genuine(p):
    img = P.read(p)
    if img is None:
        return None
    s = min(1, SIDE / max(img.shape[:2]))
    return jpg(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))


def main():
    jobs = [(ed, *p) for ed in P.TRAIN for p in P.pairs(ed)]
    rows = []
    with zipfile.ZipFile(OUT + ".tmp", "w", zipfile.ZIP_STORED) as z, ProcessPoolExecutor(5) as ex:
        for r in ex.map(one, jobs, chunksize=8):
            if r is None:
                continue
            row, a, b, m = r
            row["id"] = f"{len(rows):05d}"
            z.writestr(f"{row['id']}_real.jpg", a)
            z.writestr(f"{row['id']}_fake.jpg", b)
            if m:
                z.writestr(f"{row['id']}_mask.png", m)
            rows.append(row)
        flickr = sorted(glob.glob(os.path.join(ROOT, "data", "raw", "aigen", "real", "flickr_*.png")))[:-150][:N_FLICKR]
        pk = json.load(open(os.path.join(ROOT, "data", "raw", "aigen_pk", "sources.json")))
        pk = [p if os.path.isabs(p) else os.path.join(ROOT, p) for p in pk]
        extra = []
        for kind, ps in (("flickr", flickr), ("pakistan", [p for p in pk if os.path.exists(p)])):
            for k, b in enumerate(ex.map(genuine, ps, chunksize=8)):
                if b:
                    extra.append({"file": f"{kind}_{k:04d}.jpg", "kind": kind, "split": "val" if k % 10 == 0 else "train"})
                    z.writestr(extra[-1]["file"], b)
        z.writestr("manifest.json", json.dumps({"pairs": rows, "genuine": extra}))
        d = os.path.join(ROOT, "forensics_engine", "edit_loc")
        z.write(os.path.join(d, "model.py"), "editloc_model.py")
        z.write(os.path.join(d, "weights", "edit_loc_model.pt"), "edit_loc_model.pt")
        z.write(os.path.join(d, "weights", "edit_loc_config.json"), "edit_loc_config.json")
    os.replace(OUT + ".tmp", OUT)
    for ed in P.TRAIN:
        rs = [r for r in rows if r["editor"] == ed]
        print(f"{ed:26s} {len(rs):5d} pairs, {sum(r['mask'] for r in rs):5d} with a clear edited area")
    print(len(extra), "extra genuine photos;", round(os.path.getsize(OUT) / 1e6), "MB")


if __name__ == "__main__":
    main()
