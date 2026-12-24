"""End-to-end test of the Forensics Engine: every case goes through forensics_engine.pipeline.run_forensics on a real file,
the same call the desktop app makes.

    python tools/eval_forensics.py download     fresh AI images the CLIP probe never trained on (data/eval/forensics/ai_unseen)
    python tools/eval_forensics.py prepare      builds the spliced, stego and forged-metadata files
    python tools/eval_forensics.py run          resumable, one line per case in data/eval/forensics/results.jsonl
    python tools/eval_forensics.py report       data/eval/forensics/report.json and a table on screen

Genuine photos: Mapillary and Commons ground photos (not used by any forensic training or calibration script, except that
a Commons photo could also be in the Wikimedia training photos, so the two sources are reported separately) and the
project's Test Photos, which were used for calibration and are reported on their own as a sanity check.
AI images: new images from the same public datasets as training, taken from rows training did not use. The generators are
ones the probe has seen; the leave-one-generator-out figures are in forensics_engine/ccmad/aigen_probe_results.json.
JPEG steganography (Jsteg, F5, OutGuess) is not covered here.
"""
import csv
import glob
import io
import json
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
BASE = os.path.join(ROOT, "data", "eval", "forensics")
CASES = os.path.join(BASE, "cases")
AI_DIR = os.path.join(BASE, "ai_unseen")
RESULTS = os.path.join(BASE, "results.jsonl")
SEED = 20261109
N_GENUINE, N_SPLICE, N_STEGO, N_META, PER_GENERATOR = 60, 60, 40, 8, 20
STEGO_RATES = (0.1, 0.2, 0.4)
API = "https://datasets-server.huggingface.co/rows"
HEAD = {"User-Agent": "PAKGEO-FYP-forensics-eval/1.0 (final year project)"}
PAIRED = "Rapidata/700k_Human_Preference_Dataset_FLUX_SD3_MJ_DALLE3"
# rows training did not use: other parts of the paired dataset, and offsets well past those the training download reached
SOURCES = ((PAIRED, "train_0002", ("dalle-3", "flux"), 0), (PAIRED, "train_0021", ("mj", "stable_diffusion"), 0))
SINGLE = (("bitmind/nano-banana", "train", "nano-banana", 3000), ("elsaEU/ELSA1M_track1", "train", "elsa", 1500))


def read(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def write(path, img, *params):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ok, buf = cv2.imencode(os.path.splitext(path)[1], img, list(params))
    if not ok:
        raise IOError(path)
    buf.tofile(path)


def fit(img, side=1280):
    s = side / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img


def genuine_lists():
    """(source, path) lists, the same every time."""
    rng = np.random.default_rng(SEED)
    out = {}
    with open(os.path.join(ROOT, "data", "eval", "mapillary", "meta.csv"), encoding="utf-8") as f:
        names = sorted({m["file"] for m in csv.DictReader(f)})
    out["mapillary"] = [os.path.join(ROOT, "data", "eval", "mapillary", "images", n) for n in names]
    with open(os.path.join(ROOT, "data", "eval", "commons", "meta.csv"), encoding="utf-8") as f:
        names = sorted({m["file"] for m in csv.DictReader(f) if "File:ISS" not in (m["credit"] or "")})
    out["commons"] = [os.path.join(ROOT, "data", "eval", "commons", "images", n) for n in names]
    for k in out:
        ok = [p for p in out[k] if os.path.isfile(p)]
        out[k] = [ok[i] for i in rng.permutation(len(ok))[:N_GENUINE]]
    return out


def test_photos():
    return sorted(f for d in ("Balochistan", "Islamabad", "Kashmir", "kpk", "Punjab", "Sindh")
                  for f in glob.glob(os.path.join(ROOT, "Test Photos", d, "*")))


def rows(dataset, config, split, offset):
    import requests
    for attempt in range(5):
        try:
            r = requests.get(API, params={"dataset": dataset, "config": config, "split": split, "offset": offset, "length": 100},
                             headers=HEAD, timeout=60)
            if r.status_code == 200:
                return r.json()["rows"]
        except Exception:
            pass
        time.sleep(5 * (attempt + 1))
    return []


def save_image(url, path):
    import requests
    from PIL import Image
    r = requests.get(url, headers=HEAD, timeout=60)
    if r.status_code != 200:
        return False
    Image.open(io.BytesIO(r.content)).convert("RGB").save(path, "PNG")
    return True


def download():
    os.makedirs(AI_DIR, exist_ok=True)
    have = lambda g: len(glob.glob(os.path.join(AI_DIR, f"{g.replace('_', '-')}_*.png")))
    for ds, split, wanted, offset in SOURCES:
        while min(have(g) for g in wanted) < PER_GENERATOR and offset < 5000:
            got = rows(ds, "default", split, offset)
            if not got:
                print("no rows from", ds, split, offset, flush=True)
                break
            for r in got:
                for k in ("1", "2"):
                    g = r["row"][f"model{k}"]
                    if g in wanted and have(g) < PER_GENERATOR:
                        try:
                            save_image(r["row"][f"image{k}"]["src"], os.path.join(AI_DIR, f"{g.replace('_', '-')}_{split}_{r['row_idx']}_{k}.png"))
                        except Exception as exc:
                            print("skip", exc, flush=True)
            offset += 100
            print({g: have(g) for g in wanted}, flush=True)
    for ds, split, g, offset in SINGLE:
        while have(g) < PER_GENERATOR and offset < 30000:
            got = rows(ds, "default", split, offset)
            if not got:
                print("no rows from", ds, offset, flush=True)
                break
            for r in got:
                if have(g) < PER_GENERATOR and str(r["row"].get("nsfw", "False")).lower() in ("false", "0", "none"):
                    try:
                        save_image(r["row"]["image"]["src"], os.path.join(AI_DIR, f"{g}_{r['row_idx']}.png"))
                    except Exception as exc:
                        print("skip", exc, flush=True)
            offset += 100
            print(g, have(g), flush=True)
    print("download done", len(os.listdir(AI_DIR)))


def splice(img, donor, rng):
    h, w = img.shape[:2]
    frac = rng.uniform(0.08, 0.25)
    rh, rw = int(h * np.sqrt(frac)), int(w * np.sqrt(frac))
    d = cv2.resize(donor, (w, h))
    dy, dx, y, x = rng.integers(0, h - rh), rng.integers(0, w - rw), rng.integers(0, h - rh), rng.integers(0, w - rw)
    out = img.copy()
    out[y:y + rh, x:x + rw] = d[dy:dy + rh, dx:dx + rw]
    return out


def embed(img, rate, rng):
    s = img.copy()
    m = rng.random(s.shape[:2]) < rate
    for ch in range(3):
        c = s[..., ch]
        c[m] = (c[m] & 0xFE) | rng.integers(0, 2, int(m.sum())).astype(np.uint8)
    return s


def _rat(x):
    return (int(round(x * 10000)), 10000)


META_CASES = {"software": "EDITING_SOFTWARE_DETECTED", "timestamp": "TIMESTAMP_MISMATCH", "gps_timezone": "GPS_TIMEZONE_MISMATCH",
              "dimensions": "DIMENSION_MISMATCH", "altitude": "GPS_ALTITUDE_IMPLAUSIBLE", "thumbnail": "THUMBNAIL_MISMATCH", "consistent": None}


def forge(src_rgb, donor_rgb, kind, path):
    """Writes a JPEG with EXIF built by hand. 'consistent' is the control: complete, believable EXIF that must raise nothing."""
    import piexif
    from PIL import Image
    w, h = src_rgb.size
    zeroth = {piexif.ImageIFD.Make: b"Samsung", piexif.ImageIFD.Model: b"SM-A515F"}
    exif = {piexif.ExifIFD.DateTimeOriginal: b"2025:03:14 10:20:30", piexif.ExifIFD.DateTimeDigitized: b"2025:03:14 10:20:30",
            piexif.ExifIFD.PixelXDimension: w, piexif.ExifIFD.PixelYDimension: h, 36881: b"+05:00"}
    gps = {piexif.GPSIFD.GPSLatitudeRef: b"N", piexif.GPSIFD.GPSLatitude: (_rat(24), _rat(52), _rat(0)),
           piexif.GPSIFD.GPSLongitudeRef: b"E", piexif.GPSIFD.GPSLongitude: (_rat(67), _rat(1), _rat(0)),
           piexif.GPSIFD.GPSAltitudeRef: 0, piexif.GPSIFD.GPSAltitude: _rat(12)}
    thumb_src = src_rgb
    if kind == "software":
        zeroth[piexif.ImageIFD.Software] = b"Adobe Photoshop 25.0 (Windows)"
    elif kind == "timestamp":
        exif[piexif.ExifIFD.DateTimeDigitized] = b"2025:03:15 18:00:00"
    elif kind == "gps_timezone":
        exif[36881] = b"-08:00"
    elif kind == "dimensions":
        exif[piexif.ExifIFD.PixelXDimension] = w + 400
    elif kind == "altitude":
        gps[piexif.GPSIFD.GPSAltitude] = _rat(99999)
    elif kind == "thumbnail":
        thumb_src = donor_rgb
    buf = io.BytesIO()
    thumb_src.copy().resize((160, 120)).save(buf, "JPEG", quality=80)
    first = {piexif.ImageIFD.Compression: 6}
    blob = piexif.dump({"0th": zeroth, "Exif": exif, "GPS": gps, "1st": first, "thumbnail": buf.getvalue()})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    src_rgb.save(path, "JPEG", quality=92, exif=blob)


def manifest_add(items, case, group, path, **extra):
    items.append({"case": case, "group": group, "path": os.path.relpath(path, ROOT), **extra})


def prepare():
    from PIL import Image
    rng = np.random.default_rng(SEED + 1)
    g = genuine_lists()
    items = []
    for src, paths in g.items():
        for p in paths:
            manifest_add(items, "genuine", src, p)
    for p in test_photos():
        manifest_add(items, "genuine", "test_photos_seen_in_calibration", p)
    for p in sorted(glob.glob(os.path.join(AI_DIR, "*.png"))):
        manifest_add(items, "ai", os.path.basename(p).split("_")[0], p)
    pool = g["mapillary"] + g["commons"]
    order = [pool[i] for i in rng.permutation(len(pool))]
    # spliced copies and their unedited twins, re-saved with the same quality so only the splice differs
    for k, p in enumerate(order[:N_SPLICE]):
        img, donor = read(p), read(order[(k + 7) % len(order)])
        if img is None or donor is None:
            continue
        img = fit(img)
        q = int(rng.integers(80, 96))
        for case, im in (("splice_control", img), ("splice", splice(img, fit(donor), rng))):
            out = os.path.join(CASES, case, f"{k:03d}.jpg")
            write(out, im, cv2.IMWRITE_JPEG_QUALITY, q)
            manifest_add(items, case, "copy_paste_8_25pct", out)
    # LSB steganography in lossless PNG files, with the clean PNG as the control
    for k, p in enumerate(order[N_SPLICE:N_SPLICE + N_STEGO]):
        img = read(p)
        if img is None:
            continue
        img = fit(img)
        out = os.path.join(CASES, "stego_control", f"{k:03d}.png")
        write(out, img)
        manifest_add(items, "stego_control", "clean_png", out)
        for r in STEGO_RATES:
            out = os.path.join(CASES, f"stego_{int(r * 100)}", f"{k:03d}.png")
            write(out, embed(img, r, rng))
            manifest_add(items, "stego", f"lsb_{int(r * 100)}pct", out)
    # forged metadata on photos that had none of it to begin with
    meta_src = order[N_SPLICE + N_STEGO:N_SPLICE + N_STEGO + N_META + 1]
    for k, p in enumerate(meta_src[:-1]):
        rgb = Image.fromarray(cv2.cvtColor(fit(read(p)), cv2.COLOR_BGR2RGB))
        donor = Image.fromarray(cv2.cvtColor(fit(read(meta_src[k + 1])), cv2.COLOR_BGR2RGB))
        for kind, expected in META_CASES.items():
            out = os.path.join(CASES, "meta", kind, f"{k:03d}.jpg")
            forge(rgb, donor, kind, out)
            manifest_add(items, "metadata", kind, out, expected=expected)
    with open(os.path.join(BASE, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(items, f, indent=0)
    counts = {}
    for it in items:
        counts[(it["case"], it["group"])] = counts.get((it["case"], it["group"]), 0) + 1
    for key, n in sorted(counts.items()):
        print(key, n)
    # a fast check that each forged file really reaches MEXA as intended
    from forensics_engine.mexa.mexa import run_mexa
    for kind, expected in META_CASES.items():
        print(kind, "->", run_mexa(os.path.join(CASES, "meta", kind, "000.jpg"))["anomaly_flags"], "expected", expected)


def modules_for(it):
    if it["case"] == "metadata":
        return ("mexa",)
    return ("ela", "mexa", "prnu", "ccmad", "castle", "editloc")


def run():
    from forensics_engine.pipeline import run_forensics
    with open(os.path.join(BASE, "manifest.json"), encoding="utf-8") as f:
        items = json.load(f)
    done = set()
    if os.path.isfile(RESULTS):
        with open(RESULTS, encoding="utf-8") as f:
            done = {json.loads(line)["path"] for line in f if line.strip()}
        print("resuming:", len(done), flush=True)
    t0, n = time.time(), 0
    for it in items:
        if it["path"] in done:
            continue
        row = dict(it)
        try:
            r = run_forensics(os.path.join(ROOT, it["path"]), modules=modules_for(it))
            rep, st = r["forensic_report"], r["module_status"]
            loc = rep.get("localisation_verdict") or {}
            ela, prnu, ccmad, castle = rep["ela_verdict"], rep["prnu_verdict"], rep["aigi_verdict"], rep["stego_verdict"]
            mexa = rep["metadata_verdict"]
            row.update(ok=True, crashed=[m for m, s in st.items() if not s["ok"]], seconds={m: s["seconds"] for m, s in st.items()},
                       ela_flag=bool(ela and ela["localization_reliable"] and ela["mask_coverage"] >= 0.005),
                       ela_coverage=ela["mask_coverage"] if ela else None,
                       editloc_flag=bool(loc.get("edit_found")), editloc_score=loc.get("integrity_score"),
                       prnu_verdict=prnu["pad"] if prnu else None, prnu_confidence=prnu["pad_confidence"] if prnu else None,
                       ai_verdict=ccmad["verdict"] if ccmad else None, ai_probability=ccmad["probability"] if ccmad else None,
                       stego_verdict=castle["verdict"] if castle else None, stego_probability=castle["probability"] if castle else None,
                       meta_flags=mexa["anomaly_flags"] if mexa else None, meta_severity=mexa["severity"] if mexa else None,
                       gap_x3=rep["overall_manipulation_score"], gap_flags=[f["signal"] for f in rep["analyst_priority_flags"]],
                       gap_top=max([f["priority"] for f in rep["analyst_priority_flags"]], key=["INFO", "LOW", "MEDIUM", "HIGH"].index, default=None))
        except Exception as exc:
            row.update(ok=False, error=f"{type(exc).__name__}: {exc}")
        with open(RESULTS, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=float) + "\n")
        n += 1
        if n % 10 == 1:
            print(f"  {n} new, {len(done) + n}/{len(items)} ({time.time() - t0:.0f}s) last: {it['case']}/{it['group']}", flush=True)
    print("run done", flush=True)


def report():
    with open(RESULTS, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    ok = [r for r in rows if r.get("ok")]
    out = {"cases": len(rows), "failed_to_load": [(r["path"], r.get("error")) for r in rows if not r.get("ok")],
           "module_crashes": [(r["path"], r["crashed"]) for r in ok if r["crashed"]]}

    def rate(sel, key):
        return None if not sel else round(100 * float(np.mean([bool(key(r)) for r in sel])), 1)

    def group(case):
        names = sorted({r["group"] for r in ok if r["case"] == case})
        return {g: [r for r in ok if r["case"] == case and r["group"] == g] for g in names}

    def card(sel):
        return {"n": len(sel), "ai_flag_pct": rate(sel, lambda r: r["ai_verdict"] == "AI_GENERATED"),
                "prnu_flag_pct": rate(sel, lambda r: r["prnu_verdict"] == "AI_PROCESSED"),
                "stego_flag_pct": rate(sel, lambda r: r["stego_verdict"] not in (None, "CLEAN")),
                "ela_flag_pct": rate(sel, lambda r: r["ela_flag"]), "editloc_flag_pct": rate(sel, lambda r: r["editloc_flag"]),
                "ela_or_editloc_pct": rate(sel, lambda r: r["ela_flag"] or r["editloc_flag"]),
                "gap_high_flag_pct": rate(sel, lambda r: r["gap_top"] == "HIGH"),
                "gap_x3_median": None if not sel else round(float(np.median([r["gap_x3"] for r in sel if r["gap_x3"] is not None] or [np.nan])), 3)}
    for case in ("genuine", "ai", "splice_control", "splice", "stego_control", "stego"):
        out[case] = {g: card(s) for g, s in group(case).items()}
    meta = {}
    for g, s in group("metadata").items():
        exp = s[0].get("expected")
        meta[g] = {"n": len(s), "expected": exp,
                   "correct_pct": rate(s, (lambda r: not r["meta_flags"]) if exp is None else (lambda r: any(f.startswith(exp) for f in r["meta_flags"])))}
    out["metadata"] = meta
    secs = [sum(r["seconds"].values()) for r in ok if r["case"] != "metadata"]
    out["seconds_per_photo_median"] = round(float(np.median(secs)), 1) if secs else None
    with open(os.path.join(BASE, "report.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"download": download, "prepare": prepare, "run": run, "report": report}[sys.argv[1]]()
