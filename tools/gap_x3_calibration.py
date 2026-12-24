"""Gap X3 overall score: the spec's weighted average of RAW module probabilities, against the same weighted average of
each module's evidence measured RELATIVE TO ITS OWN CALIBRATED THRESHOLD. Replayed on the saved forensic results
(data/eval/forensics/results.jsonl from tools/eval_forensics.py), no model is run again.

    python tools/gap_x3_calibration.py         data/eval/gap_x3_calibration.json

Why: after Milestone 3 every module was recalibrated on genuine photos (PRNU-PAD threshold, CASTLE JPEG threshold,
CASTLE + LSB threshold, ELA real-photo gate) but the overall score still averages the raw probabilities, so a clean JPEG
with a CASTLE score of 0.64 (threshold far above) adds as much as real hidden data would. Mapping each module's score so
that its own threshold sits at 0.5 keeps the spec's weights and structure and only changes the scale of each input.
Nothing is tuned on these files: the thresholds were fixed before this test.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RESULTS = os.path.join(ROOT, "data", "eval", "forensics", "results.jsonl")


def rel(p, t):
    """Score p with decision threshold t mapped to [0, 1] with t at 0.5 (piecewise linear, monotonic)."""
    p, t = float(p), float(t)
    return 0.5 * p / t if p < t else 0.5 + 0.5 * (p - t) / max(1e-9, 1 - t)


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return None
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return round(float(gt + 0.5 * eq), 3)


def main():
    from forensics_engine.adapters import _pad_real_photo_threshold
    from forensics_engine.castle.lsb_analysis import _detector
    from forensics_engine.ccmad.ccmad_module import DECISION_THRESHOLD
    from forensics_engine.fusion.gap_x3 import CONFIG
    w = CONFIG["weights"]
    pad_t, det = _pad_real_photo_threshold(), _detector()
    jpeg_t, png_t = float(det["castle_jpeg_threshold"]), float(det["threshold"])
    print(f"thresholds: PRNU-PAD {pad_t:.3f}, CC-MAD {DECISION_THRESHOLD}, CASTLE JPEG {jpeg_t:.3f}, CASTLE+LSB {png_t:.3f}")

    with open(RESULTS, encoding="utf-8") as f:
        rows = [r for r in map(json.loads, filter(str.strip, f)) if r.get("ok") and r["case"] != "metadata"]

    def new_score(r):
        ev = {}
        ev["ela"] = (0.5 + 0.5 * min(1.0, r["ela_coverage"] / 0.05)) if r["ela_flag"] else 0.0
        ev["metadata"] = min(1.0, len(r["meta_flags"] or []) / CONFIG["metadata_count_scale"])
        prob_ai = r["prnu_confidence"] if r["prnu_verdict"] == "AI_PROCESSED" else 1 - r["prnu_confidence"]
        ev["prnu"] = rel(prob_ai, pad_t)
        ev["ccmad"] = rel(r["ai_probability"], DECISION_THRESHOLD)
        is_jpeg = r["path"].lower().endswith((".jpg", ".jpeg"))
        ev["stego"] = rel(r["stego_probability"], jpeg_t if is_jpeg else png_t)
        avg = sum(w[k] * v for k, v in ev.items()) / sum(w.values())
        return {"avg": avg, "max": max(ev.values()), "mix": 0.5 * avg + 0.5 * max(ev.values())}

    variant = sys.argv[1] if len(sys.argv) > 1 else "avg"
    for r in rows:
        r["new"] = new_score(r)[variant]
    print("variant:", variant)

    def sel(case, group=None):
        return [r for r in rows if r["case"] == case and (group is None or r["group"] == group)]

    genuine = sel("genuine", "mapillary") + sel("genuine", "commons")      # Test Photos were seen in calibration
    tests = {"AI images vs genuine": (sel("ai"), genuine),
             "splices vs same-quality unedited twins": (sel("splice"), sel("splice_control")),
             "LSB 10% vs clean PNG": (sel("stego", "lsb_10pct"), sel("stego_control")),
             "LSB 20% vs clean PNG": (sel("stego", "lsb_20pct"), sel("stego_control")),
             "LSB 40% vs clean PNG": (sel("stego", "lsb_40pct"), sel("stego_control"))}
    out = {"thresholds": {"prnu_pad": pad_t, "ccmad": DECISION_THRESHOLD, "castle_jpeg": jpeg_t, "castle_lsb": png_t},
           "auc": {}, "medians": {}}
    print(f"\n{'test':42s} {'AUC current':>12s} {'AUC new':>9s}")
    for name, (pos, neg) in tests.items():
        a0, a1 = auc([r["gap_x3"] for r in pos], [r["gap_x3"] for r in neg]), auc([r["new"] for r in pos], [r["new"] for r in neg])
        out["auc"][name] = {"current": a0, "threshold_relative": a1, "n_pos": len(pos), "n_neg": len(neg)}
        print(f"{name:42s} {a0:12.3f} {a1:9.3f}   ({len(pos)} vs {len(neg)})")
    print(f"\n{'group':36s} {'median current':>15s} {'median new':>11s}")
    groups = [("genuine", "mapillary"), ("genuine", "commons"), ("genuine", "test_photos_seen_in_calibration"), ("ai", None),
              ("splice_control", None), ("splice", None), ("stego_control", None), ("stego", "lsb_40pct")]
    for case, g in groups:
        s = sel(case, g)
        if not s:
            continue
        m0, m1 = float(np.median([r["gap_x3"] for r in s])), float(np.median([r["new"] for r in s]))
        out["medians"][f"{case}/{g or 'all'}"] = {"current": round(m0, 3), "threshold_relative": round(m1, 3), "n": len(s)}
        print(f"{case + '/' + (g or 'all'):36s} {m0:15.3f} {m1:11.3f}")
    # the desktop app labels the score SUSPICIOUS at >= 0.4 and ANOMALY at >= 0.7 (desktop/ui/app.js renderForensics)
    print(f"\n{'group (app label rates)':36s} {'current >=0.4 / >=0.7':>22s} {'new >=0.4 / >=0.7':>19s}")
    out["app_labels"] = {}
    for case, g in groups + [("stego", "lsb_10pct"), ("stego", "lsb_20pct")]:
        s = sel(case, g)
        if not s:
            continue
        lab = {k: (round(100 * float(np.mean([r[k] >= 0.4 for r in s])), 1), round(100 * float(np.mean([r[k] >= 0.7 for r in s])), 1))
               for k in ("gap_x3", "new")}
        out["app_labels"][f"{case}/{g or 'all'}"] = {"current_suspicious_or_anomaly_pct": lab["gap_x3"][0], "current_anomaly_pct": lab["gap_x3"][1],
                                                    "new_suspicious_or_anomaly_pct": lab["new"][0], "new_anomaly_pct": lab["new"][1]}
        print(f"{case + '/' + (g or 'all'):36s} {lab['gap_x3'][0]:12.1f} / {lab['gap_x3'][1]:5.1f} {lab['new'][0]:11.1f} / {lab['new'][1]:5.1f}")
    with open(os.path.join(ROOT, "data", "eval", "gap_x3_calibration.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
