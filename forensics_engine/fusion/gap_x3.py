"""Gap X3 -- consolidated fused verdict layer (Section 3.6 of the architecture doc).

Takes the raw output of each module (or None if a module failed / was skipped)
and produces the consolidated forensic report: per-module verdicts, the five
cross-module consistency signals X1-X5, and an overall manipulation score.

Everything tunable lives in CONFIG below so it can be recalibrated without
touching the logic. Two honest caveats are built into the output, not hidden:

  1. `overall_manipulation_score` is a weighted TRIAGE heuristic (weights come
     from the architecture doc). It is not a calibrated probability.
  2. Every module carries a `reliability` note based on its measured held-out
     performance; flags that depend on a LOW-reliability module have their
     priority downgraded one level and say so.
"""
from __future__ import annotations

import numpy as np

CONFIG = {
    # weights from Section 3.6, Stage 2: [ela, metadata, prnu, ccmad, stego]
    "weights": {"ela": 0.25, "metadata": 0.15, "prnu": 0.20, "ccmad": 0.20, "stego": 0.20},
    "ela_z_scale": 10.0,            # spec: ela_evidence = z_map_max / 10
    "metadata_count_scale": 5.0,    # spec: metadata_flags = anomaly_count / 5
    "min_mask_coverage": 0.005,     # a mask must flag >=0.5% of pixels to count as "edit found" in X4/X5
}

# Measured performance, so that analysts can see how much weight each signal deserves.
MODULE_RELIABILITY = {
    "ela": ("LOW", "Whole-image localisation is weak: held-out IoU ~0.20 for the CNN sliding window "
                   "(classical ELA F1 0.128). Recalibrated on 201 genuine real photos it flags about 7% of them and "
                   "catches 16% of spliced copies (with EDIT-LOC, 11% and 35%)."),
    "mexa": ("HIGH", "Rule-based (11/11 tests). Only detects inconsistencies present in the metadata; "
                     "stripped metadata gives no signal."),
    "prnu": ("LOW", "PAD classifier ~82% accuracy on its own test set, but on 201 genuine real-world photos against 200 AI "
                    "images its AUC was 0.41: at 50% it flagged 84% of the genuine photos. Recalibrated to flag about 5% of "
                    "genuine photos, it catches 12% of AI images, so its AI call is a weak hint. PCE camera attribution ~60% "
                    "top-1 against 20 reference cameras."),
    "ccmad": ("MODERATE", "CC-MAD + CLIP branch: AUC 0.99-1.00 on generators left out of training (DALL-E 3, Flux, "
                          "Midjourney, Stable Diffusion, Gemini) against 0.88-0.96 for CC-MAD alone; 2 of 51 real test "
                          "photos flagged (CC-MAD alone: 14). Photorealistic street scenes from the newest generators "
                          "can still pass as real."),
    "castle": ("MODERATE", "CASTLE + LSB branch on held-out real photos at 5% false alarms: AUC 0.89 with 10% of the "
                           "pixels carrying hidden bits, 0.97 with 20% (CASTLE alone: 0.58). JPEG files cannot carry "
                           "LSB data and are screened by CASTLE alone at a recalibrated threshold."),
}
_PRIORITY_ORDER = ["INFO", "LOW", "MEDIUM", "HIGH"]


def _clip01(x):
    return float(min(1.0, max(0.0, x)))


def _downgrade(priority):
    i = _PRIORITY_ORDER.index(priority)
    return _PRIORITY_ORDER[max(0, i - 1)]


def _flag(signal, nominal, message, inputs):
    low = [m for m in inputs if MODULE_RELIABILITY[m][0] == "LOW"]
    priority = _downgrade(nominal) if low else nominal
    out = {"signal": signal, "priority": priority, "nominal_priority": nominal, "message": message}
    if low:
        out["priority_note"] = ("Priority lowered one level because this signal depends on low-reliability "
                                f"module(s): {', '.join(low)}.")
    return out


def _relative(p, t):
    """A module score p with decision threshold t, rescaled so that t sits at 0.5 (monotonic, piecewise linear)."""
    p, t = float(p), float(t)
    if not 0.0 < t < 1.0:
        return _clip01(p)
    return _clip01(0.5 * p / t if p < t else 0.5 + 0.5 * (p - t) / (1.0 - t))


def _relative_evidence(ela, mexa, prnu, ccmad, castle, cfg):
    """Extension added after Milestone 3: every module was recalibrated on genuine photos, so its raw probability no
    longer means the same thing as its neighbours' (a clean JPEG can have a CASTLE probability of 0.64 against a
    threshold of 0.997). Each term is measured against the module's own threshold instead; the spec's weights are kept.
    Measured on 583 test files (tools/gap_x3_calibration.py): AUC for AI images against genuine photos 0.66 -> 0.80."""
    from ..ccmad.ccmad_module import DECISION_THRESHOLD
    ev = {}
    if ela is None:
        ev["ela"] = None
    else:
        found = ela["localization_reliable"] and ela["mask_coverage"] >= cfg["min_mask_coverage"]
        ev["ela"] = 0.5 + 0.5 * min(1.0, ela["mask_coverage"] / 0.05) if found else 0.0
    ev["metadata"] = None if mexa is None else _clip01(mexa["anomaly_count"] / cfg["metadata_count_scale"])
    if prnu is None:
        ev["prnu"] = None
    else:
        p_ai = prnu["PAD_confidence"] if prnu["PAD_verdict"] == "AI_PROCESSED" else 1.0 - prnu["PAD_confidence"]
        t = prnu.get("PAD_threshold")
        ev["prnu"] = _relative(p_ai, t) if t else (1.0 if prnu["PAD_verdict"] == "AI_PROCESSED" else 0.0)
    ev["ccmad"] = None if ccmad is None else _relative(ccmad["aigi_probability"], DECISION_THRESHOLD)
    ev["stego"] = None if castle is None else _relative(castle["stego_probability"], castle.get("lsb_threshold", 0.5))
    return ev


def headline_verdict(mexa, ccmad, castle):
    """The label the app shows next to the score. A weighted average cannot say "one reliable detector fired" (with the
    0.4/0.7 cut-offs, 55% of genuine Commons photos were SUSPICIOUS and 48% of AI images were CLEAN), so the label comes
    from the verdicts of the modules rated MODERATE or HIGH in MODULE_RELIABILITY. ELA, EDIT-LOC and PRNU are LOW and keep
    their own cards and flags. Measured on 583 test files: genuine Mapillary 0%, genuine Commons 23% (some really were
    edited), AI images 100%, LSB data at 10/20/40% 43/75/100%."""
    reasons = []
    if ccmad is not None and ccmad["aigi_verdict"] == "AI_GENERATED":
        reasons.append("CC-MAD: AI-generated")
    if castle is not None and castle["stego_verdict"] != "CLEAN":
        reasons.append("CASTLE: possible hidden data")
    if mexa is not None and mexa["anomaly_flags"]:
        reasons.append(f"MEXA: {len(mexa['anomaly_flags'])} metadata anomal{'y' if len(mexa['anomaly_flags']) == 1 else 'ies'}")
    high_meta = mexa is not None and mexa["anomaly_severity"] == "HIGH"
    label = "ANOMALY" if len(reasons) >= 2 or high_meta else "SUSPICIOUS" if reasons else "CLEAN"
    return {"label": label, "reasons": reasons,
            "basis": "Set by the verdicts of CC-MAD, CASTLE and MEXA (the modules with MODERATE or HIGH measured "
                     "reliability); ANOMALY when two of them agree or the metadata severity is HIGH."}


def run_gap_x3(ela, mexa, prnu, ccmad, castle, config=None):
    """Each argument is that module's output dict, or None if it did not run."""
    cfg = {**CONFIG, **(config or {})}
    w = cfg["weights"]
    flags = []

    # ------------------------------------------------------------------ evidence terms
    evidence, notes = {}, []

    if ela is None:
        evidence["ela"] = None
    else:
        rep = ela["compression_history_report"]
        if not ela["localization_reliable"]:
            evidence["ela"] = 0.0
            notes.append("ELA mask was discarded as unreliable (flagged >50% of the image); its evidence is set to 0.")
        else:
            evidence["ela"] = _clip01(rep["z_map_max"] / cfg["ela_z_scale"])
            if evidence["ela"] >= 0.8:
                notes.append("ELA evidence term is near saturation (z_map_max/10 >= 0.8). On test photos z_map_max was "
                             "high even for authentic images, so this term is weakly informative until recalibrated "
                             "(CONFIG['ela_z_scale']).")

    evidence["metadata"] = None if mexa is None else _clip01(mexa["anomaly_count"] / cfg["metadata_count_scale"])
    evidence["prnu"] = None if prnu is None else (1.0 if prnu["PAD_verdict"] == "AI_PROCESSED" else 0.0)
    evidence["ccmad"] = None if ccmad is None else _clip01(ccmad["aigi_probability"])
    evidence["stego"] = None if castle is None else _clip01(castle["stego_probability"])

    # the spec's original score (raw probabilities) is kept in the report as raw_weighted_score
    available = {k: v for k, v in evidence.items() if v is not None}
    raw_score = sum(w[k] * v for k, v in available.items()) / sum(w[k] for k in available) if available else None
    relative = _relative_evidence(ela, mexa, prnu, ccmad, castle, cfg)
    rel_available = {k: v for k, v in relative.items() if v is not None}
    if rel_available:
        total_w = sum(w[k] for k in rel_available)
        score = sum(w[k] * v for k, v in rel_available.items()) / total_w
        contributions = {k: w[k] * v / total_w for k, v in rel_available.items()}
    else:
        score, contributions = None, {}
    missing = [k for k, v in evidence.items() if v is None]
    headline = headline_verdict(mexa, ccmad, castle)

    # ------------------------------------------------------------------ cross-module signals
    # X1: AIGI x PRNU
    if ccmad is None or prnu is None:
        x1 = "UNAVAILABLE"
    else:
        ai_c = ccmad["aigi_verdict"] == "AI_GENERATED"
        ai_p = prnu["PAD_verdict"] == "AI_PROCESSED"
        x1 = "AGREE_AI" if (ai_c and ai_p) else "AGREE_REAL" if (not ai_c and not ai_p) else "DISAGREE"
        if x1 == "DISAGREE":
            flags.append(_flag("X1_AIGI_PRNU_DISAGREE", "MEDIUM",
                               "CC-MAD and PRNU-PAD disagree (CC-MAD: %s, PRNU-PAD: %s). They use different feature spaces "
                               "and answer different questions (generated vs. AI-processed), so disagreement is common "
                               "and means the image is ambiguous, not that either module is wrong."
                               % (ccmad["aigi_verdict"], prnu["PAD_verdict"]), ["ccmad", "prnu"]))
        elif x1 == "AGREE_AI":
            flags.append(_flag("X1_AIGI_PRNU_AGREE_AI", "HIGH",
                               "CC-MAD and PRNU-PAD independently indicate AI generation/processing.", ["ccmad", "prnu"]))

    # X2: AI-generated carrier
    x2 = bool(ccmad and castle and ccmad["aigi_verdict"] == "AI_GENERATED" and castle["stego_verdict"] != "CLEAN")
    if x2:
        flags.append(_flag("X2_AI_CARRIER", "HIGH",
                           "Image looks AI-generated AND CASTLE reports possible hidden data "
                           "(AI images are a documented steganographic carrier).", ["ccmad", "castle"]))

    # X3: PRNU x STEGO
    x3 = bool(prnu and castle and prnu["PAD_verdict"] == "AI_PROCESSED" and castle["stego_verdict"] != "CLEAN")
    if x3:
        flags.append(_flag("X3_PRNU_STEGO", "MEDIUM",
                           "Image shows AI-processing traces AND possible hidden data "
                           "(could indicate AI editing used to launder or embed a payload).", ["prnu", "castle"]))

    # X4 / X5: ELA mask x metadata
    edit_found = bool(ela and ela["localization_reliable"] and ela["mask_coverage"] >= cfg["min_mask_coverage"])
    thumb = bool(mexa and any(f.startswith("THUMBNAIL_MISMATCH") for f in mexa["anomaly_flags"]))
    x4 = edit_found and thumb
    if x4:
        flags.append(_flag("X4_TAMPERING_CORROBORATED", "HIGH",
                           "ELA localises a suspected edit AND the embedded thumbnail does not match the main image: "
                           "two independent pieces of evidence for content replacement.", ["ela", "mexa"]))
    x5 = bool(edit_found and mexa and mexa["anomaly_severity"] in ("MEDIUM", "HIGH"))
    if x5:
        flags.append(_flag("X5_METADATA_ANOMALY_WITH_EDIT", "MEDIUM",
                           "Metadata anomalies (severity %s) coincide with a suspected edited region." % mexa["anomaly_severity"],
                           ["ela", "mexa"]))

    # Metadata-only headline flags (severity HIGH is worth an analyst's eye on its own)
    if mexa and mexa["anomaly_severity"] == "HIGH":
        flags.append(_flag("METADATA_SEVERITY_HIGH", "HIGH",
                           "MEXA severity HIGH: " + "; ".join(mexa["anomaly_flags"]), ["mexa"]))

    flags.sort(key=lambda f: -_PRIORITY_ORDER.index(f["priority"]))

    # ------------------------------------------------------------------ report (Section 3.6, Stage 3)
    report = {
        "ela_verdict": None if ela is None else {
            "tamper_mask_source": ela["mask_source"],
            "mask_coverage": ela["mask_coverage"],
            "localization_reliable": ela["localization_reliable"],
            "compression_hops": ela["compression_history_report"]["estimated_hop_count"],
            "estimated_qf_sequence": ela["compression_history_report"]["estimated_qf_sequence"],            "compression_history_source": ela["compression_history_source"],
            "warnings": ela["warnings"],
        },
        "prnu_verdict": None if prnu is None else {
            "pad": prnu["PAD_verdict"], "pad_confidence": prnu["PAD_confidence"],
            "pad_original": prnu.get("PAD_original_verdict"), "pad_threshold": prnu.get("PAD_threshold"),
            "pce_score": prnu["PCE_score"], "matched_camera": prnu["matched_camera"],
            "message": prnu["message"], "notes": prnu["notes"], "phone_match": prnu.get("phone_match"),
        },
        "aigi_verdict": None if ccmad is None else {
            "verdict": ccmad["aigi_verdict"], "probability": ccmad["aigi_probability"],
            "confidence": ccmad["aigi_confidence"], "branch_breakdown": ccmad["branch_breakdown"],
        },
        "metadata_verdict": None if mexa is None else {
            "anomaly_flags": mexa["anomaly_flags"], "severity": mexa["anomaly_severity"],
        },
        "stego_verdict": None if castle is None else {
            "verdict": castle["stego_verdict"], "probability": castle["stego_probability"],
            "payload_type": castle["payload_classification"], "notes": castle["notes"],
        },
        "x1_aigi_prnu": x1,
        "x2_ai_carrier_flag": x2,
        "x3_prnu_stego_overlap": x3,
        "x4_tampering_corroborated": x4,
        "x5_metadata_anomaly_with_edit": x5,
        "overall_manipulation_score": score,
        "raw_weighted_score": raw_score,
        "headline_verdict": headline,
        "score_contributions": contributions,
        "evidence_terms": relative,
        "raw_evidence_terms": evidence,
        "modules_missing": missing,
        "score_notes": notes + ["overall_manipulation_score is a weighted triage heuristic, not a calibrated probability. "
                                "Each module's evidence is measured against its own calibrated threshold (0.5 = at the "
                                "threshold); the spec's raw-probability score is kept as raw_weighted_score."],
        "module_reliability": {k: {"level": v[0], "basis": v[1]} for k, v in MODULE_RELIABILITY.items()},
        "analyst_priority_flags": flags,
    }
    return report
