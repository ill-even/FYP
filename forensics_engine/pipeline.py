"""Forensics Engine orchestrator.

    from forensics_engine.pipeline import run_forensics
    result = run_forensics("photo.jpg")

Runs the five modules on one shared, once-decoded image, isolates failures
(a module that crashes is reported as failed and the rest still run), then
fuses everything with Gap X3 and prepares the two hand-offs for PAKGEO.
"""
from __future__ import annotations

import datetime as _dt
import time
import traceback

import numpy as np

from . import adapters
from .common import load_image
from .fusion import run_gap_x3

MODULES = ("ela", "mexa", "prnu", "ccmad", "castle", "editloc")
GAPX3_MODULES = ("ela", "mexa", "prnu", "ccmad", "castle")   # editloc is reported beside Gap X3, see _add_localisation
_RUNNERS = {
    "ela": adapters.run_ela_module,
    "mexa": adapters.run_mexa_module,
    "prnu": adapters.run_prnu_module,
    "ccmad": adapters.run_ccmad_module,
    "castle": adapters.run_castle_module,
    "editloc": adapters.run_edit_loc_module,
}


def _add_localisation(fused, loc, ela):
    """EDIT-LOC's verdict sits next to the Gap X3 fusion rather than inside its weighted score (whose weights were
    set before EDIT-LOC existed). A localised edit raises its own analyst flag, corroborated by ELA when the ELA
    tamper mask overlaps the same region."""
    if loc is None:
        fused["localisation_verdict"] = None
        return
    regions = loc["regions"]
    found = loc["integrity_score"] >= loc["det_threshold"] and bool(regions)
    corroborated = 0
    if found and ela is not None:
        m = ela["tamper_mask"] > 0
        for x0, y0, x1, y1 in regions:
            reg = m[y0:y1, x0:x1]
            corroborated += bool(reg.size and reg.mean() >= 0.15)
    fused["localisation_verdict"] = {"integrity_score": loc["integrity_score"], "regions": regions,
                                     "manipulated_fraction": loc["manipulated_fraction"],
                                     "det_threshold": loc["det_threshold"], "edit_found": found,
                                     "ela_corroborated_regions": corroborated}
    if found:
        fused.setdefault("analyst_priority_flags", []).insert(0, {
            "signal": "LOCAL_MANIPULATION", "priority": "HIGH",
            "nominal_priority": "HIGH",
            "message": (f"EDIT-LOC localised {len(regions)} manipulated region(s) covering "
                        f"{100 * loc['manipulated_fraction']:.1f}% of the image (edit score "
                        f"{100 * loc['integrity_score']:.0f}%)" + (f"; ELA corroborates {corroborated} of them" if corroborated else "")
                        + ". A small AI edit can hide inside a 'real' whole-image AI score."),
        })


def build_handoff(ela_out, mexa_out, image_hw):
    """Section 4 contract: exactly two objects go to the Geolocation Engine."""
    if ela_out is not None:
        tamper_mask = ela_out["tamper_mask"]
        mask_available = True
        mask_reliable = bool(ela_out["localization_reliable"])
    else:
        tamper_mask = np.zeros(image_hw, dtype=np.uint8)   # no mask -> OCR runs unmasked
        mask_available, mask_reliable = False, False

    keys = ["gps_coords", "gps_altitude", "timezone_offset", "device_make", "device_model", "software",
            "iptc_city", "iptc_province", "iptc_country", "xmp_gps", "anomaly_flags", "anomaly_severity"]
    if mexa_out is not None:
        metadata_report = {k: mexa_out.get(k) for k in keys}
    else:
        metadata_report = {k: None for k in keys}
        metadata_report["anomaly_flags"] = []
        metadata_report["anomaly_severity"] = "LOW"
    return {
        "tamper_mask": tamper_mask,
        "tamper_mask_available": mask_available,
        "tamper_mask_reliable": mask_reliable,
        "metadata_report": metadata_report,
        "metadata_available": mexa_out is not None,
    }


def run_forensics(image_path, modules=MODULES, progress=None):
    """progress: optional callback(stage_text: str, fraction: float) for the UI."""
    def tick(text, frac):
        if progress:
            progress(text, frac)

    tick("Loading image", 0.0)
    bundle = load_image(image_path)

    outputs, status = {}, {}
    n = len(modules)
    for i, name in enumerate(modules):
        tick(f"Running {name.upper()}", i / (n + 1))
        t0 = time.time()
        try:
            outputs[name] = _RUNNERS[name](bundle)
            status[name] = {"ok": True, "seconds": round(time.time() - t0, 2), "error": None}
        except Exception as exc:                      # isolate: the report must survive a broken module
            outputs[name] = None
            status[name] = {"ok": False, "seconds": round(time.time() - t0, 2),
                            "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}

    tick("Fusing results (Gap X3)", n / (n + 1))
    fused = run_gap_x3(**{m: outputs.get(m) for m in GAPX3_MODULES})
    _add_localisation(fused, outputs.get("editloc"), outputs.get("ela"))
    handoff = build_handoff(outputs.get("ela"), outputs.get("mexa"), (bundle.height, bundle.width))
    tick("Done", 1.0)

    return {
        "image_summary": bundle.summary(),
        "module_status": status,
        "module_outputs": outputs,
        "forensic_report": fused,
        "handoff": handoff,
        "bundle": bundle,           # kept so the UI can draw overlays without re-reading the file
    }


# ---------------------------------------------------------------------------
# Saving / serialising
# ---------------------------------------------------------------------------
def to_jsonable(obj, max_array_items=64):
    """Recursively converts a result into JSON-safe Python. Big arrays (masks)
    are replaced by a small summary -- they are saved as PNG instead."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v, max_array_items) for k, v in obj.items() if k != "bundle"}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v, max_array_items) for v in obj]
    if isinstance(obj, np.ndarray):
        if obj.size > max_array_items:
            return {"__array__": True, "shape": list(obj.shape), "dtype": str(obj.dtype),
                    "nonzero_fraction": float(np.count_nonzero(obj) / obj.size)}
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, (_dt.datetime, _dt.date)):
        return obj.isoformat()
    return obj


def save_outputs(result, out_dir):
    """Writes report.json, tamper_mask.png (white = suspected edit) and
    tamper_overlay.png (mask tinted red over the image)."""
    import json
    import os

    import cv2
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(to_jsonable({k: v for k, v in result.items() if k != "bundle"}), f, indent=2, ensure_ascii=False)

    mask = result["handoff"]["tamper_mask"]
    cv2.imencode(".png", (mask * 255).astype(np.uint8))[1].tofile(os.path.join(out_dir, "tamper_mask.png"))
    img = result["bundle"].bgr.copy()
    red = img.copy()
    red[mask > 0] = (0, 0, 255)
    overlay = cv2.addWeighted(img, 0.6, red, 0.4, 0)
    cv2.imencode(".png", overlay)[1].tofile(os.path.join(out_dir, "tamper_overlay.png"))
    return out_dir
