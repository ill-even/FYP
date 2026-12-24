"""The ONE integration seam between the desktop UI (desktop/engine.py) and the real
forensics_engine / pakgeo packages.

Every call shape here is CONFIRMED against the real source (not guessed) and
exercised end-to-end against a real (synthetic) image -- see
tests in pakgeo/tests and desktop/tests.
"""
import os
from typing import Optional

import numpy as np

from pakgeo.common import PipelineOutput


class BackendUnavailable(Exception):
    """Raised when a module can't be imported or a required input is missing.
    The UI catches this per-pipeline and degrades gracefully."""
    def __init__(self, component: str, reason: str):
        self.component = component
        self.reason = reason
        super().__init__(f"{component}: {reason}")


# ---------------------------------------------------------------------------
# Forensics Engine (Gap X3)
# ---------------------------------------------------------------------------

def run_forensics(image_path: str, progress=None) -> dict:
    """Returns the full forensics_engine.pipeline.run_forensics() result dict:
    image_summary, module_status, module_outputs, forensic_report, handoff,
    bundle (has .bgr -- the decoded image, needed by Pipeline 2/3 below).

    A module missing its trained weights (PRNU/CC-MAD/CASTLE need .pt/.pkl
    files; see forensics_engine/check_setup.py)
    does NOT fail this call: forensics_engine isolates failures per-module
    internally (confirmed: ELA + MEXA still produce a real tamper_mask and
    metadata_report even with those three missing)."""
    try:
        from forensics_engine.pipeline import run_forensics as _run
    except ImportError as e:
        raise BackendUnavailable("forensics_engine", f"not installed next to backend.py ({e})")
    return _run(image_path, progress=progress)   # progress(stage_text, fraction), see forensics_engine.pipeline


# ---------------------------------------------------------------------------
# PAKGEO Pipeline 1 -- Metadata
# ---------------------------------------------------------------------------

def run_pipeline1(metadata_report: dict) -> PipelineOutput:
    try:
        from pakgeo.pipeline1.metadata_pipeline import run_metadata_pipeline
    except ImportError as e:
        raise BackendUnavailable("pakgeo.pipeline1", f"not installed next to backend.py ({e})")

    result = run_metadata_pipeline(metadata_report)
    return PipelineOutput(
        pipeline="metadata", ran=result["ran"],
        candidates=result["point_candidates"],
        region_priors=result["region_priors"],
        notes="; ".join(result["notes"]) if result["notes"] else None,
    )


# ---------------------------------------------------------------------------
# PAKGEO Pipeline 2 -- OCR + Gazetteer
# ---------------------------------------------------------------------------

MASKED_TEXT_FRACTION = 0.3     # an OCR box this much inside the ELA mask counts as "in an edited region"


def _masked_fraction(bbox, mask):
    x0, y0, x1, y1 = (int(round(v)) for v in bbox)
    region = mask[max(0, y0):max(y0 + 1, y1), max(0, x0):max(x0 + 1, x1)]
    return float(np.count_nonzero(region)) / region.size if region.size else 0.0


def run_pipeline2_dual(image_bgr, tamper_mask=None, online_lookup=False, area=None):
    """OCR once on the full image, then resolve it twice:
      gated   -- text boxes mostly inside the ELA tamper mask are dropped (the counter-planted-evidence
                 design, Section 5.1)
      ungated -- every text box is used (ELA sometimes flags genuine signage)
    Returns (gated PipelineOutput, ungated PipelineOutput, number of text boxes the mask excluded)."""
    try:
        from pakgeo.pipeline2.ocr_engine import OCRUnavailableError, run_multiscript_ocr
        from pakgeo.pipeline2.ocr_gazetteer_pipeline import run_ocr_gazetteer_pipeline
    except ImportError as e:
        raise BackendUnavailable("pakgeo.pipeline2", f"not installed next to backend.py ({e})")
    try:
        detections = run_multiscript_ocr(image_bgr, None)
    except OCRUnavailableError as exc:
        off = PipelineOutput.unavailable("ocr", str(exc))
        return off, PipelineOutput.unavailable("ocr", str(exc)), 0
    has_mask = tamper_mask is not None and np.any(tamper_mask)
    kept = [d for d in detections if not has_mask or _masked_fraction(d["bbox"], tamper_mask) < MASKED_TEXT_FRACTION]
    excluded = len(detections) - len(kept)

    def wrap(dets, gated):
        r = run_ocr_gazetteer_pipeline(image_bgr, tamper_mask if gated else None, detections=dets,
                                       online_lookup=online_lookup, area=area)
        notes = list(r["notes"])
        if gated and excluded:
            notes.insert(0, f"{excluded} of {len(detections)} text region(s) lie inside the ELA tamper mask and were excluded.")
        return PipelineOutput(pipeline="ocr", ran=r["ran"], candidates=r["point_candidates"],
                              region_priors=r["region_priors"], regions_excluded=gated and excluded > 0,
                              notes="; ".join(notes) if notes else None)

    return wrap(kept, True), wrap(detections, False), excluded


def run_pipeline2(image_bgr, tamper_mask=None) -> PipelineOutput:
    try:
        from pakgeo.pipeline2.ocr_gazetteer_pipeline import run_ocr_gazetteer_pipeline
    except ImportError as e:
        raise BackendUnavailable("pakgeo.pipeline2", f"not installed next to backend.py ({e})")

    result = run_ocr_gazetteer_pipeline(image_bgr, tamper_mask)
    # "regions_excluded" per MASTER_SYSTEM_ARCHITECTURE.md Section 5.1 isn't a
    # field pipeline2 itself returns -- it's computed here directly from
    # whether the tamper mask actually covers any pixels (not just whether
    # one was passed in at all).
    regions_excluded = bool(tamper_mask is not None and np.any(tamper_mask))
    return PipelineOutput(
        pipeline="ocr", ran=result["ran"],
        candidates=result["point_candidates"],
        region_priors=result["region_priors"],
        regions_excluded=regions_excluded,
        notes="; ".join(result["notes"]) if result["notes"] else None,
    )


# ---------------------------------------------------------------------------
# PAKGEO Pipeline 3 -- Visual / Satellite
# ---------------------------------------------------------------------------

def run_pipeline3(image_bgr, index_path: str, meta_path: str,
                   regional_style_model_dir: Optional[str] = None,
                   geographic_prior: Optional[dict] = None, area: Optional[dict] = None):
    """Returns (PipelineOutput, locatability_score). locatability is a
    separate scalar per MASTER_SYSTEM_ARCHITECTURE.md Section 5.3, not part
    of PipelineOutput itself -- pass it straight into run_fusion().

    index_path / meta_path: the Sentinel-2 FAISS index + parquet from
    01_satellite_index_builder.ipynb. If missing, run_visual_pipeline
    degrades gracefully on its own (confirmed: raises no exception, just
    returns ran=False) -- this wrapper just surfaces that as a
    BackendUnavailable-free PipelineOutput(ran=False) so the UI treats it
    the same way as every other "didn't run" case."""
    try:
        from pakgeo.pipeline3 import run_visual_pipeline
    except ImportError as e:
        raise BackendUnavailable("pakgeo.pipeline3", f"not installed next to backend.py ({e})")

    result = run_visual_pipeline(
        image_bgr, index_path, meta_path,
        geographic_prior=geographic_prior,
        regional_style_model_dir=regional_style_model_dir,
        area=area,
    )
    output = PipelineOutput(
        pipeline="visual", ran=result["ran"],
        candidates=result["point_candidates"],
        region_priors=result.get("region_priors", []),
        notes="; ".join(result["notes"]) if result.get("notes") else None,
    )
    return output, result["locatability_score"]
