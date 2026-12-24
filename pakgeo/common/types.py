"""Shared candidate types every pipeline (1, 2, 3) and the Fusion module use.

Spec section 4 mixes two different kinds of evidence under one name ("L1"):
  * L1.add(coords, ...)       -- an actual point on the map
  * L1.add_prior("Pakistan")  -- "this is probably somewhere in region X",
                                  with NO coordinate at all

A country- or province-level prior cannot be spatially clustered with real
coordinates (Section 7's `cluster_and_merge(radius_km=1.0)` only makes sense
for points), so they are kept as two separate types here. How Fusion turns a
RegionPrior into part of the final score is a Fusion-module decision, not
Pipeline 1's -- documented as an open question in pipeline1's README.
"""
from dataclasses import dataclass, field


@dataclass
class LocationCandidate:
    """A concrete point on the map."""
    lat: float
    lon: float
    confidence: float          # 0-1
    source: str                # e.g. "EXIF_GPS", "XMP_GPS", "IPTC_CITY"
    evidence: str               # human-readable, for the evidence chain
    radius_km: float = 1.0     # uncertainty bubble around (lat, lon)


@dataclass
class RegionPrior:
    """A named region with no specific coordinate ('probably Pakistan',
    'probably Punjab'). Confidence is a Bayesian-style prior weight, not a
    location score -- Fusion decides how (or whether) to use it."""
    region_name: str
    confidence: float
    source: str
    evidence: str


# ---------------------------------------------------------------------------
# Added 2026-10-21 for the Fusion module (MASTER_SYSTEM_ARCHITECTURE.md
# Section 5.2). Not part of the original spec's L1/L2/L3 vocabulary --
# Pipeline 1/2/3 each return a plain dict (point_candidates/region_priors/
# notes/ran); PipelineOutput is just that same dict wrapped with the source
# pipeline's name attached, so Fusion can treat all three uniformly. See
# backend.py in the desktop app for the dict -> PipelineOutput conversion.
# ---------------------------------------------------------------------------
from typing import List, Literal, Optional

PipelineName = Literal["metadata", "ocr", "visual"]


@dataclass
class PipelineOutput:
    pipeline: PipelineName
    ran: bool = True
    candidates: List[LocationCandidate] = field(default_factory=list)
    region_priors: List[RegionPrior] = field(default_factory=list)
    regions_excluded: bool = False   # Pipeline 2 only: tamper mask excluded >=1 OCR region
    notes: Optional[str] = None

    @staticmethod
    def unavailable(pipeline: "PipelineName", notes: Optional[str] = None) -> "PipelineOutput":
        return PipelineOutput(pipeline=pipeline, ran=False, notes=notes)
