"""PAKGEO Fusion & Hierarchical Reasoning Module.

Implements MASTER_SYSTEM_ARCHITECTURE.md Section 5.2 exactly:

    Spatial clustering (1km radius)
      -> evidence-weighted scoring (0.35 metadata / 0.35 OCR / 0.30 visual)
      -> locatability multiplier
      -> Pakistan bounding-box filter
      -> evidence chain assembly
      -> top-5 ranked candidates

and produces the Section 5.3 GeolocationResult schema exactly:

    GeolocationResult = {
        ranked_candidates: [top 5 x {rank, coords, estimated_radius_km,
                                      composite_score, admin_levels,
                                      evidence_chain, pipeline_contributions}],
        locatability_score: float,
        tampered_region_ocr_exclusion: bool,
        pipeline_status: {metadata_ran, ocr_ran, visual_ran}
    }

Design decisions the spec leaves implicit (documented here, not hidden,
because this is a forensic tool and every scoring choice needs to survive a
panel asking "why"):

1. "Locatability multiplier" -- the spec names this as a fusion stage but
   doesn't say which evidence stream it discounts. Locatability is produced
   by Pipeline 3 (pakgeo/pipeline3/locatability.py) and measures whether the
   IMAGE CONTENT has identifiable visual features at all (a photo of a blank
   wall is "unlocatable" no matter how good the satellite index is). It is
   therefore applied only to the visual pipeline's contribution, not metadata
   or OCR -- a low locatability score means "don't trust the satellite
   match", not "don't trust the GPS EXIF tag".

2. No weight renormalization when a pipeline didn't run. If the visual
   pipeline is unavailable, its 0.30 share is simply absent rather than
   redistributed onto metadata/OCR. A result backed by 2 of 3 independent
   evidence streams should score lower than one all three streams agree on,
   not be inflated to look equally confident. (Flip RENORMALIZE_MISSING to
   True if the project later wants the other behaviour.)

3. Region priors (RegionPrior, e.g. "looks like Punjab") are a soft
   multiplier on composite_score for candidates inside the named region --
   never a hard filter. This mirrors the same principle already used in
   Pipeline 3's coarse_matcher.py (geographic prior as soft multiplier only,
   Section 6.4).

4. Pakistan-bbox filtering happens on each cluster's anchor point (the
   highest-confidence candidate in the cluster), after scoring -- matching
   the spec's stage order -- not on individual candidates before clustering.
   Uses pakgeo.common.geo.in_pakistan_bbox, the same rectangular-bbox check
   Pipeline 1 already applies per-candidate (Section 11) -- note that being
   a rectangle, not a polygon, it won't exclude a nearby cross-border city
   whose lat/lon both happen to fall inside it (see test_fusion.py t4b).

5. `admin_levels` and region-prior matching use an APPROXIMATE,
   rectangular-bbox province lookup (geo_utils.approximate_province) since
   nothing in the existing codebase does lat/lon -> province reverse lookup
   (pakgeo.common.gazetteer only does the forward direction). Swap in a real
   one via run_fusion(region_lookup=...) if one becomes available.
"""
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Callable

from pakgeo.common import LocationCandidate, RegionPrior, PipelineOutput, haversine_km, in_pakistan_bbox
from pakgeo.fusion.geo_utils import approximate_province

PIPELINE_WEIGHTS: Dict[str, float] = {"metadata": 0.35, "ocr": 0.35, "visual": 0.30}
CLUSTER_RADIUS_KM = 1.0
TOP_K = 5
REGION_PRIOR_BOOST = 0.20       # max multiplicative boost (at prior confidence == 1.0)
RENORMALIZE_MISSING = False     # see design note 2 above
# Design note 6: exact-spot street matches (pipeline3/place_recognition.py) carry a confidence that IS a measured
# precision (share of held-out matches in the same similarity band right within 250 m). With the fixed 0.30 visual
# weight even a 96%-right pin would score below an uncalibrated single OCR place-name match (those were right 6 of 10
# times on the 417-photo replay). A cluster holding such a pin with measured precision >= CALIBRATED_MIN_CONF scores
# at least CALIBRATED_FLOOR x that precision. Nothing else changes; weaker street matches are scored as before.
CALIBRATED_SOURCES = {"VISUAL_PLACE_MATCH"}
CALIBRATED_MIN_CONF = 0.80
CALIBRATED_FLOOR = 0.60
# Design note 7: a GeoCLIP region (a ~15-30 km cluster of probability) that contains an exact place read from a sign
# or the GPS tag is the same answer at a coarser resolution, as pipeline3_orchestrator._corroborate already treats it
# for recognised landmarks. Fusion's 1 km clusters made the two compete instead, so a vague "somewhere in Sindh" guess
# could outrank the named mall inside it. With this on, such a GeoCLIP cluster joins the exact place's cluster (its
# visual contribution counts there; the exact place stays the anchor). Measured on the 417 cached evaluation photos
# by tools/fusion_exact_support.py (data/eval/fusion_exact_support.json).
SUPPORT_EXACT = False   # tested 2026-12-28, NOT adopted: neutral on the 417 photos (1 better, 1 worse) but on the
                        # Dolmen Mall photo it lifted a random Sapphire branch (one of dozens) to #1 and pushed Dolmen out
EXACT_RADIUS_KM = 1.0
COARSE_SOURCES = {"VISUAL_GEOCLIP"}

RegionLookupFn = Callable[[float, float], Optional[str]]


@dataclass
class RankedCandidate:
    rank: int
    coords: tuple                      # (lat, lon)
    estimated_radius_km: float
    composite_score: float
    admin_levels: Dict[str, Optional[str]]
    evidence_chain: List[str]
    pipeline_contributions: Dict[str, float]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["coords"] = list(self.coords)
        return d


@dataclass
class GeolocationResult:
    ranked_candidates: List[RankedCandidate] = field(default_factory=list)
    locatability_score: float = 1.0
    tampered_region_ocr_exclusion: bool = False
    pipeline_status: Dict[str, bool] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "ranked_candidates": [c.to_dict() for c in self.ranked_candidates],
            "locatability_score": self.locatability_score,
            "tampered_region_ocr_exclusion": self.tampered_region_ocr_exclusion,
            "pipeline_status": self.pipeline_status,
        }


class _Cluster:
    __slots__ = ("members", "fixed")

    def __init__(self, seed: LocationCandidate, pipeline: str):
        self.members: List[tuple] = [(seed, pipeline)]   # list of (candidate, pipeline_name)
        self.fixed = None                                # anchor kept when coarse support joins (design note 7)

    def anchor(self) -> LocationCandidate:
        if self.fixed is not None:
            return self.fixed
        return max(self.members, key=lambda m: m[0].confidence)[0]

    def near(self, cand: LocationCandidate) -> bool:
        a = self.anchor()
        return haversine_km(a.lat, a.lon, cand.lat, cand.lon) <= CLUSTER_RADIUS_KM


def _cluster_candidates(tagged: List[tuple]) -> List[_Cluster]:
    """tagged: list of (LocationCandidate, pipeline_name), highest confidence first."""
    clusters: List[_Cluster] = []
    for cand, pipeline in tagged:
        placed = False
        for cl in clusters:
            if cl.near(cand):
                cl.members.append((cand, pipeline))
                placed = True
                break
        if not placed:
            clusters.append(_Cluster(cand, pipeline))
    return clusters


def _support_exact(clusters: List[_Cluster]) -> List[_Cluster]:
    """Design note 7: fold a GeoCLIP-only cluster into the most confident exact sign/GPS cluster inside its radius."""
    exact = [cl for cl in clusters
             if any(p in ("ocr", "metadata") and c.radius_km <= EXACT_RADIUS_KM for c, p in cl.members)]
    if not exact:
        return clusters
    out = []
    for cl in clusters:
        coarse = all(p == "visual" and c.source in COARSE_SOURCES for c, p in cl.members)
        if not coarse:
            out.append(cl)
            continue
        g = cl.anchor()
        inside = []
        for ex in exact:
            a = max((c for c, p in ex.members if p in ("ocr", "metadata") and c.radius_km <= EXACT_RADIUS_KM),
                    key=lambda c: c.confidence)
            if haversine_km(a.lat, a.lon, g.lat, g.lon) <= g.radius_km:
                inside.append((a.confidence, ex, a))
        if not inside:
            out.append(cl)
            continue
        _, ex, a = max(inside, key=lambda t: t[0])
        if ex.fixed is None:
            ex.fixed = ex.anchor() if ex.anchor().radius_km <= EXACT_RADIUS_KM else a
        ex.members.extend(cl.members)
    return out


def _region_prior_multiplier(lat: float, lon: float, region_priors: List[RegionPrior],
                              region_lookup: RegionLookupFn) -> float:
    province = region_lookup(lat, lon)
    if not province:
        return 1.0
    best = 0.0
    for prior in region_priors:
        if prior.region_name.strip().lower() == province.strip().lower():
            best = max(best, prior.confidence)
    return 1.0 + REGION_PRIOR_BOOST * best


def run_fusion(
    pipeline_outputs: List[PipelineOutput],
    locatability_score: float = 1.0,
    region_lookup: Optional[RegionLookupFn] = None,
) -> GeolocationResult:
    """Fuse Pipeline 1 (metadata) + Pipeline 2 (ocr) + Pipeline 3 (visual)
    outputs into a ranked GeolocationResult.

    pipeline_outputs: one PipelineOutput per pipeline that was attempted.
        A pipeline that wasn't run at all can simply be omitted, or passed
        as PipelineOutput.unavailable(name) -- both are treated the same way.
    locatability_score: Pipeline 3's own scalar (0-1), i.e.
        pipeline3_result["locatability_score"]. Defaults to 1.0 (no discount)
        when Pipeline 3 didn't run, since there's no visual contribution to
        discount in that case anyway.
    region_lookup: lat,lon -> province name, used for admin_levels display
        and region-prior matching. Defaults to the built-in APPROXIMATE
        bbox-based lookup in geo_utils.py.
    """
    region_lookup = region_lookup or approximate_province

    by_pipeline = {po.pipeline: po for po in pipeline_outputs}
    pipeline_status = {
        "metadata_ran": by_pipeline.get("metadata", PipelineOutput("metadata", ran=False)).ran,
        "ocr_ran": by_pipeline.get("ocr", PipelineOutput("ocr", ran=False)).ran,
        "visual_ran": by_pipeline.get("visual", PipelineOutput("visual", ran=False)).ran,
    }
    tampered_region_ocr_exclusion = by_pipeline.get(
        "ocr", PipelineOutput("ocr", ran=False)
    ).regions_excluded

    all_region_priors: List[RegionPrior] = []
    tagged: List[tuple] = []
    for po in pipeline_outputs:
        all_region_priors.extend(po.region_priors)
        for cand in po.candidates:
            tagged.append((cand, po.pipeline))
    tagged.sort(key=lambda t: t[0].confidence, reverse=True)

    clusters = _cluster_candidates(tagged)
    if SUPPORT_EXACT:
        clusters = _support_exact(clusters)

    scored: List[RankedCandidate] = []
    for cl in clusters:
        anchor = cl.anchor()

        # Best confidence per pipeline present in this cluster.
        best_per_pipeline: Dict[str, LocationCandidate] = {}
        for cand, pipeline in cl.members:
            cur = best_per_pipeline.get(pipeline)
            if cur is None or cand.confidence > cur.confidence:
                best_per_pipeline[pipeline] = cand

        contributions: Dict[str, float] = {}
        for pipeline, weight in PIPELINE_WEIGHTS.items():
            cand = best_per_pipeline.get(pipeline)
            if cand is None:
                contributions[pipeline] = 0.0
                continue
            contribution = weight * cand.confidence
            if pipeline == "visual":
                contribution *= locatability_score
            contributions[pipeline] = contribution

        if RENORMALIZE_MISSING:
            active_weight = sum(PIPELINE_WEIGHTS[p] for p in best_per_pipeline)
            if active_weight > 0:
                scale = sum(PIPELINE_WEIGHTS.values()) / active_weight
                contributions = {p: c * scale for p, c in contributions.items()}

        composite = sum(contributions.values())
        mult = _region_prior_multiplier(anchor.lat, anchor.lon, all_region_priors, region_lookup)
        composite = min(1.0, composite * mult)
        calibrated = [c.confidence for c, p in cl.members
                      if p == "visual" and c.source in CALIBRATED_SOURCES and c.confidence >= CALIBRATED_MIN_CONF]
        if calibrated:
            composite = max(composite, CALIBRATED_FLOOR * max(calibrated))

        if not in_pakistan_bbox(anchor.lat, anchor.lon):
            continue  # Pakistan bounding-box filter (spec stage 4)

        evidence_chain = [
            f"{pipeline}/{cand.source}: {cand.evidence} (confidence {cand.confidence:.2f})"
            for cand, pipeline in sorted(cl.members, key=lambda m: m[0].confidence, reverse=True)
        ]
        admin_levels = {"province": region_lookup(anchor.lat, anchor.lon)}

        scored.append(RankedCandidate(
            rank=0,  # assigned after sort
            coords=(anchor.lat, anchor.lon),
            estimated_radius_km=anchor.radius_km,
            composite_score=round(composite, 4),
            admin_levels=admin_levels,
            evidence_chain=evidence_chain,
            pipeline_contributions={k: round(v, 4) for k, v in contributions.items()},
        ))

    scored.sort(key=lambda c: c.composite_score, reverse=True)
    top = scored[:TOP_K]
    for i, c in enumerate(top, start=1):
        c.rank = i

    return GeolocationResult(
        ranked_candidates=top,
        locatability_score=locatability_score,
        tampered_region_ocr_exclusion=tampered_region_ocr_exclusion,
        pipeline_status=pipeline_status,
    )
